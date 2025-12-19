"""
Rigorous benchmark for embedding LoRA A kernels.

Tests whether SGMV (grouping tokens by LoRA) provides performance benefits
for embedding lookups through:
1. Larger scale tests
2. Realistic token distributions (Zipf-like with common tokens)
3. Multiple LoRA configurations
4. Warmup and statistical analysis
"""

import argparse
import time
from typing import List, Tuple

import torch

from sglang.srt.lora.backend.chunked_backend import ChunkedSgmvLoRABackend
from sglang.srt.lora.triton_ops import embedding_lora_a_fwd, embedding_lora_a_sgmv_fwd
from sglang.srt.lora.utils import LoRABatchInfo

# Configuration
VOCAB_SIZE = 32000
CHUNK_SIZE = 16
DTYPE = torch.float16
DEVICE = "cuda"


class MockForwardBatch:
    def __init__(self, batch_size, seq_lengths):
        self.batch_size = batch_size
        self.extend_seq_lens_cpu = seq_lengths
        self.forward_mode = MockForwardMode()


class MockForwardMode:
    def is_extend(self):
        return True

    def is_decode(self):
        return False

    def is_target_verify(self):
        return False


def create_zipf_token_ids(
    total_tokens: int,
    vocab_size: int,
    zipf_exponent: float = 1.0,
    device: str = "cuda",
) -> torch.Tensor:
    """
    Create token IDs following Zipf distribution (realistic text).

    In natural language, a few tokens (common words) appear very frequently,
    while most tokens are rare. This is the Zipf distribution.
    """
    # Generate Zipf-distributed indices
    # Probability of rank r is proportional to 1/r^s
    ranks = torch.arange(1, vocab_size + 1, dtype=torch.float32)
    probs = 1.0 / (ranks**zipf_exponent)
    probs = probs / probs.sum()

    # Sample token IDs
    token_ids = torch.multinomial(probs, total_tokens, replacement=True).to(
        device=device, dtype=torch.int64
    )

    return token_ids


def create_uniform_token_ids(
    total_tokens: int,
    vocab_size: int,
    device: str = "cuda",
) -> torch.Tensor:
    """Create uniformly distributed token IDs (worst case for cache)."""
    return torch.randint(
        0, vocab_size, (total_tokens,), dtype=torch.int64, device=device
    )


def create_triton_batch_info(
    seq_lengths: List[int],
    lora_indices: List[int],
    lora_ranks: List[int],
    device: str,
) -> LoRABatchInfo:
    """Create LoRABatchInfo for the Triton backend (one segment per sequence)."""
    bs = len(seq_lengths)
    max_len = max(seq_lengths) if seq_lengths else 1

    seg_lens = torch.tensor(seq_lengths, dtype=torch.int32, device=device)
    seg_indptr = torch.zeros(bs + 1, dtype=torch.int32, device=device)
    seg_indptr[1:] = torch.cumsum(seg_lens, dim=0)

    return LoRABatchInfo(
        use_cuda_graph=False,
        bs=bs,
        num_segments=bs,
        seg_indptr=seg_indptr,
        weight_indices=torch.tensor(lora_indices, dtype=torch.int32, device=device),
        lora_ranks=torch.tensor(lora_ranks, dtype=torch.int32, device=device),
        scalings=torch.ones(len(lora_ranks), dtype=torch.float32, device=device),
        max_len=max_len,
        seg_lens=seg_lens,
        permutation=None,
    )


def create_sgmv_batch_info(
    seq_lengths: List[int],
    lora_indices: List[int],
    lora_ranks: List[int],
    device: str,
) -> LoRABatchInfo:
    """Create LoRABatchInfo for the SGMV backend (chunked with permutation)."""
    mock_batch = MockForwardBatch(len(seq_lengths), seq_lengths)

    permutation, weights_reordered = ChunkedSgmvLoRABackend._get_permutation(
        lora_indices, mock_batch
    )

    mock_server_args = type(
        "ServerArgs", (object,), {"max_lora_chunk_size": CHUNK_SIZE}
    )
    mock_backend = ChunkedSgmvLoRABackend(
        max_loras_per_batch=8, device=torch.device(device), server_args=mock_server_args
    )
    weight_indices_list, seg_indptr = mock_backend._get_segments_info(
        weights_reordered, chunk_size=CHUNK_SIZE
    )

    num_segments = len(weight_indices_list)

    return LoRABatchInfo(
        use_cuda_graph=False,
        bs=len(seq_lengths),
        num_segments=num_segments,
        seg_indptr=seg_indptr.to(device),
        weight_indices=weight_indices_list.to(device),
        lora_ranks=torch.tensor(lora_ranks, dtype=torch.int32, device=device),
        scalings=torch.ones(len(lora_ranks), dtype=torch.float32, device=device),
        max_len=CHUNK_SIZE,
        seg_lens=None,
        permutation=permutation.to(device, dtype=torch.int32),
    )


def benchmark_kernel(
    fn,
    warmup_iters: int = 50,
    benchmark_iters: int = 200,
) -> Tuple[float, float, float]:
    """
    Benchmark a kernel with proper warmup and statistics.

    Returns: (mean_us, std_us, min_us)
    """
    # Warmup
    for _ in range(warmup_iters):
        fn()
    torch.cuda.synchronize()

    # Benchmark
    times = []
    for _ in range(benchmark_iters):
        torch.cuda.synchronize()
        start = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        end = time.perf_counter()
        times.append((end - start) * 1e6)  # Convert to microseconds

    times = torch.tensor(times)
    return times.mean().item(), times.std().item(), times.min().item()


def run_comparison(
    batch_size: int,
    seq_len: int,
    num_loras: int,
    rank: int,
    token_distribution: str = "zipf",
    zipf_exponent: float = 1.0,
) -> dict:
    """Run a single comparison between Triton and SGMV backends."""

    # Create test data
    seq_lengths = [seq_len] * batch_size
    total_tokens = sum(seq_lengths)

    # Token IDs
    if token_distribution == "zipf":
        input_ids = create_zipf_token_ids(total_tokens, VOCAB_SIZE, zipf_exponent)
    else:
        input_ids = create_uniform_token_ids(total_tokens, VOCAB_SIZE)

    # LoRA assignments - distribute evenly
    lora_indices = [i % num_loras for i in range(batch_size)]
    lora_ranks = [rank] * num_loras

    # Weights
    weights = torch.randn(num_loras, rank, VOCAB_SIZE, dtype=DTYPE, device=DEVICE)

    # Create batch infos
    triton_batch_info = create_triton_batch_info(
        seq_lengths, lora_indices, lora_ranks, DEVICE
    )
    sgmv_batch_info = create_sgmv_batch_info(
        seq_lengths, lora_indices, lora_ranks, DEVICE
    )

    # Benchmark Triton backend
    triton_mean, triton_std, triton_min = benchmark_kernel(
        lambda: embedding_lora_a_fwd(input_ids, weights, triton_batch_info, VOCAB_SIZE)
    )

    # Benchmark SGMV backend
    sgmv_mean, sgmv_std, sgmv_min = benchmark_kernel(
        lambda: embedding_lora_a_sgmv_fwd(
            input_ids, weights, sgmv_batch_info, VOCAB_SIZE
        )
    )

    # Verify correctness
    triton_out = embedding_lora_a_fwd(input_ids, weights, triton_batch_info, VOCAB_SIZE)
    sgmv_out = embedding_lora_a_sgmv_fwd(
        input_ids, weights, sgmv_batch_info, VOCAB_SIZE
    )
    torch.testing.assert_close(triton_out, sgmv_out, rtol=1e-3, atol=1e-3)

    return {
        "triton_mean_us": triton_mean,
        "triton_std_us": triton_std,
        "triton_min_us": triton_min,
        "sgmv_mean_us": sgmv_mean,
        "sgmv_std_us": sgmv_std,
        "sgmv_min_us": sgmv_min,
        "speedup": triton_mean / sgmv_mean,
        "total_tokens": total_tokens,
    }


def print_result(name: str, result: dict):
    """Print benchmark result."""
    speedup = result["speedup"]
    speedup_str = f"{speedup:.3f}x"
    if speedup > 1.05:
        speedup_str += " (SGMV faster)"
    elif speedup < 0.95:
        speedup_str += " (Triton faster)"
    else:
        speedup_str += " (similar)"

    print(f"{name}:")
    print(f"  Tokens: {result['total_tokens']}")
    print(
        f"  Triton: {result['triton_mean_us']:.2f} ± {result['triton_std_us']:.2f} µs"
    )
    print(f"  SGMV:   {result['sgmv_mean_us']:.2f} ± {result['sgmv_std_us']:.2f} µs")
    print(f"  Speedup: {speedup_str}")
    print()


def main():
    parser = argparse.ArgumentParser(description="Rigorous embedding LoRA A benchmark")
    parser.add_argument("--quick", action="store_true", help="Run quick tests only")
    args = parser.parse_args()

    print("=" * 70)
    print("RIGOROUS EMBEDDING LORA A BENCHMARK")
    print("Comparing Triton backend vs SGMV backend")
    print("=" * 70)
    print()

    # Test 1: Scale test with Zipf distribution
    print("TEST 1: Scale test (Zipf distribution, 4 LoRAs, rank=64)")
    print("-" * 70)

    scale_configs = [
        (8, 128),  # 1K tokens
        (16, 256),  # 4K tokens
        (32, 256),  # 8K tokens
        (64, 256),  # 16K tokens
        (128, 256),  # 32K tokens
    ]
    if args.quick:
        scale_configs = scale_configs[:3]

    for batch_size, seq_len in scale_configs:
        result = run_comparison(
            batch_size=batch_size,
            seq_len=seq_len,
            num_loras=4,
            rank=64,
            token_distribution="zipf",
        )
        print_result(f"batch={batch_size}, seq_len={seq_len}", result)

    # Test 2: Number of LoRAs
    print("TEST 2: Varying number of LoRAs (batch=32, seq_len=256, rank=64)")
    print("-" * 70)

    lora_counts = [1, 2, 4, 8, 16]
    if args.quick:
        lora_counts = lora_counts[:3]

    for num_loras in lora_counts:
        result = run_comparison(
            batch_size=32,
            seq_len=256,
            num_loras=num_loras,
            rank=64,
            token_distribution="zipf",
        )
        print_result(f"num_loras={num_loras}", result)

    # Test 3: Rank size
    print("TEST 3: Varying rank (batch=32, seq_len=256, 4 LoRAs)")
    print("-" * 70)

    ranks = [8, 16, 32, 64, 128, 256]
    if args.quick:
        ranks = ranks[:4]

    for rank in ranks:
        result = run_comparison(
            batch_size=32,
            seq_len=256,
            num_loras=4,
            rank=rank,
            token_distribution="zipf",
        )
        print_result(f"rank={rank}", result)

    # Test 4: Token distribution comparison
    print("TEST 4: Token distribution (batch=32, seq_len=256, 4 LoRAs, rank=64)")
    print("-" * 70)

    for dist in ["uniform", "zipf"]:
        result = run_comparison(
            batch_size=32,
            seq_len=256,
            num_loras=4,
            rank=64,
            token_distribution=dist,
        )
        print_result(f"distribution={dist}", result)

    # Test 5: Extreme case - many small sequences with many LoRAs
    print("TEST 5: Many small sequences (batch=256, seq_len=16, 8 LoRAs)")
    print("-" * 70)

    result = run_comparison(
        batch_size=256,
        seq_len=16,
        num_loras=8,
        rank=64,
        token_distribution="zipf",
    )
    print_result("many_small_seqs", result)

    # Test 6: Few large sequences
    print("TEST 6: Few large sequences (batch=4, seq_len=2048, 4 LoRAs)")
    print("-" * 70)

    result = run_comparison(
        batch_size=4,
        seq_len=2048,
        num_loras=4,
        rank=64,
        token_distribution="zipf",
    )
    print_result("few_large_seqs", result)

    print("=" * 70)
    print("BENCHMARK COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()
