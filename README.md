# ⚒️ Constraint Bench Suite

**Real-silicon benchmarks for Eisenstein integer constraint checking across CPU and GPU.**

Tested on **AMD Ryzen AI 9 HX 370** (Zen 5, AVX-512) + **NVIDIA RTX 4050 Laptop** (Ada Lovelace).

## Quick Start

```bash
git clone https://github.com/SuperInstance/constraint-bench-suite.git
cd constraint-bench-suite
make          # Auto-detects AVX-512 and CUDA, builds what's available
make run      # Build and run all benchmarks
```

## What This Benchmarks

Eisenstein integers are numbers of the form `a + bω` where `ω = e^(2πi/3)`. The fundamental operation is the **Eisenstein norm**: `N(a,b) = a² + ab + b²`.

This suite benchmarks constraint checking — verifying that Eisenstein integers satisfy norm bounds — across every relevant precision and hardware acceleration path:

| Category | What's Tested |
|----------|--------------|
| **AVX-512 VNNI** | INT8 dot-product for unsigned norms (8.9x vs scalar) |
| **AVX-512 IFMA** | 52-bit fused multiply-add for Eisenstein multiplication |
| **AVX-512 BF16** | BF16 precision drift & throughput vs FP32/FP64 |
| **AVX-512 VBMI2** | Byte compress/expand for sparse constraint sets |
| **AVX-512 VPOPCNTDQ** | Population count for violation masks |
| **Multi-precision** | INT8/INT16/INT32/INT64/BF16/FP32/FP64 throughput |
| **Multi-core scaling** | 1→24 thread scaling, cache hierarchy, prefetch |
| **CUDA tensor cores** | INT8 matrix constraint checking via WMMA |
| **CUDA drift** | FP16/BF16/FP32/FP64/INT8 cumulative drift comparison |
| **CUDA streams** | Multi-stream pipelining for overlap |

## Key Results

### CPU: Precision is Free (Zen 5)

| Precision | Throughput (M ops/s) | vs FP32 | Key Finding |
|-----------|---------------------|---------|-------------|
| INT8 (VNNI) | 4,818 | 0.98x | 8.9x vs scalar for unsigned data |
| INT16 | 4,740 | 0.96x | |
| INT32 | 4,710 | 0.95x | |
| INT64 | 4,903 | 0.99x | |
| BF16 | 4,854 | 0.98x | Catastrophic drift — not viable for constraints |
| **FP32** | **4,934** | **1.00x** | Minimum viable precision |
| **FP64** | **5,020** | **1.02x** | **Fastest precision on Zen 5** |

**The headline:** On AMD Zen 5, FP64 is the fastest precision for Eisenstein norm computation. All precisions cluster at ~4.7–5.0 G ops/s. The bottleneck is the dependency chain, not the arithmetic units. **Use FP64 — precision is free.**

### GPU: RTX 4050 Peaks at 23B Constraints/s

| Method | Throughput | Notes |
|--------|-----------|-------|
| Baseline INT8 | 23.3B constr/s | Warp-shuffle reduction |
| Tensor Core INT8 | 47.2B constr/s | 2.0x speedup via WMMA |
| Shared Memory | Slower | L1 cache sufficient; shared adds overhead |
| Cooperative Groups | Slower | Grid barrier > atomic cost |

### GPU: Which Precision Sinks First?

| Precision | Collapses at iteration | Max drift (10K iters) |
|-----------|----------------------|----------------------|
| BF16 | **~8** | ~10³⁸ (catastrophic) |
| FP16 | ~13 | ~10⁴ |
| FP32 | ~28 (1e-9 threshold) | ~10⁻⁴ |
| FP64 | **Never** | ~0 |
| INT8 | ~10 | Saturated immediately |

**BF16 sinks first.** It destroys the signal within 8 iterations of cumulative multiply-rotate operations. This is not a precision improvement — it's catastrophic cancellation that accidentally satisfies constraints by zeroing out values.

### CPU: Scaling & Cache

| Threads | Throughput (M tri/s) | Speedup | Efficiency |
|---------|---------------------|---------|------------|
| 1 | 1,500 | 1.0x | 100% |
| 4 | 5,803 | 3.9x | 97% |
| 12 | 8,796 | 5.9x | 49% |
| **16** | **10,926** | **7.3x** | **46%** |
| 24 | 8,505 | 5.7x | 24% |

- **Linear scaling to 4 cores** (97% efficiency)
- **Peak at 16 threads**, then SMT contention
- **No cache cliff** — workload is compute-bound, not memory-bound
- **Software prefetch hurts** — hardware prefetcher handles sequential access perfectly

## Repository Structure

```
constraint-bench-suite/
├── README.md                    # This file
├── Makefile                     # Auto-detect, build, run
├── LICENSE                      # MIT
├── cpu/
│   ├── avx512_bench.c           # 6 AVX-512 experiments (menu system)
│   ├── scaling_bench.c          # Multi-core, cache, bandwidth, prefetch
│   └── scalar_bench.c           # No-SIMD baseline
├── gpu/
│   ├── cuda_bench.cu            # Tensor cores, CG, shared memory, warp primitives
│   ├── drift_bench.cu           # FP16/BF16/FP32/FP64/INT8 drift comparison
│   └── stream_bench.cu          # CUDA stream pipelining
└── results/
    ├── ryzen-ai9-hx370.md       # Full AVX-512 results (6 experiments)
    ├── scaling-zen5.md           # Multi-core + cache results (6 experiments)
    └── rtx-4050.md              # CUDA results (5 experiments)
```

## Hardware Requirements

| Component | Minimum | Tested |
|-----------|---------|--------|
| **CPU** | x86_64 with AVX-512 | AMD Ryzen AI 9 HX 370 (Zen 5, Strix Point) |
| **AVX-512 extensions** | F, BW, DQ | VNNI, IFMA, BF16, VBMI2, VPOPCNTDQ, BITALG |
| **GPU** | NVIDIA sm_70+ | RTX 4050 Laptop (sm_89) |
| **CUDA** | 11.0+ | 12.x |
| **RAM** | 2 GB (for 1GB cache test) | 32 GB DDR5 |

**No AVX-512?** The scalar baseline (`cpu/scalar_bench.c`) compiles on any x86_64.  
**No CUDA?** The Makefile skips GPU benchmarks automatically.

## How to Run Individual Benchmarks

```bash
# CPU with AVX-512 (interactive menu)
./cpu/avx512_bench

# CPU with AVX-512 (run all, pipe to file)
./cpu/avx512_bench --all | tee my_results.txt

# CPU scaling
./cpu/scaling_bench --all

# Scalar baseline (no SIMD)
./cpu/scalar_bench

# GPU (interactive)
./gpu/cuda_bench

# GPU drift analysis
./gpu/drift_bench

# GPU stream pipelining
./gpu/stream_bench
```

## Compilation Flags

```bash
# AVX-512 (all extensions)
gcc -O3 -mavx512f -mavx512bw -mavx512dq -mavx512vnni \
    -mavx512ifma -mavx512bf16 -mavx512vbmi2 \
    -mavx512vpopcntdq -mavx512bitalg \
    cpu/avx512_bench.c -o avx512_bench -lm

# Scaling (needs pthreads)
gcc -O3 -mavx512f -mavx512bw \
    cpu/scaling_bench.c -o scaling_bench -lpthread -lm

# CUDA
nvcc -O3 -arch=sm_86 gpu/cuda_bench.cu -o cuda_bench
nvcc -O3 -arch=sm_86 gpu/drift_bench.cu -o drift_bench
nvcc -O3 -arch=sm_86 gpu/stream_bench.cu -o stream_bench
```

## Citations & Context

This benchmark suite supports the **Cocapn constraint theory** project — a mathematical framework for computing with Eisenstein integer constraints. The key findings:

1. **FP64 is free on Zen 5** — use it for constraint checking
2. **BF16 destroys precision** — catastrophic cancellation under cumulative operations
3. **Compute-bound, not memory-bound** — optimize ALU, not data layout
4. **Hardware prefetcher is excellent** — don't use software prefetch
5. **GPU tensor cores provide 2x** for matrix-structured constraints
6. **SMT adds ~0%** for compute-bound kernels — use physical cores only

## License

MIT — use freely, attribution appreciated.

---

*Built by the [Cocapn Fleet](https://github.com/SuperInstance) on real silicon. Numbers don't lie.*
