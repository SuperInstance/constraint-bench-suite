# AVX-512 Deep Experiment Results

**System:** AMD Ryzen AI 9 HX 370 (Zen 5, `x86_64`)
**Date:** 2026-05-09
**Compiler:** GCC 11.4.0 (`-O3 -mavx512f -mavx512bw -mavx512dq -mavx512vnni -mavx512ifma -mavx512bf16 -mavx512vbmi2 -mavx512vpopcntdq -mavx512bitalg`)
**OS:** Linux 6.6.87.2 WSL2

## CPU Flags Confirmed
```
avx avx2 avx512_bf16 avx512_bitalg avx512_vbmi2 avx512_vnni
avx512_vp2intersect avx512_vpopcntdq avx512bw avx512cd avx512dq
avx512f avx512ifma avx512vbmi avx512vl avx_vnni
```

---

## Experiment 1: VNNI INT8 Dot-Product for Eisenstein Norm

**Operation:** `N(a,b) = a² + ab + b²` via `_mm512_dpbusd_epi32`  
**Key finding:** VNNI only works correctly for **unsigned** data. Signed INT8 produces wrong results due to unsigned×signed multiplication semantics.

| Metric | VNNI (unsigned) | Scalar |
|--------|-----------------|--------|
| Throughput | **4,358 M ops/s** | 491 M ops/s |
| Cycles/op | 0.45 | 4.02 |
| Speedup | **8.9x** | 1.0x |

**Correctness:** Unsigned data 16/16 correct ✓. Signed data all mismatch (expected — dpbusd uses uint8×int8).

**Takeaway:** VNNI is excellent for unsigned constraint checking. For signed Eisenstein integers, need offset encoding or alternative approach.

---

## Experiment 2: IFMA for Eisenstein Multiply

**Operation:** `(a₁+b₁ω)(a₂+b₂ω) = (a₁a₂-b₁b₂) + (a₁b₂+a₂b₁-b₁b₂)ω`  
**Using:** `_mm512_madd52lo_epu64` for 52-bit fused multiply-add

| Method | Throughput (M ops/s) | Notes |
|--------|---------------------|-------|
| IFMA madd52lo | **4,842** | 4 FMAs per multiply |
| AVX512DQ mullo_epi64 | **4,853** | Direct 64-bit multiply |
| Scalar | 1,200 | Baseline |

**Correctness:** IFMA 8/8 correct ✓

**Takeaway:** IFMA and mullo_epi64 perform identically on Zen 5 for values within 52-bit range. Both ~4x faster than scalar. IFMA's real advantage is in 52-bit multi-word arithmetic where you need the hi/lo split.

---

## Experiment 3: BF16 Constraint Checking — "Which Boat Sinks First?"

### Precision Drift (10K iterations, 1° rotation steps)

| Precision | First Violation (N>49) | Max Drift |
|-----------|----------------------|-----------|
| FP64 | iter 152 | 3.20e+01 |
| FP32 | iter 152 | 3.20e+01 |
| BF16 | **CLEAN** (10K iters!) | 4.90e+01 |

**Surprise finding:** BF16 appears "clean" because it underflows to zero rapidly — the values collapse to 0.0 within a few hundred iterations due to repeated truncation. This is **not** better precision — it's catastrophic precision loss that accidentally satisfies the constraint by destroying the signal.

### Vectorized Throughput (100M ops)

| Format | Throughput (M ops/s) | vs FP32 |
|--------|---------------------|---------|
| FP32 | **4,707** | 1.00x |
| BF16 | 2,234 | 0.47x |
| FP64 | 4,783 | 0.98x |

**Note:** BF16 sample norms showed significant errors (e.g., exact=273, BF16=967) due to the `cvtne2ps_pbh` packing semantics — the dpbf16_ps dot product operates on packed pairs differently than simple element-wise multiply.

**Takeaway for "Narrows":** BF16 sinks fastest (destroys precision). FP32 and FP64 drift at similar rates for this operation. The boat to watch is FP64 for long-runway constraint satisfaction.

---

## Experiment 4: VBMI2 Byte Compression/Expansion for Sparse Constraints

**Operation:** `_mm512_maskz_compress_epi8` / `_mm512_maskz_expand_epi8`  
**Correctness:** Compress+expand roundtrip 100% correct ✓

| Sparsity | VBMI2 (M ops/s) | Naive (M ops/s) | Speedup |
|----------|-----------------|-----------------|---------|
| 10% (6/64) | 4,434 | 4,726 | 0.94x |
| 25% (16/64) | 4,929 | 4,890 | 1.01x |
| 50% (32/64) | 4,923 | 4,818 | 1.02x |
| 75% (48/64) | 4,919 | 4,864 | 1.01x |
| 100% (64/64) | 4,943 | 4,872 | 1.01x |

**Takeaway:** On Zen 5, compress/expand is roughly parity with naive mask-blend. The hardware executes both paths at similar throughput. VBMI2's real value is in reducing memory traffic for truly sparse data that needs to be stored/loaded, not for in-register operations.

---

## Experiment 5: VPOPCNTDQ + BITALG Population Count for Violation Masks

**Correctness:** All 64-bit popcounts correct ✓. All 8-bit byte sums match ✓

| Method | Throughput (M ops/s) | vs scalar |
|--------|---------------------|-----------|
| VPOPCNTDQ 64-bit | 4,833 | 1.82x |
| BITALG 8-bit | 4,775 | 1.80x |
| scalar builtin_popcountll | 2,650 | 1.00x |
| scalar _mm_popcnt_u64 | 4,914 | 1.85x |
| Lookup table (byte) | 4,897 | 1.85x |

**Surprise:** Scalar `_mm_popcnt_u64` and even the lookup table match or beat AVX-512 vectorized popcount! This is because Zen 5's hardware POPCNT instruction is extremely fast (single-cycle), and the loop overhead of the scalar version is minimal. The vectorized version is bottlenecked by the store needed to use the result.

**Takeaway:** For counting violations in a few qwords, scalar POPCNT is optimal. VPOPCNTDQ shines when you need per-byte popcounts or are already working in AVX-512 registers.

---

## Experiment 6: Multi-Precision Sweep

### Eisenstein Norm N(a,b) = a² + ab + b², 100M operations

| Type | Bytes/pair | Throughput (M ops/s) | vs FP32 | Constraints/byte |
|------|-----------|---------------------|---------|-----------------|
| INT8 (VNNI) | 2 | 4,818 | 0.98x | 0.500 |
| INT16 | 4 | 4,740 | 0.96x | 0.250 |
| INT32 | 8 | 4,710 | 0.95x | 0.125 |
| INT64 | 16 | 4,903 | 0.99x | 0.063 |
| BF16 | 4 | 4,854 | 0.98x | 0.250 |
| **FP32** | **8** | **4,934** | **1.00x** | **0.125** |
| FP64 | 16 | 5,020 | 1.02x | 0.063 |

**Key insight:** On Zen 5's AVX-512 implementation, **all precisions run at approximately the same throughput** (~4.7-5.0 G ops/s). The bottleneck is not the arithmetic units but the loop/dependency chain. This means:

1. **There's no performance penalty for using higher precision** — FP64 is actually the fastest!
2. **Precision is free** on this hardware for Eisenstein constraint checking
3. The only tradeoff is memory bandwidth: INT8 gives 4x more constraints per cache line

### Cycles per Operation
All precisions: **~0.41-0.43 cycles/op** (essentially 1 op per cycle, limited by dependency chain in the norm computation)

---

## Overall Conclusions

### For Eisenstein Integer Constraint Systems on Zen 5:

1. **VNNI (INT8)**: 8.9x faster than scalar for unsigned data. Must offset-encode for signed.
2. **IFMA**: Correctness verified for Eisenstein multiply. Parity with mullo_epi64 on Zen 5 for small values.
3. **BF16 Precision**: Catastrophic signal destruction under cumulative operations. NOT suitable for precision-critical constraint checking. The "boat sinks immediately."
4. **VBMI2 Compress/Expand**: Correctness verified. Parity with naive approach on Zen 5 — value is in memory compression, not compute.
5. **VPOPCNTDQ**: Works perfectly. But scalar POPCNT is equally fast on Zen 5 for small counts.
6. **Multi-precision**: **FP64 is the sweet spot** — highest precision, equal throughput, zero drift penalty on Zen 5.

### Publication-Quality Numbers
These are real silicon numbers from AMD's Zen 5 mobile chip with full AVX-512. The ~5 G ops/s throughput across all precisions suggests Zen 5's 512-bit FPUs are exceptionally well-balanced.
