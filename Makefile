# constraint-bench-suite Makefile
# Auto-detects CPU (AVX-512) and GPU (CUDA) capabilities

CC      = gcc
NVCC    = nvcc
CFLAGS  = -O3
NVFLAGS = -O3 -arch=sm_86

# AVX-512 flags (all relevant extensions)
AVX512_FLAGS = -mavx512f -mavx512bw -mavx512dq -mavx512vnni \
               -mavx512ifma -mavx512bf16 -mavx512vbmi2 \
               -mavx512vpopcntdq -mavx512bitalg

# Detect AVX-512 support
HAS_AVX512 := $(shell grep -q avx512f /proc/cpuinfo 2>/dev/null && echo yes || echo no)

# Detect CUDA
HAS_CUDA := $(shell command -v nvcc >/dev/null 2>&1 && echo yes || echo no)

.PHONY: all clean run help

all: cpu gpu

# ---- CPU benchmarks ----

cpu:
ifeq ($(HAS_AVX512),yes)
	@echo "✓ AVX-512 detected — building full CPU suite"
	$(CC) $(CFLAGS) $(AVX512_FLAGS) cpu/avx512_bench.c -o cpu/avx512_bench -lm
	$(CC) $(CFLAGS) $(AVX512_FLAGS) cpu/scaling_bench.c -o cpu/scaling_bench -lpthread -lm
else
	@echo "⚠ No AVX-512 — building scalar baseline only"
endif
	$(CC) $(CFLAGS) cpu/scalar_bench.c -o cpu/scalar_bench -lm

# ---- GPU benchmarks ----

gpu:
ifeq ($(HAS_CUDA),yes)
	@echo "✓ CUDA detected — building GPU suite"
	$(NVCC) $(NVFLAGS) gpu/cuda_bench.cu -o gpu/cuda_bench
	$(NVCC) $(NVFLAGS) gpu/drift_bench.cu -o gpu/drift_bench
	$(NVCC) $(NVFLAGS) gpu/stream_bench.cu -o gpu/stream_bench
else
	@echo "⚠ No CUDA — skipping GPU benchmarks"
endif

# ---- Run all benchmarks ----

run: all
	@echo ""
	@echo "========================================="
	@echo " Running CPU AVX-512 benchmarks..."
	@echo "========================================="
ifeq ($(HAS_AVX512),yes)
	@cpu/avx512_bench --all || true
	@echo ""
	@echo "========================================="
	@echo " Running CPU scaling benchmarks..."
	@echo "========================================="
	@cpu/scaling_bench --all || true
endif
	@echo ""
	@echo "========================================="
	@echo " Running scalar baseline..."
	@echo "========================================="
	@cpu/scalar_bench || true
ifeq ($(HAS_CUDA),yes)
	@echo ""
	@echo "========================================="
	@echo " Running CUDA benchmarks..."
	@echo "========================================="
	@gpu/cuda_bench --all || true
	@echo ""
	@echo "========================================="
	@echo " Running CUDA drift benchmark..."
	@echo "========================================="
	@gpu/drift_bench || true
	@echo ""
	@echo "========================================="
	@echo " Running CUDA stream benchmark..."
	@echo "========================================="
	@gpu/stream_bench || true
endif
	@echo ""
	@echo "Done! See results/ for reference data."

clean:
	rm -f cpu/avx512_bench cpu/scaling_bench cpu/scalar_bench
	rm -f gpu/cuda_bench gpu/drift_bench gpu/stream_bench

help:
	@echo "constraint-bench-suite — Eisenstein integer constraint checking benchmarks"
	@echo ""
	@echo "  make        Build everything (auto-detects AVX-512 and CUDA)"
	@echo "  make cpu    Build CPU benchmarks only"
	@echo "  make gpu    Build GPU benchmarks only"
	@echo "  make run    Build and run all benchmarks"
	@echo "  make clean  Remove built binaries"
	@echo ""
	@echo "Hardware requirements:"
	@echo "  CPU: x86_64 with AVX-512 (VNNI, IFMA, BF16, VBMI2, VPOPCNTDQ, BITALG)"
	@echo "  GPU: NVIDIA with compute capability 7.0+ (tensor cores)"
	@echo ""
	@echo "Tested on: AMD Ryzen AI 9 HX 370 (Zen 5) + NVIDIA RTX 4050 Laptop"
