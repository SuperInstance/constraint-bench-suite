// ============================================================================
// CUDA Tensor Core + Cooperative Groups + Shared Memory + Warp Primitives
// ============================================================================
// Combined CUDA benchmark for constraint checking on NVIDIA GPUs.
//
// Compile: nvcc -O3 -arch=sm_86 -o cuda_bench cuda_bench.cu -lcublas
// Run:     ./cuda_bench          (interactive menu)
//          ./cuda_bench --all    (run all experiments)
//
// Requires: CUDA 11.0+, compute capability 7.0+ (tensor cores need sm_70+)
// ============================================================================

#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cuda_runtime.h>
#include <cuda_fp16.h>

// Forward declarations
void bench_tensor_core();
void bench_cooperative_groups();
void bench_shared_memory();
void bench_warp_primitives();

// ======== Menu & Main ========

static void print_menu(void) {
    printf("\n╔══════════════════════════════════════════════════════╗\n");
    printf("║  CUDA Constraint Checking Benchmark Suite            ║\n");
    printf("╠══════════════════════════════════════════════════════╣\n");
    printf("║  1. Tensor Core INT8 Matrix Constraint Checking     ║\n");
    printf("║  2. Cooperative Groups + Grid Reduction             ║\n");
    printf("║  3. Shared Memory Tiled Checking                    ║\n");
    printf("║  4. Warp-Level Primitives (shuffle/ballot)          ║\n");
    printf("║  0. Run all                                         ║\n");
    printf("║  q. Quit                                            ║\n");
    printf("╚══════════════════════════════════════════════════════╝\n");
}

int main(int argc, char **argv) {
    int run_all = (argc > 1 && strcmp(argv[1], "--all") == 0);

    // Print GPU info
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    printf("CUDA Constraint Checking Benchmark\n");
    printf("GPU: %s (SM %d.%d, %d SMs, %.1f GB VRAM)\n\n",
           prop.name, prop.major, prop.minor, prop.multiProcessorCount,
           prop.totalGlobalMem / 1e9);

    if (run_all) {
        bench_tensor_core();
        bench_cooperative_groups();
        bench_shared_memory();
        bench_warp_primitives();
        return 0;
    }

    while (1) {
        print_menu();
        printf("Select experiment: ");
        fflush(stdout);
        char buf[16];
        if (!fgets(buf, sizeof(buf), stdin)) break;

        switch (buf[0]) {
            case '1': bench_tensor_core(); break;
            case '2': bench_cooperative_groups(); break;
            case '3': bench_shared_memory(); break;
            case '4': bench_warp_primitives(); break;
            case '0':
                bench_tensor_core();
                bench_cooperative_groups();
                bench_shared_memory();
                bench_warp_primitives();
                break;
            case 'q': case 'Q': return 0;
        }
    }
    return 0;
}

// ============================================================================
// Experiment 1: Tensor Core INT8 Matrix Constraint Checking
// ============================================================================

#include <mma.h>
using namespace nvcuda::wmma;

__global__ void baseline_int8_check(const int8_t* __restrict__ values,
                                     const int8_t* __restrict__ lo_bounds,
                                     const int8_t* __restrict__ hi_bounds,
                                     int32_t* __restrict__ violations,
                                     int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    int local_violations = 0;

    for (int i = idx; i < N; i += stride) {
        int8_t v = values[i];
        int8_t lo = lo_bounds[i];
        int8_t hi = hi_bounds[i];
        if (v < lo || v > hi) local_violations++;
    }

    for (int offset = 16; offset > 0; offset /= 2)
        local_violations += __shfl_down_sync(0xFFFFFFFF, local_violations, offset);

    if (threadIdx.x % 32 == 0)
        atomicAdd(violations, local_violations);
}

__global__ void tensor_core_int8_check(const int8_t* __restrict__ values,
                                        const int8_t* __restrict__ lo_bounds,
                                        const int8_t* __restrict__ hi_bounds,
                                        int32_t* __restrict__ violations,
                                        int N) {
    fragment<matrix_a, 16, 16, 16, int8_t, row_major> a_frag;
    fragment<matrix_b, 16, 16, 16, int8_t, col_major> b_frag;
    fragment<accumulator, 16, 16, 16, int32_t> acc_frag;

    int warpId = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int totalWarps = (blockDim.x * gridDim.x) / 32;
    int local_violations = 0;

    for (int base = warpId * 256; base < N; base += totalWarps * 256) {
        int remaining = min(256, N - base);
        fill_fragment(acc_frag, 0);

        if (remaining == 256) {
            load_matrix_sync(a_frag, values + base, 16);
            __shared__ int8_t identity[256];
            int tid = threadIdx.x;
            if (tid < 256) identity[tid] = (tid % 17 == 0) ? 1 : 0;
            __syncwarp();
            load_matrix_sync(b_frag, identity, 16);
            mma_sync(acc_frag, a_frag, b_frag, acc_frag);

            __shared__ int32_t vals_i32[256];
            store_matrix_sync(vals_i32, acc_frag, 16, mem_row_major);

            for (int i = threadIdx.x % 32; i < 256; i += 32) {
                int8_t lo = lo_bounds[base + i];
                int8_t hi = hi_bounds[base + i];
                int32_t v = vals_i32[i];
                int8_t v8 = (int8_t)min(max(v, -128), 127);
                if (v8 < lo || v8 > hi) local_violations++;
            }
        } else {
            for (int i = threadIdx.x % 32; i < remaining; i += 32) {
                int8_t v = values[base + i];
                if (v < lo_bounds[base + i] || v > hi_bounds[base + i])
                    local_violations++;
            }
        }
    }

    for (int offset = 16; offset > 0; offset /= 2)
        local_violations += __shfl_down_sync(0xFFFFFFFF, local_violations, offset);

    if (threadIdx.x % 32 == 0)
        atomicAdd(violations, local_violations);
}

void bench_tensor_core() {
    printf("\n=== Experiment 1: Tensor Core INT8 Matrix Constraint Checking ===\n\n");

    int N = 100'000'000;
    printf("Constraints: %dM\n\n", N/1000000);

    int8_t *d_values, *d_lo, *d_hi;
    int32_t *d_violations;
    cudaMalloc(&d_values, N * sizeof(int8_t));
    cudaMalloc(&d_lo, N * sizeof(int8_t));
    cudaMalloc(&d_hi, N * sizeof(int8_t));
    cudaMalloc(&d_violations, sizeof(int32_t));

    srand(42);
    int8_t *h_values = (int8_t*)malloc(N);
    int8_t *h_lo = (int8_t*)malloc(N);
    int8_t *h_hi = (int8_t*)malloc(N);
    for (int i = 0; i < N; i++) {
        h_values[i] = (int8_t)(rand() % 256 - 128);
        h_lo[i] = (int8_t)(rand() % 100 - 50);
        h_hi[i] = (int8_t)(h_lo[i] + (rand() % 50));
    }
    cudaMemcpy(d_values, h_values, N, cudaMemcpyHostToDevice);
    cudaMemcpy(d_lo, h_lo, N, cudaMemcpyHostToDevice);
    cudaMemcpy(d_hi, h_hi, N, cudaMemcpyHostToDevice);

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    int blockSize = 256, numBlocks = 1024;
    int warmup = 5, runs = 20;

    // Baseline
    float baseline_ms = 0;
    for (int r = 0; r < warmup + runs; r++) {
        cudaMemset(d_violations, 0, sizeof(int32_t));
        cudaEventRecord(start);
        baseline_int8_check<<<numBlocks, blockSize>>>(d_values, d_lo, d_hi, d_violations, N);
        cudaEventRecord(stop);
        cudaEventSynchronize(stop);
        float ms;
        cudaEventElapsedTime(&ms, start, stop);
        if (r >= warmup) baseline_ms += ms;
    }
    baseline_ms /= runs;
    int32_t base_viol;
    cudaMemcpy(&base_viol, d_violations, sizeof(int32_t), cudaMemcpyDeviceToHost);

    // Tensor Core
    float tc_ms = 0;
    for (int r = 0; r < warmup + runs; r++) {
        cudaMemset(d_violations, 0, sizeof(int32_t));
        cudaEventRecord(start);
        tensor_core_int8_check<<<numBlocks, blockSize>>>(d_values, d_lo, d_hi, d_violations, N);
        cudaEventRecord(stop);
        cudaEventSynchronize(stop);
        float ms;
        cudaEventElapsedTime(&ms, start, stop);
        if (r >= warmup) tc_ms += ms;
    }
    tc_ms /= runs;
    int32_t tc_viol;
    cudaMemcpy(&tc_viol, d_violations, sizeof(int32_t), cudaMemcpyDeviceToHost);

    printf("| Method       | Time (ms) | Throughput (B/s) | Speedup | Violations |\n");
    printf("|-------------|-----------|-----------------|---------|------------|\n");
    printf("| Baseline INT8 | %8.3f | %15.1f | %6.3fx | %10d |\n",
           baseline_ms, (double)N/(baseline_ms*1e-3)/1e9, 1.0, base_viol);
    printf("| Tensor Core   | %8.3f | %15.1f | %6.3fx | %10d |\n",
           tc_ms, (double)N/(tc_ms*1e-3)/1e9, baseline_ms/tc_ms, tc_viol);

    free(h_values); free(h_lo); free(h_hi);
    cudaFree(d_values); cudaFree(d_lo); cudaFree(d_hi); cudaFree(d_violations);
    cudaEventDestroy(start); cudaEventDestroy(stop);
}

// ============================================================================
// Experiment 2: Cooperative Groups + Multi-Block Reduction
// ============================================================================

#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
namespace cg = cooperative_groups;

__global__ void atomic_reduction(const int8_t* __restrict__ values,
                                  const int8_t* __restrict__ lo_bounds,
                                  const int8_t* __restrict__ hi_bounds,
                                  int32_t* __restrict__ violations,
                                  int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    int local = 0;

    for (int i = idx; i < N; i += stride) {
        if (values[i] < lo_bounds[i] || values[i] > hi_bounds[i])
            local++;
    }

    for (int offset = 16; offset > 0; offset /= 2)
        local += __shfl_down_sync(0xFFFFFFFF, local, offset);

    if (threadIdx.x % 32 == 0)
        atomicAdd(violations, local);
}

__global__ void cg_grid_reduction(const int8_t* __restrict__ values,
                                    const int8_t* __restrict__ lo_bounds,
                                    const int8_t* __restrict__ hi_bounds,
                                    int32_t* __restrict__ violations,
                                    int* __restrict__ block_results,
                                    int N) {
    cg::grid_group grid = cg::this_grid();
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    int local = 0;

    for (int i = idx; i < N; i += stride) {
        if (values[i] < lo_bounds[i] || values[i] > hi_bounds[i])
            local++;
    }

    __shared__ int smem[256];
    smem[threadIdx.x] = local;
    __syncthreads();
    for (int offset = blockDim.x / 2; offset > 0; offset /= 2) {
        if (threadIdx.x < offset) smem[threadIdx.x] += smem[threadIdx.x + offset];
        __syncthreads();
    }
    if (threadIdx.x == 0) block_results[blockIdx.x] = smem[0];

    cg::sync(grid);

    if (grid.thread_rank() == 0) {
        int total = 0;
        for (int b = 0; b < gridDim.x; b++) total += block_results[b];
        *violations = total;
    }
}

void bench_cooperative_groups() {
    printf("\n=== Experiment 2: Cooperative Groups + Grid Reduction ===\n\n");

    int N = 10'000'000;
    int blockSize = 256;
    int warmup = 3, runs = 10;

    int8_t *d_values, *d_lo, *d_hi;
    int32_t *d_violations;
    int *d_block_results;

    cudaMalloc(&d_values, N * sizeof(int8_t));
    cudaMalloc(&d_lo, N * sizeof(int8_t));
    cudaMalloc(&d_hi, N * sizeof(int8_t));
    cudaMalloc(&d_violations, sizeof(int32_t));

    srand(42);
    int8_t *h_v = (int8_t*)malloc(N), *h_l = (int8_t*)malloc(N), *h_h = (int8_t*)malloc(N);
    for (int i = 0; i < N; i++) {
        h_v[i] = (int8_t)(rand() % 256 - 128);
        h_l[i] = (int8_t)(rand() % 100 - 50);
        h_h[i] = (int8_t)(h_l[i] + (rand() % 50));
    }
    cudaMemcpy(d_values, h_v, N, cudaMemcpyHostToDevice);
    cudaMemcpy(d_lo, h_l, N, cudaMemcpyHostToDevice);
    cudaMemcpy(d_hi, h_h, N, cudaMemcpyHostToDevice);

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    printf("| Grid Size | Atomic (ms) | CG Grid (ms) | Speedup | Violations |\n");
    printf("|-----------|------------|--------------|---------|------------|\n");

    int gridSizes[] = {1, 2, 4, 8, 16, 32};
    for (int g = 0; g < 6; g++) {
        int numBlocks = gridSizes[g];

        float atomic_ms = 0;
        int32_t viol = 0;
        for (int r = 0; r < warmup + runs; r++) {
            cudaMemset(d_violations, 0, sizeof(int32_t));
            cudaEventRecord(start);
            atomic_reduction<<<numBlocks, blockSize>>>(d_values, d_lo, d_hi, d_violations, N);
            cudaEventRecord(stop);
            cudaEventSynchronize(stop);
            float ms;
            cudaEventElapsedTime(&ms, start, stop);
            if (r >= warmup) atomic_ms += ms;
        }
        atomic_ms /= runs;
        cudaMemcpy(&viol, d_violations, sizeof(int32_t), cudaMemcpyDeviceToHost);

        cudaMalloc(&d_block_results, numBlocks * sizeof(int));
        float cg_ms = 0;
        void* args[] = {&d_values, &d_lo, &d_hi, &d_violations, &d_block_results, &N};

        for (int r = 0; r < warmup + runs; r++) {
            cudaMemset(d_violations, 0, sizeof(int32_t));
            cudaEventRecord(start);
            cudaLaunchCooperativeKernel((void*)cg_grid_reduction,
                                         numBlocks, blockSize, args, 0, 0);
            cudaEventRecord(stop);
            cudaEventSynchronize(stop);
            float ms;
            cudaEventElapsedTime(&ms, start, stop);
            if (r >= warmup) cg_ms += ms;
        }
        cg_ms /= runs;

        printf("| %9d | %10.3f | %12.3f | %6.3fx | %10d |\n",
               numBlocks, atomic_ms, cg_ms, atomic_ms/cg_ms, viol);

        cudaFree(d_block_results);
    }

    free(h_v); free(h_l); free(h_h);
    cudaFree(d_values); cudaFree(d_lo); cudaFree(d_hi); cudaFree(d_violations);
    cudaEventDestroy(start); cudaEventDestroy(stop);
}

// ============================================================================
// Experiment 3: Shared Memory Tiled Constraint Checking
// ============================================================================

__global__ void global_mem_check(const int8_t* __restrict__ values,
                                  const int8_t* __restrict__ lo_bounds,
                                  const int8_t* __restrict__ hi_bounds,
                                  int32_t* __restrict__ violations,
                                  int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    int local = 0;

    for (int i = idx; i < N; i += stride) {
        if (values[i] < lo_bounds[i] || values[i] > hi_bounds[i])
            local++;
    }

    for (int offset = 16; offset > 0; offset /= 2)
        local += __shfl_down_sync(0xFFFFFFFF, local, offset);
    if (threadIdx.x % 32 == 0) atomicAdd(violations, local);
}

template<int TILE_SIZE>
__global__ void shared_mem_check(const int8_t* __restrict__ values,
                                  const int8_t* __restrict__ lo_bounds,
                                  const int8_t* __restrict__ hi_bounds,
                                  int32_t* __restrict__ violations,
                                  int N) {
    __shared__ int8_t s_lo[TILE_SIZE];
    __shared__ int8_t s_hi[TILE_SIZE];

    int tid = threadIdx.x;
    int local = 0;
    int tilesPerBlock = (N + gridDim.x * TILE_SIZE - 1) / (gridDim.x * TILE_SIZE);

    for (int t = 0; t < tilesPerBlock; t++) {
        int tileBase = blockIdx.x * tilesPerBlock * TILE_SIZE + t * TILE_SIZE;

        for (int i = tid; i < TILE_SIZE; i += blockDim.x) {
            int idx = tileBase + i;
            if (idx < N) {
                s_lo[i] = lo_bounds[idx];
                s_hi[i] = hi_bounds[idx];
            }
        }
        __syncthreads();

        for (int i = tid; i < TILE_SIZE && (tileBase + i) < N; i += blockDim.x) {
            int idx = tileBase + i;
            int8_t v = values[idx];
            if (v < s_lo[i] || v > s_hi[i]) local++;
        }
        __syncthreads();
    }

    for (int offset = 16; offset > 0; offset /= 2)
        local += __shfl_down_sync(0xFFFFFFFF, local, offset);
    if (threadIdx.x % 32 == 0) atomicAdd(violations, local);
}

template<int TILE_SIZE>
float run_shared_test(const int8_t* d_v, const int8_t* d_l, const int8_t* d_h,
                      int32_t* d_viol, int N, int numBlocks, int blockSize,
                      int warmup, int runs) {
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    float total_ms = 0;

    for (int r = 0; r < warmup + runs; r++) {
        cudaMemset(d_viol, 0, sizeof(int32_t));
        cudaEventRecord(start);
        shared_mem_check<TILE_SIZE><<<numBlocks, blockSize>>>(d_v, d_l, d_h, d_viol, N);
        cudaEventRecord(stop);
        cudaEventSynchronize(stop);
        float ms;
        cudaEventElapsedTime(&ms, start, stop);
        if (r >= warmup) total_ms += ms;
    }

    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    return total_ms / runs;
}

void bench_shared_memory() {
    printf("\n=== Experiment 3: Shared Memory Tiled Constraint Checking ===\n\n");

    int N = 100'000'000;
    int blockSize = 256, numBlocks = 512;
    int warmup = 5, runs = 20;

    int8_t *d_v, *d_l, *d_h;
    int32_t *d_viol;
    cudaMalloc(&d_v, N);
    cudaMalloc(&d_l, N);
    cudaMalloc(&d_h, N);
    cudaMalloc(&d_viol, sizeof(int32_t));

    srand(42);
    int8_t *hv = (int8_t*)malloc(N), *hl = (int8_t*)malloc(N), *hh = (int8_t*)malloc(N);
    for (int i = 0; i < N; i++) {
        hv[i] = (int8_t)(rand() % 256 - 128);
        hl[i] = (int8_t)(rand() % 100 - 50);
        hh[i] = (int8_t)(hl[i] + (rand() % 50));
    }
    cudaMemcpy(d_v, hv, N, cudaMemcpyHostToDevice);
    cudaMemcpy(d_l, hl, N, cudaMemcpyHostToDevice);
    cudaMemcpy(d_h, hh, N, cudaMemcpyHostToDevice);

    printf("| Method              | Time (ms) | Throughput (B/s) | vs Global |\n");
    printf("|--------------------|----------|-----------------|----------|\n");

    // Global baseline
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    float global_ms = 0;
    for (int r = 0; r < warmup + runs; r++) {
        cudaMemset(d_viol, 0, sizeof(int32_t));
        cudaEventRecord(start);
        global_mem_check<<<numBlocks, blockSize>>>(d_v, d_l, d_h, d_viol, N);
        cudaEventRecord(stop);
        cudaEventSynchronize(stop);
        float ms;
        cudaEventElapsedTime(&ms, start, stop);
        if (r >= warmup) global_ms += ms;
    }
    global_ms /= runs;
    printf("| Global Memory       | %8.3f | %13.1f  | %8.3fx |\n",
           global_ms, (double)N/(global_ms*1e-3)/1e9, 1.0);

    float ms32 = run_shared_test<32>(d_v, d_l, d_h, d_viol, N, numBlocks, blockSize, warmup, runs);
    printf("| Shared Tile 32      | %8.3f | %13.1f  | %8.3fx |\n",
           ms32, (double)N/(ms32*1e-3)/1e9, global_ms/ms32);

    float ms64 = run_shared_test<64>(d_v, d_l, d_h, d_viol, N, numBlocks, blockSize, warmup, runs);
    printf("| Shared Tile 64      | %8.3f | %13.1f  | %8.3fx |\n",
           ms64, (double)N/(ms64*1e-3)/1e9, global_ms/ms64);

    float ms128 = run_shared_test<128>(d_v, d_l, d_h, d_viol, N, numBlocks, blockSize, warmup, runs);
    printf("| Shared Tile 128     | %8.3f | %13.1f  | %8.3fx |\n",
           ms128, (double)N/(ms128*1e-3)/1e9, global_ms/ms128);

    float ms256 = run_shared_test<256>(d_v, d_l, d_h, d_viol, N, numBlocks, blockSize, warmup, runs);
    printf("| Shared Tile 256     | %8.3f | %13.1f  | %8.3fx |\n",
           ms256, (double)N/(ms256*1e-3)/1e9, global_ms/ms256);

    free(hv); free(hl); free(hh);
    cudaFree(d_v); cudaFree(d_l); cudaFree(d_h); cudaFree(d_viol);
    cudaEventDestroy(start); cudaEventDestroy(stop);
}

// ============================================================================
// Experiment 4: Warp-Level Primitives
// ============================================================================

__global__ void warp_shuffle_reduce(const int8_t* __restrict__ values,
                                      const int8_t* __restrict__ lo_bounds,
                                      const int8_t* __restrict__ hi_bounds,
                                      int32_t* __restrict__ violations,
                                      int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    int local = 0;

    for (int i = idx; i < N; i += stride) {
        if (values[i] < lo_bounds[i] || values[i] > hi_bounds[i])
            local++;
    }

    for (int offset = 16; offset > 0; offset /= 2)
        local += __shfl_down_sync(0xFFFFFFFF, local, offset);

    if (threadIdx.x % 32 == 0)
        atomicAdd(violations, local);
}

__global__ void warp_ballot_reduce(const int8_t* __restrict__ values,
                                     const int8_t* __restrict__ lo_bounds,
                                     const int8_t* __restrict__ hi_bounds,
                                     int32_t* __restrict__ violations,
                                     int N, int warpCount) {
    int warpId = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int laneId = threadIdx.x % 32;
    int totalWarps = (blockDim.x * gridDim.x) / 32;
    int local = 0;

    int perWarp = N / totalWarps;
    int warpStart = warpId * perWarp;
    int warpEnd = min(warpStart + perWarp, N);

    for (int base = warpStart + laneId; base < warpEnd; base += 32) {
        unsigned ballot = 0;
        if (base < N) {
            bool violated = (values[base] < lo_bounds[base] || values[base] > hi_bounds[base]);
            ballot = __ballot_sync(0xFFFFFFFF, violated);
        }
        if (laneId == 0 && base < N) local += __popc(ballot);
    }

    for (int offset = 16; offset > 0; offset /= 2)
        local += __shfl_down_sync(0xFFFFFFFF, local, offset);

    if (laneId == 0) atomicAdd(violations, local);
}

void bench_warp_primitives() {
    printf("\n=== Experiment 4: Warp-Level Primitives ===\n\n");

    int N = 100'000'000;
    int blockSize = 256;
    int warmup = 5, runs = 20;

    int8_t *d_v, *d_l, *d_h;
    int32_t *d_viol;
    cudaMalloc(&d_v, N);
    cudaMalloc(&d_l, N);
    cudaMalloc(&d_h, N);
    cudaMalloc(&d_viol, sizeof(int32_t));

    srand(42);
    int8_t *hv = (int8_t*)malloc(N), *hl = (int8_t*)malloc(N), *hh = (int8_t*)malloc(N);
    for (int i = 0; i < N; i++) {
        hv[i] = (int8_t)(rand() % 256 - 128);
        hl[i] = (int8_t)(rand() % 100 - 50);
        hh[i] = (int8_t)(hl[i] + (rand() % 50));
    }
    cudaMemcpy(d_v, hv, N, cudaMemcpyHostToDevice);
    cudaMemcpy(d_l, hl, N, cudaMemcpyHostToDevice);
    cudaMemcpy(d_h, hh, N, cudaMemcpyHostToDevice);

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    printf("| Warps | Shuffle (ms) | Ballot+Popc (ms) | Shuffle (B/s) | Ballot (B/s) |\n");
    printf("|-------|-------------|------------------|---------------|-------------|\n");

    int warpCounts[] = {8, 16, 32, 64, 128, 256};
    for (int w = 0; w < 6; w++) {
        int numBlocks = warpCounts[w] / (blockSize / 32);
        if (numBlocks < 1) numBlocks = 1;

        float sh_ms = 0;
        for (int r = 0; r < warmup + runs; r++) {
            cudaMemset(d_viol, 0, sizeof(int32_t));
            cudaEventRecord(start);
            warp_shuffle_reduce<<<numBlocks, blockSize>>>(d_v, d_l, d_h, d_viol, N);
            cudaEventRecord(stop);
            cudaEventSynchronize(stop);
            float ms;
            cudaEventElapsedTime(&ms, start, stop);
            if (r >= warmup) sh_ms += ms;
        }
        sh_ms /= runs;

        float ba_ms = 0;
        for (int r = 0; r < warmup + runs; r++) {
            cudaMemset(d_viol, 0, sizeof(int32_t));
            cudaEventRecord(start);
            warp_ballot_reduce<<<numBlocks, blockSize>>>(d_v, d_l, d_h, d_viol, N, warpCounts[w]);
            cudaEventRecord(stop);
            cudaEventSynchronize(stop);
            float ms;
            cudaEventElapsedTime(&ms, start, stop);
            if (r >= warmup) ba_ms += ms;
        }
        ba_ms /= runs;

        printf("| %5d | %11.3f | %16.3f | %13.1f | %11.1f |\n",
               warpCounts[w], sh_ms, ba_ms,
               (double)N/(sh_ms*1e-3)/1e9, (double)N/(ba_ms*1e-3)/1e9);
    }

    free(hv); free(hl); free(hh);
    cudaFree(d_v); cudaFree(d_l); cudaFree(d_h); cudaFree(d_viol);
    cudaEventDestroy(start); cudaEventDestroy(stop);
}
