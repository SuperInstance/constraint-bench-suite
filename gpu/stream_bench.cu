// ============================================================================
// CUDA Stream Pipelining Benchmark
// ============================================================================
// Measures overlap benefit of multi-stream pipelining for constraint checking.
// Tests batch sizes from 1K to 10M with 3-stream pipeline vs single-stream.
//
// Compile: nvcc -O3 -arch=sm_86 -o stream_bench stream_bench.cu
// Run:     ./stream_bench
// ============================================================================

#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cuda_runtime.h>

__global__ void check_constraints(const int8_t* __restrict__ values,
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

int main() {
    printf("=== CUDA Stream Pipelining Benchmark ===\n\n");

    int totalN = 100'000'000;
    int batchSizes[] = {1000, 10000, 100000, 1000000, 10000000};
    int numStreams = 3;
    int blockSize = 256, numBlocks = 128;
    int warmup = 3, runs = 10;

    int8_t *h_v = (int8_t*)malloc(totalN);
    int8_t *h_l = (int8_t*)malloc(totalN);
    int8_t *h_h = (int8_t*)malloc(totalN);
    int32_t *h_viol = (int32_t*)malloc(numStreams * sizeof(int32_t));

    srand(42);
    for (int i = 0; i < totalN; i++) {
        h_v[i] = (int8_t)(rand() % 256 - 128);
        h_l[i] = (int8_t)(rand() % 100 - 50);
        h_h[i] = (int8_t)(h_l[i] + (rand() % 50));
    }

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    printf("| Batch Size | Single (ms) | Pipeline (ms) | Single (B/s) | Pipeline (B/s) | Speedup |\n");
    printf("|-----------|------------|--------------|-------------|---------------|--------|\n");

    for (int b = 0; b < 5; b++) {
        int batchSize = batchSizes[b];
        int numBatches = totalN / batchSize;

        // Single stream
        int8_t *d_vs, *d_ls, *d_hs;
        int32_t *d_vio;
        cudaMalloc(&d_vs, batchSize);
        cudaMalloc(&d_ls, batchSize);
        cudaMalloc(&d_hs, batchSize);
        cudaMalloc(&d_vio, sizeof(int32_t));

        float single_ms = 0;
        for (int r = 0; r < warmup + runs; r++) {
            cudaEventRecord(start);
            for (int i = 0; i < numBatches; i++) {
                int off = i * batchSize;
                cudaMemcpy(d_vs, h_v+off, batchSize, cudaMemcpyHostToDevice);
                cudaMemcpy(d_ls, h_l+off, batchSize, cudaMemcpyHostToDevice);
                cudaMemcpy(d_hs, h_h+off, batchSize, cudaMemcpyHostToDevice);
                cudaMemset(d_vio, 0, sizeof(int32_t));
                check_constraints<<<numBlocks, blockSize>>>(d_vs, d_ls, d_hs, d_vio, batchSize);
                cudaMemcpy(h_viol, d_vio, sizeof(int32_t), cudaMemcpyDeviceToHost);
            }
            cudaEventRecord(stop);
            cudaEventSynchronize(stop);
            float ms;
            cudaEventElapsedTime(&ms, start, stop);
            if (r >= warmup) single_ms += ms;
        }
        single_ms /= runs;
        cudaFree(d_vs); cudaFree(d_ls); cudaFree(d_hs); cudaFree(d_vio);

        // Pipeline with 3 streams
        int8_t *d_vp[3], *d_lp[3], *d_hp[3];
        int32_t *d_viop[3];
        cudaStream_t streams[3];
        for (int s = 0; s < numStreams; s++) {
            cudaMalloc(&d_vp[s], batchSize);
            cudaMalloc(&d_lp[s], batchSize);
            cudaMalloc(&d_hp[s], batchSize);
            cudaMalloc(&d_viop[s], sizeof(int32_t));
            cudaStreamCreate(&streams[s]);
        }

        float pipe_ms = 0;
        for (int r = 0; r < warmup + runs; r++) {
            cudaEventRecord(start);
            for (int i = 0; i < numBatches; i++) {
                int s = i % numStreams;
                cudaStreamSynchronize(streams[s]);
                int off = i * batchSize;
                cudaMemcpyAsync(d_vp[s], h_v+off, batchSize, cudaMemcpyHostToDevice, streams[s]);
                cudaMemcpyAsync(d_lp[s], h_l+off, batchSize, cudaMemcpyHostToDevice, streams[s]);
                cudaMemcpyAsync(d_hp[s], h_h+off, batchSize, cudaMemcpyHostToDevice, streams[s]);
                cudaMemsetAsync(d_viop[s], 0, sizeof(int32_t), streams[s]);
                check_constraints<<<numBlocks, blockSize, 0, streams[s]>>>(
                    d_vp[s], d_lp[s], d_hp[s], d_viop[s], batchSize);
                cudaMemcpyAsync(h_viol+s, d_viop[s], sizeof(int32_t), cudaMemcpyDeviceToHost, streams[s]);
            }
            for (int s = 0; s < numStreams; s++) cudaStreamSynchronize(streams[s]);
            cudaEventRecord(stop);
            cudaEventSynchronize(stop);
            float ms;
            cudaEventElapsedTime(&ms, start, stop);
            if (r >= warmup) pipe_ms += ms;
        }
        pipe_ms /= runs;

        printf("| %9d | %10.3f | %12.3f | %11.1f | %13.1f | %5.2fx |\n",
               batchSize, single_ms, pipe_ms,
               (double)totalN/(single_ms*1e-3)/1e9,
               (double)totalN/(pipe_ms*1e-3)/1e9,
               single_ms/pipe_ms);

        for (int s = 0; s < numStreams; s++) {
            cudaFree(d_vp[s]); cudaFree(d_lp[s]); cudaFree(d_hp[s]); cudaFree(d_viop[s]);
            cudaStreamDestroy(streams[s]);
        }
    }

    free(h_v); free(h_l); free(h_h); free(h_viol);
    cudaEventDestroy(start); cudaEventDestroy(stop);
    return 0;
}
