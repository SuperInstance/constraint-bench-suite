// ============================================================================
// Scalar Baseline for Eisenstein Integer Constraint Checking
// ============================================================================
// No SIMD — pure C scalar implementations across all precisions.
// Use as reference for comparing against AVX-512 / CUDA results.
//
// Compile: gcc -O3 -o scalar_bench scalar_bench.c -lm
// Run:     ./scalar_bench
// ============================================================================

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <time.h>
#include <math.h>
#include <string.h>

#define ITERS 100000000

static double elapsed_sec(struct timespec *t0, struct timespec *t1) {
    return (t1->tv_sec - t0->tv_sec) + (t1->tv_nsec - t0->tv_nsec) * 1e-9;
}

int main(void) {
    printf("Scalar Baseline: Eisenstein Norm N(a,b) = a²+ab+b² (%d ops)\n\n", ITERS);

    struct timespec t0, t1;
    volatile double sink_d = 0;
    volatile float sink_f = 0;
    volatile int32_t sink_i = 0;

    printf("| Precision | Time (s) | M ops/s  | ns/op  |\n");
    printf("|-----------|----------|----------|--------|\n");

    // FP64
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (int i = 0; i < ITERS; i++) {
        double a = (double)(i & 0xFF), b = (double)((i >> 8) & 0xFF);
        double norm = a*a + a*b + b*b;
        sink_d += norm;
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    double e = elapsed_sec(&t0, &t1);
    printf("| FP64      | %.3f    | %.1f    | %.1f   |\n", e, ITERS/e/1e6, e/ITERS*1e9);

    // FP32
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (int i = 0; i < ITERS; i++) {
        float a = (float)(i & 0xFF), b = (float)((i >> 8) & 0xFF);
        float norm = a*a + a*b + b*b;
        sink_f += norm;
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    e = elapsed_sec(&t0, &t1);
    printf("| FP32      | %.3f    | %.1f    | %.1f   |\n", e, ITERS/e/1e6, e/ITERS*1e9);

    // INT32
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (int i = 0; i < ITERS; i++) {
        int32_t a = (int32_t)(i & 0xFF), b = (int32_t)((i >> 8) & 0xFF);
        int32_t norm = a*a + a*b + b*b;
        sink_i += norm;
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    e = elapsed_sec(&t0, &t1);
    printf("| INT32     | %.3f    | %.1f    | %.1f   |\n", e, ITERS/e/1e6, e/ITERS*1e9);

    // INT64
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (int i = 0; i < ITERS; i++) {
        int64_t a = (int64_t)(i & 0xFF), b = (int64_t)((i >> 8) & 0xFF);
        int64_t norm = a*a + a*b + b*b;
        sink_i += (int32_t)norm;
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    e = elapsed_sec(&t0, &t1);
    printf("| INT64     | %.3f    | %.1f    | %.1f   |\n", e, ITERS/e/1e6, e/ITERS*1e9);

    // INT16
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (int i = 0; i < ITERS; i++) {
        int16_t a = (int16_t)(i & 0xFF), b = (int16_t)((i >> 8) & 0xFF);
        int16_t norm = a*a + a*b + b*b;
        sink_i += (int32_t)norm;
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    e = elapsed_sec(&t0, &t1);
    printf("| INT16     | %.3f    | %.1f    | %.1f   |\n", e, ITERS/e/1e6, e/ITERS*1e9);

    // INT8
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (int i = 0; i < ITERS; i++) {
        int8_t a = (int8_t)(i & 0x7F), b = (int8_t)((i >> 8) & 0x7F);
        int32_t norm = (int32_t)a*a + (int32_t)a*b + (int32_t)b*b;
        sink_i += norm;
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    e = elapsed_sec(&t0, &t1);
    printf("| INT8      | %.3f    | %.1f    | %.1f   |\n", e, ITERS/e/1e6, e/ITERS*1e9);

    printf("\nDone.\n");
    (void)sink_d; (void)sink_f; (void)sink_i;
    return 0;
}
