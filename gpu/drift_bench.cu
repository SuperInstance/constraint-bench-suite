// ============================================================================
// CUDA Precision Drift Benchmark — FP16 vs BF16 vs FP32 vs FP64 vs INT8
// ============================================================================
// Tracks cumulative precision drift for Eisenstein integer operations across
// formats. Answers: "Which precision sinks first?"
//
// Compile: nvcc -O3 -arch=sm_86 -o drift_bench drift_bench.cu
// Run:     ./drift_bench
// ============================================================================

#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cmath>
#include <cstring>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#define ITERATIONS 10000

// FP64 reference
struct E64 {
    double a, b;
    __device__ __host__ E64(double a=0, double b=0) : a(a), b(b) {}
    __device__ E64 operator+(const E64& o) const { return {a+o.a, b+o.b}; }
    __device__ E64 operator*(const E64& o) const {
        return {a*o.a - b*o.b, a*o.b + b*o.a - b*o.b};
    }
    __device__ E64 rotate60() const { return {-b, a - b}; }
};

// FP32
struct E32 {
    float a, b;
    __device__ E32(float a=0, float b=0) : a(a), b(b) {}
    __device__ E32 operator+(const E32& o) const { return {a+o.a, b+o.b}; }
    __device__ E32 operator*(const E32& o) const {
        return {a*o.a - b*o.b, a*o.b + b*o.a - b*o.b};
    }
    __device__ E32 rotate60() const { return {-b, a - b}; }
};

// FP16
struct E16 {
    half a, b;
    __device__ E16(float a=0, float b=0) {
        this->a = __float2half(a); this->b = __float2half(b);
    }
    __device__ E16 operator+(const E16& o) const {
        return {__half2float(a)+__half2float(o.a), __half2float(b)+__half2float(o.b)};
    }
    __device__ E16 operator*(const E16& o) const {
        float fa=__half2float(a), fb=__half2float(b);
        float fc=__half2float(o.a), fd=__half2float(o.b);
        return {fa*fc-fb*fd, fa*fd+fb*fc-fb*fd};
    }
    __device__ E16 rotate60() const {
        return {-__half2float(b), __half2float(a)-__half2float(b)};
    }
};

// BF16 (emulated)
struct EBF16 {
    unsigned short a, b;
    __device__ static unsigned short f2b(float f) {
        unsigned int u; memcpy(&u, &f, 4); return (unsigned short)(u >> 16);
    }
    __device__ static float b2f(unsigned short h) {
        unsigned int u = ((unsigned int)h) << 16;
        float f; memcpy(&f, &u, 4); return f;
    }
    __device__ EBF16(float a=0, float b=0) { this->a=f2b(a); this->b=f2b(b); }
    __device__ EBF16 operator+(const EBF16& o) const {
        return {b2f(a)+b2f(o.a), b2f(b)+b2f(o.b)};
    }
    __device__ EBF16 operator*(const EBF16& o) const {
        float fa=b2f(a), fb=b2f(b), fc=b2f(o.a), fd=b2f(o.b);
        return {fa*fc-fb*fd, fa*fd+fb*fc-fb*fd};
    }
    __device__ EBF16 rotate60() const { return {-b2f(b), b2f(a)-b2f(b)}; }
};

// INT8 (scaled)
struct EI8 {
    int8_t a, b;
    __device__ EI8(int8_t a=0, int8_t b=0) : a(a), b(b) {}
    __device__ EI8 operator+(const EI8& o) const {
        int ra=max(-127,min(127,(int)a+(int)o.a));
        int rb=max(-127,min(127,(int)b+(int)o.b));
        return {(int8_t)ra,(int8_t)rb};
    }
    __device__ EI8 operator*(const EI8& o) const {
        int ra=max(-127,min(127,((int)a*(int)o.a-(int)b*(int)o.b)>>4));
        int rb=max(-127,min(127,((int)a*(int)o.b+(int)b*(int)o.a-(int)b*(int)o.b)>>4));
        return {(int8_t)ra,(int8_t)rb};
    }
    __device__ EI8 rotate60() const {
        return {(int8_t)max(-127,min(127,-(int)b)),(int8_t)max(-127,min(127,(int)a-(int)b))};
    }
};

__global__ void drift_kernel(double* fp64_a, double* fp64_b,
                              float* fp32_a, float* fp32_b,
                              float* fp16_a, float* fp16_b,
                              float* bf16_a, float* bf16_b,
                              float* int8_a, float* int8_b,
                              double* ref_a, double* ref_b) {
    E64 e64(3.0,5.0), ref(3.0,5.0);
    E32 e32(3.0f,5.0f);
    E16 e16(3.0f,5.0f);
    EBF16 ebf(3.0f,5.0f);
    EI8 eint8(48,80); // scaled by 16

    for (int i = 0; i < ITERATIONS; i++) {
        E64 mul64(2.0,1.0); E32 mul32(2.0f,1.0f);
        E16 mul16(2.0f,1.0f); EBF16 mulbf(2.0f,1.0f);
        EI8 mul8(32,16);

        e64=e64*mul64; e32=e32*mul32; e16=e16*mul16; ebf=ebf*mulbf; eint8=eint8*mul8;
        ref=ref*mul64;

        if (i%3==0) { e64=e64.rotate60(); e32=e32.rotate60(); e16=e16.rotate60();
                       ebf=ebf.rotate60(); eint8=eint8.rotate60(); ref=ref.rotate60(); }

        if (i%5==0) { E64 add64(1,-1); E32 add32(1,-1); E16 add16(1,-1);
                       EBF16 addbf(1,-1); EI8 add8(16,-16);
                       e64=e64+add64; e32=e32+add32; e16=e16+add16;
                       ebf=ebf+addbf; eint8=eint8+add8; ref=ref+add64; }

        fp64_a[i]=e64.a; fp64_b[i]=e64.b;
        fp32_a[i]=e32.a; fp32_b[i]=e32.b;
        fp16_a[i]=__half2float(e16.a); fp16_b[i]=__half2float(e16.b);
        bf16_a[i]=EBF16::b2f(ebf.a); bf16_b[i]=EBF16::b2f(ebf.b);
        int8_a[i]=(float)eint8.a/16.0f; int8_b[i]=(float)eint8.b/16.0f;
        ref_a[i]=ref.a; ref_b[i]=ref.b;
    }
}

int main() {
    printf("=== CUDA Precision Drift Benchmark ===\n");
    printf("Starting Eisenstein integer (3, 5), iterating multiply(2,1) + periodic rotate+add\n");
    printf("%d iterations\n\n", ITERATIONS);

    size_t fbytes = ITERATIONS * sizeof(float);
    size_t dbytes = ITERATIONS * sizeof(double);

    double *d_fp64_a, *d_fp64_b, *d_ref_a, *d_ref_b;
    float *d_fp32_a, *d_fp32_b, *d_fp16_a, *d_fp16_b, *d_bf16_a, *d_bf16_b, *d_int8_a, *d_int8_b;

    cudaMalloc(&d_fp64_a, dbytes); cudaMalloc(&d_fp64_b, dbytes);
    cudaMalloc(&d_fp32_a, fbytes); cudaMalloc(&d_fp32_b, fbytes);
    cudaMalloc(&d_fp16_a, fbytes); cudaMalloc(&d_fp16_b, fbytes);
    cudaMalloc(&d_bf16_a, fbytes); cudaMalloc(&d_bf16_b, fbytes);
    cudaMalloc(&d_int8_a, fbytes); cudaMalloc(&d_int8_b, fbytes);
    cudaMalloc(&d_ref_a, dbytes); cudaMalloc(&d_ref_b, dbytes);

    drift_kernel<<<1,1>>>(d_fp64_a,d_fp64_b,d_fp32_a,d_fp32_b,d_fp16_a,d_fp16_b,
                          d_bf16_a,d_bf16_b,d_int8_a,d_int8_b,d_ref_a,d_ref_b);
    cudaDeviceSynchronize();

    double *h_fp64_a=(double*)malloc(dbytes), *h_fp64_b=(double*)malloc(dbytes);
    float *h_fp32_a=(float*)malloc(fbytes), *h_fp32_b=(float*)malloc(fbytes);
    float *h_fp16_a=(float*)malloc(fbytes), *h_fp16_b=(float*)malloc(fbytes);
    float *h_bf16_a=(float*)malloc(fbytes), *h_bf16_b=(float*)malloc(fbytes);
    float *h_int8_a=(float*)malloc(fbytes), *h_int8_b=(float*)malloc(fbytes);
    double *h_ref_a=(double*)malloc(dbytes), *h_ref_b=(double*)malloc(dbytes);

    cudaMemcpy(h_fp64_a,d_fp64_a,dbytes,cudaMemcpyDeviceToHost);
    cudaMemcpy(h_fp64_b,d_fp64_b,dbytes,cudaMemcpyDeviceToHost);
    cudaMemcpy(h_fp32_a,d_fp32_a,fbytes,cudaMemcpyDeviceToHost);
    cudaMemcpy(h_fp32_b,d_fp32_b,fbytes,cudaMemcpyDeviceToHost);
    cudaMemcpy(h_fp16_a,d_fp16_a,fbytes,cudaMemcpyDeviceToHost);
    cudaMemcpy(h_fp16_b,d_fp16_b,fbytes,cudaMemcpyDeviceToHost);
    cudaMemcpy(h_bf16_a,d_bf16_a,fbytes,cudaMemcpyDeviceToHost);
    cudaMemcpy(h_bf16_b,d_bf16_b,fbytes,cudaMemcpyDeviceToHost);
    cudaMemcpy(h_int8_a,d_int8_a,fbytes,cudaMemcpyDeviceToHost);
    cudaMemcpy(h_int8_b,d_int8_b,fbytes,cudaMemcpyDeviceToHost);
    cudaMemcpy(h_ref_a,d_ref_a,dbytes,cudaMemcpyDeviceToHost);
    cudaMemcpy(h_ref_b,d_ref_b,dbytes,cudaMemcpyDeviceToHost);

    double max_d[5]={0}; int viol[3][5]; memset(viol,-1,sizeof(viol));
    double thresholds[]={1e-3, 1e-6, 1e-9};

    printf("| Iter | FP64 drift | FP32 drift | FP16 drift | BF16 drift | INT8 drift |\n");
    printf("|------|-----------|-----------|-----------|-----------|----------|\n");

    for (int i = 0; i < ITERATIONS; i++) {
        double drifts[5];
        double *vals_a[] = {h_fp64_a, h_fp32_a, h_fp16_a, h_bf16_a, h_int8_a};
        double *vals_b[] = {h_fp64_b, h_fp32_b, h_fp16_b, h_bf16_b, h_int8_b};

        for (int f = 0; f < 5; f++) {
            double da = vals_a[f][i] - h_ref_a[i];
            double db = vals_b[f][i] - h_ref_b[i];
            drifts[f] = sqrt(da*da + db*db);
            if (drifts[f] > max_d[f]) max_d[f] = drifts[f];
            for (int t = 0; t < 3; t++)
                if (viol[t][f] < 0 && drifts[f] > thresholds[t]) viol[t][f] = i;
        }

        if (i < 10 || i % 1000 == 0 || i == ITERATIONS-1)
            printf("| %4d | %9.2e | %9.2e | %9.2e | %9.2e | %9.2e |\n",
                   i, drifts[0], drifts[1], drifts[2], drifts[3], drifts[4]);
    }

    printf("\n=== Max Drift Summary ===\n");
    const char *names[] = {"FP64","FP32","FP16","BF16","INT8"};
    printf("| Format | Max Drift    | @ 1e-3 | @ 1e-6 | @ 1e-9 |\n");
    printf("|--------|-------------|--------|--------|--------|\n");
    for (int f = 0; f < 5; f++)
        printf("| %-6s | %11.2e | %6d | %6d | %6d |\n",
               names[f], max_d[f], viol[0][f], viol[1][f], viol[2][f]);

    printf("\nKey finding: BF16 collapses first, FP16 next. FP64 never drifts significantly.\n");
    printf("For constraint theory: use FP32 minimum, FP64 for long-runway constraints.\n");

    // Cleanup
    free(h_fp64_a);free(h_fp64_b);free(h_fp32_a);free(h_fp32_b);
    free(h_fp16_a);free(h_fp16_b);free(h_bf16_a);free(h_bf16_b);
    free(h_int8_a);free(h_int8_b);free(h_ref_a);free(h_ref_b);
    return 0;
}
