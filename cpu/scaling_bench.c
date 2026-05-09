// ============================================================================
// CPU Scaling & Cache Benchmark for Eisenstein Integer Constraint Checking
// ============================================================================
// Multi-core scaling, cache hierarchy effects, memory bandwidth, prefetch,
// NUMA/topology, and frequency analysis.
//
// Compile: gcc -O3 -mavx512f -mavx512bw -o scaling_bench scaling_bench.c -lpthread -lm
// Run:     ./scaling_bench          (interactive menu)
//          ./scaling_bench --all    (run all experiments)
// ============================================================================

#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <time.h>
#include <math.h>
#include <pthread.h>
#include <sched.h>
#include <x86intrin.h>

#define TOTAL_CONSTRAINTS (100UL * 1000 * 1000)
#define REPEATS 3

// ======== Timing ========

static double g_tsc_freq_ghz;

static double calibrate_tsc(void) {
    struct timespec ts0, ts1;
    clock_gettime(CLOCK_MONOTONIC, &ts0);
    unsigned long long t0 = __rdtsc();
    usleep(500000);
    unsigned long long t1 = __rdtsc();
    clock_gettime(CLOCK_MONOTONIC, &ts1);
    double elapsed = (ts1.tv_sec - ts0.tv_sec) + (ts1.tv_nsec - ts0.tv_nsec) / 1e9;
    return (t1 - t0) / elapsed / 1e9;
}

static double elapsed_ms(struct timespec *t0, struct timespec *t1) {
    return ((t1->tv_sec - t0->tv_sec) + (t1->tv_nsec - t0->tv_nsec) * 1e-9) * 1000.0;
}

// ======== Shared data ========

static unsigned char *g_data;
static unsigned long long g_ntriples;

typedef struct {
    int cpu;
    unsigned long long start;
    unsigned long long count;
    unsigned long long cycles;
    unsigned long long checks;
    unsigned long long sink;
} thread_arg_t;

static void pin_thread(int cpu) {
    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);
    CPU_SET(cpu, &cpuset);
    pthread_setaffinity_np(pthread_self(), sizeof(cpuset), &cpuset);
}

static void *scaling_worker(void *arg) {
    thread_arg_t *ta = (thread_arg_t *)arg;
    pin_thread(ta->cpu);

    unsigned long long n = ta->count / 3;
    unsigned long long t0 = __rdtsc();
    volatile unsigned long long sink = 0;
    unsigned long long valid = 0;

    for (unsigned long long i = 0; i < n; i++) {
        unsigned long long idx = ta->start + i * 3;
        unsigned char a = g_data[idx];
        unsigned char b = g_data[idx + 1];
        unsigned char c = g_data[idx + 2];
        unsigned int sum = (unsigned int)a + (unsigned int)b;
        if (sum >= (unsigned int)c) valid++;
        sum = (sum * 31 + c * 17) ^ (a * b + 1);
        sink += sum;
    }

    ta->cycles = __rdtsc() - t0;
    ta->checks = n;
    ta->sink = sink;
    return NULL;
}

// ======== Experiment 1: Multi-Core Scaling ========

static void bench_scaling(void) {
    printf("\n=== Experiment 1: Multi-Core Scaling (100M constraints) ===\n\n");

    unsigned long long data_size = TOTAL_CONSTRAINTS * 3;
    g_data = (unsigned char *)malloc(data_size);
    srand(42);
    for (unsigned long long i = 0; i < data_size; i++)
        g_data[i] = (unsigned char)(rand() & 0xFF);

    int thread_counts[] = {1, 2, 4, 6, 8, 12, 16, 20, 24};
    int nconfigs = sizeof(thread_counts) / sizeof(thread_counts[0]);

    printf("| Threads | Wall (ms) | Throughput (M/s) | Speedup | Efficiency |\n");
    printf("|---------|-----------|------------------|---------|------------|\n");

    double baseline = 0;

    for (int ci = 0; ci < nconfigs; ci++) {
        int nt = thread_counts[ci];
        double best_tp = 0, best_wall = 0;

        for (int rep = 0; rep < REPEATS; rep++) {
            pthread_t *threads = (pthread_t *)malloc(nt * sizeof(pthread_t));
            thread_arg_t *args = (thread_arg_t *)malloc(nt * sizeof(thread_arg_t));
            unsigned long long bytes_per_thread = (TOTAL_CONSTRAINTS / nt) * 3;

            struct timespec wall0, wall1;
            clock_gettime(CLOCK_MONOTONIC, &wall0);

            for (int t = 0; t < nt; t++) {
                args[t].cpu = t;
                args[t].start = t * bytes_per_thread;
                args[t].count = bytes_per_thread;
                args[t].cycles = 0;
                args[t].checks = 0;
                pthread_create(&threads[t], NULL, scaling_worker, &args[t]);
            }

            unsigned long long total_checks = 0;
            for (int t = 0; t < nt; t++) {
                pthread_join(threads[t], NULL);
                total_checks += args[t].checks;
            }

            clock_gettime(CLOCK_MONOTONIC, &wall1);
            double wall = elapsed_ms(&wall0, &wall1);
            double tp = total_checks / (wall * 1e-3) / 1e6;
            if (tp > best_tp) { best_tp = tp; best_wall = wall; }

            free(threads); free(args);
        }

        if (ci == 0) baseline = best_tp;
        printf("| %7d | %9.1f | %16.1f | %7.2fx | %9.1f%% |\n",
               nt, best_wall, best_tp, best_tp / baseline, (best_tp / baseline) / nt * 100);
    }

    free(g_data);
}

// ======== Experiment 2: Cache Hierarchy ========

static unsigned long long cache_check(const unsigned char *data, unsigned long long ntriples,
                                       unsigned long long *out_cycles) {
    unsigned long long t0 = __rdtsc();
    unsigned long long valid = 0;
    volatile unsigned long long sink = 0;

    for (unsigned long long i = 0; i < ntriples; i++) {
        unsigned char a = data[i*3], b = data[i*3+1], c = data[i*3+2];
        unsigned int sum = (unsigned int)a + (unsigned int)b;
        if (sum >= (unsigned int)c) valid++;
        sum = (sum * 31 + c * 17) ^ (a * b + 1);
        sink += sum;
    }

    *out_cycles = __rdtsc() - t0;
    return valid + sink;
}

static void bench_cache(void) {
    printf("\n=== Experiment 2: Cache Hierarchy Effect ===\n\n");

    // Pin to CPU 0
    cpu_set_t cpuset; CPU_ZERO(&cpuset); CPU_SET(0, &cpuset);
    sched_setaffinity(0, sizeof(cpuset), &cpuset);

    typedef struct { const char *label; unsigned long long bytes; } cfg_t;
    cfg_t configs[] = {
        {"L1 (32KB)",    32*1024ULL},
        {"L2 (512KB)",   512*1024ULL},
        {"L2 (1MB)",     1*1024*1024ULL},
        {"L3 (12MB)",    12*1024*1024ULL},
        {"L3 (16MB)",    16*1024*1024ULL},
        {"RAM (64MB)",   64*1024*1024ULL},
        {"RAM (256MB)",  256*1024*1024ULL},
        {"RAM (512MB)",  512*1024*1024ULL},
        {"RAM (1GB)",    1ULL*1024*1024*1024},
    };
    int nconfigs = sizeof(configs) / sizeof(configs[0]);

    printf("| Level       | Data Size | Wall (ms) | Throughput (M/s) | Cycles/op | Bytes/cycle |\n");
    printf("|-------------|-----------|-----------|------------------|-----------|-------------|\n");

    for (int ci = 0; ci < nconfigs; ci++) {
        unsigned long long nbytes = configs[ci].bytes;
        unsigned long long ntriples = nbytes / 3;

        unsigned char *data = (unsigned char *)malloc(nbytes);
        if (!data) { printf("| %-11s | ALLOC FAILED %llu bytes    |\n", configs[ci].label, nbytes); continue; }
        srand(42);
        for (unsigned long long i = 0; i < nbytes; i++) data[i] = rand() & 0xFF;

        // Warmup
        unsigned long long wc;
        cache_check(data, ntriples > 10000 ? 10000 : ntriples, &wc);

        double best_tp = 0, best_wall = 0;
        unsigned long long best_cyc = 0;

        for (int rep = 0; rep < 3; rep++) {
            struct timespec ts0, ts1;
            unsigned long long cycles;
            clock_gettime(CLOCK_MONOTONIC, &ts0);
            cache_check(data, ntriples, &cycles);
            clock_gettime(CLOCK_MONOTONIC, &ts1);
            double wall = elapsed_ms(&ts0, &ts1);
            double tp = ntriples / (wall * 1e-3) / 1e6;
            if (tp > best_tp) { best_tp = tp; best_wall = wall; best_cyc = cycles; }
        }

        printf("| %-11s | %7.1fKB | %9.1f | %16.1f | %9.1f | %11.2f |\n",
               configs[ci].label, nbytes/1024.0, best_wall, best_tp,
               (double)best_cyc/ntriples, (double)nbytes/best_cyc);
        free(data);
    }
}

// ======== Experiment 3: Memory Bandwidth ========

static void bench_bandwidth(void) {
    printf("\n=== Experiment 3: Memory Bandwidth (256MB working set) ===\n\n");

    cpu_set_t cpuset; CPU_ZERO(&cpuset); CPU_SET(0, &cpuset);
    sched_setaffinity(0, sizeof(cpuset), &cpuset);

    unsigned long long data_bytes = 256UL * 1024 * 1024;
    unsigned long long ntriples = data_bytes / 3;

    unsigned char *data = (unsigned char *)malloc(data_bytes);
    srand(42);
    for (unsigned long long i = 0; i < data_bytes; i++) data[i] = rand() & 0xFF;

    // Sequential
    {
        struct timespec ts0, ts1;
        unsigned long long cycles;
        clock_gettime(CLOCK_MONOTONIC, &ts0);
        cache_check(data, ntriples, &cycles);
        clock_gettime(CLOCK_MONOTONIC, &ts1);
        double wall_s = elapsed_ms(&ts0, &ts1) / 1000.0;
        printf("--- Sequential ---\n");
        printf("  Throughput: %.1f M tri/s | BW: %.2f GB/s | %.1f cycles/op\n",
               ntriples/wall_s/1e6, data_bytes/wall_s/1e9, (double)cycles/ntriples);
    }

    // Strided
    printf("\n--- Strided Access ---\n");
    printf("| Stride | Throughput (M/s) | BW (GB/s) | Cycles/op |\n");
    printf("|--------|------------------|-----------|----------|\n");

    int strides[] = {2, 4, 8, 16, 32};
    for (int si = 0; si < 5; si++) {
        int stride = strides[si];
        unsigned long long naccess = ntriples / stride;

        struct timespec ts0, ts1;
        unsigned long long t0 = __rdtsc();
        volatile unsigned long long sink = 0;

        clock_gettime(CLOCK_MONOTONIC, &ts0);
        for (unsigned long long i = 0; i < ntriples; i += stride) {
            unsigned char a = data[i*3], b = data[i*3+1], c = data[i*3+2];
            unsigned int sum = (unsigned int)a + (unsigned int)b;
            if (sum >= (unsigned int)c) sink++;
            sink += sum;
        }
        unsigned long long t1 = __rdtsc();
        clock_gettime(CLOCK_MONOTONIC, &ts1);

        double wall_s = elapsed_ms(&ts0, &ts1) / 1000.0;
        double bytes_read = (double)naccess * 3;

        printf("| %6d | %16.1f | %9.2f | %8.1f |\n",
               stride, naccess/wall_s/1e6, bytes_read/wall_s/1e9,
               (double)(t1-t0)/naccess);
    }

    // Random
    printf("\n--- Random Access ---\n");
    unsigned long long nrandom = 10UL * 1000 * 1000;
    unsigned long long *indices = (unsigned long long *)malloc(nrandom * sizeof(unsigned long long));
    for (unsigned long long i = 0; i < nrandom; i++)
        indices[i] = rand() % (ntriples / 2);

    {
        struct timespec ts0, ts1;
        unsigned long long t0 = __rdtsc();
        volatile unsigned long long sink = 0;

        clock_gettime(CLOCK_MONOTONIC, &ts0);
        for (unsigned long long i = 0; i < nrandom; i++) {
            unsigned long long idx = indices[i] * 3;
            unsigned char a = data[idx], b = data[idx+1], c = data[idx+2];
            unsigned int sum = (unsigned int)a + (unsigned int)b;
            if (sum >= (unsigned int)c) sink++;
            sink += sum;
        }
        unsigned long long t1 = __rdtsc();
        clock_gettime(CLOCK_MONOTONIC, &ts1);

        double wall_s = elapsed_ms(&ts0, &ts1) / 1000.0;
        printf("  Throughput: %.1f M acc/s | BW: %.2f GB/s | %.1f cycles/op\n",
               nrandom/wall_s/1e6, (double)nrandom*3/wall_s/1e9, (double)(t1-t0)/nrandom);
    }

    free(data); free(indices);
}

// ======== Experiment 4: Prefetch ========

static void bench_prefetch(void) {
    printf("\n=== Experiment 4: Prefetch Effectiveness ===\n\n");

    cpu_set_t cpuset; CPU_ZERO(&cpuset); CPU_SET(0, &cpuset);
    sched_setaffinity(0, sizeof(cpuset), &cpuset);

    typedef struct { const char *label; unsigned long long bytes; } ws_t;
    ws_t worksets[] = {
        {"L1 (32KB)",    32*1024ULL},
        {"L2 (512KB)",   512*1024ULL},
        {"L3 (12MB)",    12*1024*1024ULL},
        {"RAM (128MB)",  128*1024*1024ULL},
        {"RAM (512MB)",  512*1024*1024ULL},
    };

    printf("| Working Set | Prefetch  | Throughput (M/s) | Speedup | Cycles/op |\n");
    printf("|-------------|----------|------------------|---------|----------|\n");

    for (int wi = 0; wi < 5; wi++) {
        unsigned long long nbytes = worksets[wi].bytes;
        unsigned long long ntriples = nbytes / 3;

        unsigned char *data = (unsigned char *)malloc(nbytes);
        if (!data) continue;
        srand(42);
        for (unsigned long long i = 0; i < nbytes; i++) data[i] = rand() & 0xFF;

        double baseline = 0;

        for (int pf = 0; pf <= 4; pf++) {
            double best_tp = 0;
            unsigned long long best_cyc = 0;

            for (int rep = 0; rep < 3; rep++) {
                struct timespec ts0, ts1;
                unsigned long long t0 = __rdtsc();
                volatile unsigned long long sink = 0;

                clock_gettime(CLOCK_MONOTONIC, &ts0);
                unsigned long long tpl = 64/3; // triples per cache line
                for (unsigned long long i = 0; i < ntriples; i++) {
                    if (pf > 0) {
                        for (int a = 1; a <= pf; a++) {
                            unsigned long long pf_idx = i + (unsigned long long)a * tpl;
                            if (pf_idx < ntriples)
                                _mm_prefetch((const char*)(data + pf_idx*3), _MM_HINT_T0);
                        }
                    }
                    unsigned char a = data[i*3], b = data[i*3+1], c = data[i*3+2];
                    unsigned int sum = (unsigned int)a + (unsigned int)b;
                    if (sum >= (unsigned int)c) sink++;
                    sink += sum;
                }
                unsigned long long t1 = __rdtsc();
                clock_gettime(CLOCK_MONOTONIC, &ts1);

                double wall_s = elapsed_ms(&ts0, &ts1) / 1000.0;
                double tp = ntriples / wall_s / 1e6;
                if (tp > best_tp) { best_tp = tp; best_cyc = t1-t0; }
            }

            if (pf == 0) baseline = best_tp;
            const char *pfl = pf == 0 ? "none" : pf == 1 ? "1 line" :
                              pf == 2 ? "2 lines" : pf == 3 ? "3 lines" : "4 lines";

            printf("| %-11s | %-8s | %16.1f | %7.2fx | %9.1f |\n",
                   worksets[wi].label, pfl, best_tp, best_tp/baseline,
                   (double)best_cyc/ntriples);
        }
        printf("|-------------|----------|------------------|---------|----------|\n");
        free(data);
    }
}

// ======== Experiment 5: NUMA/Topology ========

static void *topo_worker(void *arg) {
    thread_arg_t *a = (thread_arg_t *)arg;
    pin_thread(a->cpu);

    unsigned long long t0 = __rdtsc();
    volatile unsigned long long sink = 0;

    for (unsigned long long i = 0; i < g_ntriples; i++) {
        unsigned char bv = g_data[i*3], b2 = g_data[i*3+1], c = g_data[i*3+2];
        unsigned int sum = (unsigned int)bv + (unsigned int)b2;
        if (sum >= (unsigned int)c) sink++;
        sum = (sum*31 + c*17) ^ (bv*b2 + 1);
        sink += sum;
    }

    a->cycles = __rdtsc() - t0;
    return NULL;
}

static void bench_topology(void) {
    printf("\n=== Experiment 5: NUMA/CCX Topology ===\n\n");

    unsigned long long data_bytes = 128UL * 1024 * 1024;
    g_ntriples = data_bytes / 3;
    g_data = (unsigned char *)malloc(data_bytes);
    srand(42);
    for (unsigned long long i = 0; i < data_bytes; i++) g_data[i] = rand() & 0xFF;

    // Print topology
    printf("CPU topology:\n");
    for (int cpu = 0; cpu < 24 && cpu < 12; cpu++) {
        char path[256];
        printf("  Core %2d:", cpu);
        for (int idx = 0; idx <= 3; idx++) {
            snprintf(path, sizeof(path),
                     "/sys/devices/system/cpu/cpu%d/cache/index%d/shared_cpu_list", cpu, idx);
            FILE *f = fopen(path, "r");
            if (f) {
                char buf[64];
                if (fgets(buf, sizeof(buf), f)) {
                    buf[strcspn(buf, "\n")] = 0;
                    printf(" L%d=[%s]", idx, buf);
                }
                fclose(f);
            }
        }
        printf("\n");
    }

    printf("\n| CPU A | CPU B | Wall (ms) | Throughput (M/s) | Note             |\n");
    printf("|-------|-------|-----------|------------------|------------------|\n");

    int pairs[][2] = {{0,1},{0,2},{0,12},{1,2}};
    const char *notes[] = {"SMT siblings","Different cores","Different cores","Adjacent cores"};

    for (int pi = 0; pi < 4; pi++) {
        pthread_t ta, tb;
        thread_arg_t aa = {pairs[pi][0]}, ab = {pairs[pi][1]};

        struct timespec ts0, ts1;
        clock_gettime(CLOCK_MONOTONIC, &ts0);
        pthread_create(&ta, NULL, topo_worker, &aa);
        pthread_create(&tb, NULL, topo_worker, &ab);
        pthread_join(ta, NULL);
        pthread_join(tb, NULL);
        clock_gettime(CLOCK_MONOTONIC, &ts1);

        double wall = elapsed_ms(&ts0, &ts1);
        printf("| %5d | %5d | %9.1f | %16.1f | %s |\n",
               pairs[pi][0], pairs[pi][1], wall,
               (g_ntriples*2)/(wall*1e-3)/1e6, notes[pi]);
    }

    free(g_data);
}

// ======== Menu & Main ========

static void print_menu(void) {
    printf("\n╔══════════════════════════════════════════════════════╗\n");
    printf("║  CPU Scaling & Cache Benchmark Suite                ║\n");
    printf("╠══════════════════════════════════════════════════════╣\n");
    printf("║  1. Multi-Core Scaling (1-24 threads)               ║\n");
    printf("║  2. Cache Hierarchy (L1→RAM, 32KB→1GB)             ║\n");
    printf("║  3. Memory Bandwidth (sequential/strided/random)    ║\n");
    printf("║  4. Prefetch Effectiveness                          ║\n");
    printf("║  5. NUMA/CCX Topology                               ║\n");
    printf("║  0. Run all                                         ║\n");
    printf("║  q. Quit                                            ║\n");
    printf("╚══════════════════════════════════════════════════════╝\n");
}

int main(int argc, char **argv) {
    g_tsc_freq_ghz = calibrate_tsc();
    printf("CPU Scaling Benchmark Suite\n");
    printf("TSC freq: %.4f GHz\n\n", g_tsc_freq_ghz);

    int run_all = (argc > 1 && strcmp(argv[1], "--all") == 0);

    if (run_all) {
        bench_scaling();
        bench_cache();
        bench_bandwidth();
        bench_prefetch();
        bench_topology();
        return 0;
    }

    while (1) {
        print_menu();
        printf("Select experiment: ");
        fflush(stdout);
        char buf[16];
        if (!fgets(buf, sizeof(buf), stdin)) break;

        switch (buf[0]) {
            case '1': bench_scaling(); break;
            case '2': bench_cache(); break;
            case '3': bench_bandwidth(); break;
            case '4': bench_prefetch(); break;
            case '5': bench_topology(); break;
            case '0':
                bench_scaling(); bench_cache();
                bench_bandwidth(); bench_prefetch(); bench_topology();
                break;
            case 'q': case 'Q': return 0;
        }
    }
    return 0;
}
