#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static long long now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return 1000000000LL * t.tv_sec + t.tv_nsec;
}

__attribute__((noinline))
static void project(size_t h, const double *restrict p, const double *restrict x,
                    double *restrict y) {
    int ok = 1;
    for (size_t i = 0; i < 4*h; ++i) ok &= isfinite(x[i]);
    if (!ok) abort();
    for (int i = 0; i < 4; ++i) {
        for (size_t t = 0; t < h; ++t) y[i*h+t] = 0;
        for (int j = 0; j < 4; ++j)
            for (size_t t = 0; t < h; ++t)
                y[i*h+t] += p[4*i+j] * x[j*h+t];
    }
}

int main(void) {
    enum { H = 130 };
    double a[144], x[4*H], y[4*H], p[16];
    for (int i = 0; i < 144; ++i) if (scanf("%lf", a+i) != 1) return 1;
    for (int i = 0; i < H; ++i) {
        x[i] = a[i+9] + a[i+10] + a[i+11];
        for (int j = 0; j < 3; ++j) x[(j+1)*H+i] = a[i+j];
    }
    // Orthogonal projection onto total - sum(months) = 0.
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j)
            p[4*i+j] = (i == j) - ((i == 0) == (j == 0) ? .25 : -.25);
    for (int r = 0; r < 10; ++r) {
        long long start = now();
        for (int k = 0; k < 20000; ++k) {
            project(H,p,x,y);
            __asm__ volatile("" ::: "memory");
        }
        if (r) printf("%lld\n", now()-start);
    }
    for (int i = 0; i < 4*H; ++i) printf("%.17g\n", y[i]);
}
