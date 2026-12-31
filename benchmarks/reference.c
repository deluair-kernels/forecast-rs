#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct {
    const double *panel, *grid;
    double *scores;
    size_t series, n, count;
} Job;

static void *score(void *arg) {
    const Job *job = arg;
    for (size_t i = 0; i < job->series; ++i) {
        const double *y = job->panel + i * job->n;
        for (size_t k = 0; k < job->count; k += 16) {
            size_t len = job->count - k < 16 ? job->count - k : 16;
            double alpha[16] = {0}, beta[16] = {0}, phi[16] = {0};
            double level[16], slope[16] = {0}, ss[16] = {0};
            for (size_t j = 0; j < len; ++j) {
                const double *p = job->grid + 3*(k+j);
                alpha[j] = p[0];
                beta[j] = p[0]*p[1];
                phi[j] = p[2];
            }
            for (size_t j = 0; j < 16; ++j) level[j] = y[0];
            for (size_t t = 1; t < job->n; ++t) {
                for (size_t j = 0; j < 16; ++j) {
                    double trend = phi[j]*slope[j];
                    double pred = level[j]+trend;
                    double e = y[t]-pred;
                    level[j] = pred+alpha[j]*e;
                    slope[j] = trend+beta[j]*e;
                    ss[j] += e*e;
                }
            }
            memcpy(job->scores + i*job->count+k, ss, len*sizeof(double));
        }
    }
    return NULL;
}

static long long now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return 1000000000LL*t.tv_sec + t.tv_nsec;
}

int main(void) {
    size_t n, m, count, workers;
    if (scanf("%zu%zu%zu%zu", &n, &m, &count, &workers) != 4 ||
        n < 2 || !m || !count || !workers || workers > m ||
        m > 100000 || count > 100000 || n > 10000000) return 1;
    double *x = malloc(m*n*sizeof(double)), *p = malloc(3*count*sizeof(double));
    double *out = malloc(m*count*sizeof(double));
    pthread_t *threads = calloc(workers, sizeof(*threads));
    Job *jobs = calloc(workers, sizeof(*jobs));
    if (!x || !p || !out || !threads || !jobs) return 1;
    for (size_t i=0; i<m*n; ++i) if (scanf("%lf",x+i)!=1) return 1;
    for (size_t i=0; i<3*count; ++i) if (scanf("%lf",p+i)!=1) return 1;
    size_t chunk = (m+workers-1)/workers;
    long long elapsed[10];
    for (int r=0; r<10; ++r) {
        long long start = now();
        int ok = 1;
        for (size_t i=0; i<3*count; ++i) ok &= p[i]>=0 && p[i]<=1;
        if (!ok) return 1;
        size_t launched = 0;
        for (size_t i=chunk; i<m; i+=chunk) {
            jobs[launched] = (Job){x+i*n,p,out+i*count,m-i<chunk ? m-i : chunk,n,count};
            if (pthread_create(threads+launched,NULL,score,jobs+launched)) return 1;
            ++launched;
        }
        Job first = {x,p,out,chunk,n,count};
        score(&first);
        for (size_t i=0; i<launched; ++i) if (pthread_join(threads[i],NULL)) return 1;
        for (size_t i=0; i<m*count; ++i) if (!isfinite(out[i])) return 1;
        elapsed[r] = now()-start;
    }
    for (int r=1; r<10; ++r) printf("%lld\n",elapsed[r]);
    for (size_t i=0; i<m*count; ++i) printf("%.17g\n",out[i]);
    free(x); free(p); free(out); free(threads); free(jobs);
}
