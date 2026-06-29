#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <omp.h>

void matrix_multiply(const double *A, const double *B, double *C, int N) {
    #pragma omp parallel for collapse(2) schedule(static)
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            double sum = 0.0;
            for (int k = 0; k < N; k++)
                sum += A[i * N + k] * B[k * N + j];
            C[i * N + j] = sum;
        }
    }
}

int main(int argc, char **argv) {
    int N = 1024;
    int do_print = 0;
    int read_input = 0;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--print") == 0) do_print = 1;
        else if (strcmp(argv[i], "--input") == 0) read_input = 1;
        else {
            int v = atoi(argv[i]);
            if (v > 0) N = v;
        }
    }

    size_t total = (size_t)N * (size_t)N;
    double *A = (double*)malloc(total * sizeof(double));
    double *B = (double*)malloc(total * sizeof(double));
    double *C = (double*)malloc(total * sizeof(double));
    if (!A || !B || !C) {
        fprintf(stderr, "Allocation failed for N=%d\n", N);
        return 1;
    }

    if (read_input) {
        for (int i = 0; i < N; ++i)
            for (int j = 0; j < N; ++j)
                if (scanf("%lf", &A[i * N + j]) != 1) { fprintf(stderr, "Insufficient input for A\n"); return 1; }
        for (int i = 0; i < N; ++i)
            for (int j = 0; j < N; ++j)
                if (scanf("%lf", &B[i * N + j]) != 1) { fprintf(stderr, "Insufficient input for B\n"); return 1; }
    } else {
        for (int i = 0; i < N; ++i)
            for (int j = 0; j < N; ++j) {
                A[i * N + j] = (double)(i + j);
                B[i * N + j] = (double)(i - j);
            }
    }

    double start = omp_get_wtime();
    matrix_multiply(A, B, C, N);
    double end = omp_get_wtime();
    printf("Time: %.6f seconds\n", end - start);

    if (do_print) {
        for (int i = 0; i < N; ++i) {
            for (int j = 0; j < N; ++j) {
                printf("%.6f", C[i * N + j]);
                if (j + 1 < N) putchar(' ');
            }
            putchar('\n');
        }
    }

    free(A);
    free(B);
    free(C);
    return 0;
}