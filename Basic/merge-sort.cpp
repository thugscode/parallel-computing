#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <omp.h>

void merge(int* arr, int l, int m, int r) {
    int n1 = m - l + 1;
    int n2 = r - m;

    int* L = (int*)malloc(n1 * sizeof(int));
    int* R = (int*)malloc(n2 * sizeof(int));

    for (int i = 0; i < n1; i++)
        L[i] = arr[l + i];
    for (int j = 0; j < n2; j++)
        R[j] = arr[m + 1 + j];

    int i = 0, j = 0, k = l;
    while (i < n1 && j < n2) {
        if (L[i] <= R[j]) {
            arr[k++] = L[i++];
        } else {
            arr[k++] = R[j++];
        }
    }

    while (i < n1) {
        arr[k++] = L[i++];
    }

    while (j < n2) {
        arr[k++] = R[j++];
    }

    free(L);
    free(R);
}

void parallel_merge_sort(int* arr, int l, int r, int depth) {
    if (l >= r) return;
    int m = (l + r) / 2;

    if (depth > 0) {
        #pragma omp task shared(arr)
        parallel_merge_sort(arr, l, m, depth - 1);

        #pragma omp task shared(arr)
        parallel_merge_sort(arr, m + 1, r, depth - 1);

        #pragma omp taskwait   // wait for both halves before merging
    } else {
        parallel_merge_sort(arr, l, m, 0);
        parallel_merge_sort(arr, m + 1, r, 0);
    }
    merge(arr, l, m, r);
}

int main(int argc, char **argv) {
    int N = 1000000; // default size
    int do_print = 0;
    int read_input = 0;
    int depth = 4;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--print") == 0) do_print = 1;
        else if (strcmp(argv[i], "--input") == 0) read_input = 1;
        else if (strcmp(argv[i], "--depth") == 0 && i + 1 < argc) { depth = atoi(argv[++i]); }
        else {
            int v = atoi(argv[i]);
            if (v > 0) N = v;
        }
    }

    int* arr = (int*)malloc((size_t)N * sizeof(int));
    if (!arr) {
        fprintf(stderr, "Allocation failed for N=%d\n", N);
        return 1;
    }

    if (read_input) {
        for (int i = 0; i < N; ++i) {
            if (scanf("%d", &arr[i]) != 1) { fprintf(stderr, "Insufficient input for array\n"); free(arr); return 1; }
        }
    } else {
        srand(0);
        for (int i = 0; i < N; i++) {
            arr[i] = rand() % 1000000;
        }
    }

    double start = omp_get_wtime();
    #pragma omp parallel
    {
        #pragma omp single
        parallel_merge_sort(arr, 0, N - 1, depth); // depth controls task recursion
    }
    double end = omp_get_wtime();

    printf("Time: %.6f seconds\n", end - start);

    if (do_print) {
        for (int i = 0; i < N; ++i) {
            printf("%d", arr[i]);
            if (i + 1 < N) putchar(' ');
        }
        putchar('\n');
    }

    free(arr);
    return 0;
}