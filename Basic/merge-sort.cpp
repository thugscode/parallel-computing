#include <stdlib.h>
#include <stdio.h>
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

int main() {
    const int N = 1000000; // Size of the array
    int* arr = (int*)malloc(N * sizeof(int));

    // Initialize the array with random values
    for (int i = 0; i < N; i++) {
        arr[i] = rand() % 1000000;
    }

    double start = omp_get_wtime();
    #pragma omp parallel
    {
        #pragma omp single
        parallel_merge_sort(arr, 0, N - 1, 4); // Adjust depth as needed
    }
    double end = omp_get_wtime();

    printf("Time: %.3f seconds\n", end - start);

    free(arr);
    return 0;
}