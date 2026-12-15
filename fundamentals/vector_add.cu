#include <iostream>
#include <cuda_runtime.h>

#define C 9

__global__ void add(int *a, int *b, int *c) {
    int coreId = threadIdx.x;

    if (coreId < C) {
        c[coreId] = a[coreId] + b[coreId];
    }
}

int main() {
    int h_a[C] = {1, 2, 3, 4, 5, 6, 7, 8, 9};
    int h_b[C] = {10, 20, 30, 40, 50, 60, 70, 80, 90};
    int h_c[C] = {0};

    int *d_a, *d_b, *d_c;

    cudaMalloc((void**)&d_a, C * sizeof(int));
    cudaMalloc((void**)&d_b, C * sizeof(int));
    cudaMalloc((void**)&d_c, C * sizeof(int));

    cudaMemcpy(d_a, h_a, C * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, h_b, C * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_c, h_c, C * sizeof(int), cudaMemcpyHostToDevice);

    add<<<1, C>>>(d_a, d_b, d_c);
    cudaDeviceSynchronize();

    cudaMemcpy(h_c, d_c, C * sizeof(int), cudaMemcpyDeviceToHost);

    for (int i = 0; i < C; i++) {
        std::cout << h_a[i] << " + " << h_b[i]
                  << " = " << h_c[i] << std::endl;
    }

    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_c);

    return 0;
}
