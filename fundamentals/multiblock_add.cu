#include <iostream>
#include <cuda_runtime.h>

#define SIZE 1000

__global__ void stuff(int *a, int *b, int *c) {
    int id = blockIdx.x * blockDim.x + threadIdx.x;

    if (id < SIZE) {
        c[id] = a[id] + b[id];
    }
}

int main() {
    int *d_a;
    int *d_b;
    int *d_c;

    int h_a[SIZE];
    int h_b[SIZE];
    int h_c[SIZE] = {0};

    for (int i = 0; i < SIZE; i++) {
        h_a[i] = i;
        h_b[i] = i * 10;
    }

    cudaMalloc(&d_a, sizeof(int) * SIZE);
    cudaMalloc(&d_b, sizeof(int) * SIZE);
    cudaMalloc(&d_c, sizeof(int) * SIZE);

    cudaMemcpy(d_a, h_a, sizeof(int) * SIZE, cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, h_b, sizeof(int) * SIZE, cudaMemcpyHostToDevice);

    dim3 threadsPerBlock(256);
    dim3 blocksPerGrid(4);

    stuff<<<blocksPerGrid, threadsPerBlock>>>(d_a, d_b, d_c);

    cudaDeviceSynchronize();

    cudaMemcpy(h_c, d_c, sizeof(int) * SIZE, cudaMemcpyDeviceToHost);

    for (int i = 0; i < 50; i++) { // Display the first 50 results for readability.
        std::cout
            << h_a[i]
            << " + "
            << h_b[i]
            << " = "
            << h_c[i]
            << "\n";
    }

    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_c);

    return 0;
}
