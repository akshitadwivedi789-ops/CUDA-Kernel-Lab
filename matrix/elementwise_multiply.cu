#include <iostream>
#include <cuda_runtime.h>

#define WIDTH 3
#define SIZE 9

__global__ void elementwise_multiply(int *A, int *B, int *C) {
    int y = threadIdx.y;
    int x = threadIdx.x;
    int Id = y * WIDTH + x;

    if (y < WIDTH && x < WIDTH) {
        C[Id] = A[Id] * B[Id];
    }
}

int main() {
    int *d_A, *d_B, *d_C;

    int h_A[SIZE] = {
        1, 2, 3,
        4, 5, 6,
        7, 8, 9
    };

    int h_B[SIZE] = {
        1, 2, 3,
        4, 5, 6,
        7, 8, 9
    };

    int h_C[SIZE] = {0};

    cudaMalloc(&d_A, sizeof(int) * SIZE);
    cudaMalloc(&d_B, sizeof(int) * SIZE);
    cudaMalloc(&d_C, sizeof(int) * SIZE);

    cudaMemcpy(d_A, h_A, sizeof(int) * SIZE, cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, h_B, sizeof(int) * SIZE, cudaMemcpyHostToDevice);
    cudaMemcpy(d_C, h_C, sizeof(int) * SIZE, cudaMemcpyHostToDevice);

    dim3 threadsPerBlock(3, 3);
    dim3 blocksPerGrid(1, 1);

    elementwise_multiply<<<blocksPerGrid, threadsPerBlock>>>(d_A, d_B, d_C);

    cudaMemcpy(h_C, d_C, sizeof(int) * SIZE, cudaMemcpyDeviceToHost);

    for (int r = 0; r < WIDTH; r++) {
        for (int c = 0; c < WIDTH; c++) {
            std::cout << h_C[r * WIDTH + c] << " ";
        }
        std::cout << "\n";
    }

    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);

    return 0;
}
