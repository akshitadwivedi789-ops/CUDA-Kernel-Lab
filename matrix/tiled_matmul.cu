#include <iostream>
#include <cuda_runtime.h>

#define N 4
#define TILE 2

__global__ void matmul_tiled(int *A, int *B, int *C) {
    __shared__ int tileA[TILE][TILE];
    __shared__ int tileB[TILE][TILE];

    int y = blockIdx.y * TILE + threadIdx.y;
    int x = blockIdx.x * TILE + threadIdx.x;

    int sum = 0;

    for (int i = 0; i < N / TILE; i++) {
        tileA[threadIdx.y][threadIdx.x] =
            A[y * N + (i * TILE + threadIdx.x)];

        tileB[threadIdx.y][threadIdx.x] =
            B[(i * TILE + threadIdx.y) * N + x];

        __syncthreads();

        for (int k = 0; k < TILE; k++) {
            sum += tileA[threadIdx.y][k] * tileB[k][threadIdx.x];
        }

        __syncthreads();
    }

    C[y * N + x] = sum;
}

int main() {
    int *d_A, *d_B, *d_C;

    int h_A[N * N] = {
         1,  2,  3,  4,
         5,  6,  7,  8,
         9, 10, 11, 12,
        13, 14, 15, 16
    };

    int h_B[N * N] = {
        16, 15, 14, 13,
        12, 11, 10,  9,
         8,  7,  6,  5,
         4,  3,  2,  1
    };

    int h_C[N * N] = {0};

    cudaMalloc(&d_A, sizeof(int) * N * N);
    cudaMalloc(&d_B, sizeof(int) * N * N);
    cudaMalloc(&d_C, sizeof(int) * N * N);

    cudaMemcpy(d_A, h_A, sizeof(int) * N * N, cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, h_B, sizeof(int) * N * N, cudaMemcpyHostToDevice);

    dim3 threadsPerBlock(2, 2);
    dim3 blocksPerGrid(2, 2);

    matmul_tiled<<<blocksPerGrid, threadsPerBlock>>>(d_A, d_B, d_C);

    cudaDeviceSynchronize();

    cudaMemcpy(h_C, d_C, sizeof(int) * N * N, cudaMemcpyDeviceToHost);

    for (int r = 0; r < N; r++) {
        for (int c = 0; c < N; c++) {
            std::cout << h_C[r * N + c] << " ";
        }
        std::cout << "\n";
    }

    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);

    return 0;
}
