#include <iostream>
#include <cuda_runtime.h>

#define KERNEL_SIZE 9
#define KERNEL_WIDTH 3
#define SIZE 25
#define WIDTH 5

__global__ void con(int *A, int *B, int *C) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    for (int a = 0; a < 3; a++) {
        for (int k = 0; k < 3; k++) {
            for (int i = 0; i < KERNEL_WIDTH; i++) {
                for (int j = 0; j < KERNEL_WIDTH; j++) {
                    C[y * 3 + x] +=
                        A[(y + i) * WIDTH + (x + j)] *
                        B[i * KERNEL_WIDTH + j];
                }
            }

            x++;
        }

        x = 0;
        y++;
    }
}

int main() {
    int *d_A, *d_B, *d_C;

    int h_A[WIDTH * WIDTH] = {
         1,  2,  3,  4,  5,
         6,  7,  8,  9, 10,
        11, 12, 13, 14, 15,
        16, 17, 18, 19, 20,
        21, 22, 23, 24, 25
    };

    int h_B[KERNEL_WIDTH * KERNEL_WIDTH] = {
        1, 0, 1,
        0, 1, 0,
        1, 0, 1
    };

    int h_C[9] = {0};

    cudaMalloc(&d_A, sizeof(int) * SIZE);
    cudaMalloc(&d_B, sizeof(int) * KERNEL_SIZE);
    cudaMalloc(&d_C, sizeof(int) * 9);

    cudaMemcpy(d_A, h_A, sizeof(int) * SIZE, cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, h_B, sizeof(int) * KERNEL_SIZE, cudaMemcpyHostToDevice);
    cudaMemcpy(d_C, h_C, sizeof(int) * 9, cudaMemcpyHostToDevice);

    dim3 blocksPerGrid(1, 1);
    dim3 threadsPerBlock(1, 1);

    con<<<blocksPerGrid, threadsPerBlock>>>(d_A, d_B, d_C);

    cudaMemcpy(h_C, d_C, sizeof(int) * 9, cudaMemcpyDeviceToHost);

    for (int x = 0; x < 9; x++) {
        std::cout << h_C[x] << " ";
    }

    std::cout << "\n";

    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);

    return 0;
}
