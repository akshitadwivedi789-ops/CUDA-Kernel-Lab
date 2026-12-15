#include <iostream>
#include <cuda_runtime.h>

#define WIDTH 7
#define SIZE 49

__global__ void transpose(int *d_input, int *d_output, int width) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < width) {
        int inIndex = y * width + x;
        int outIndex = x * width + y;

        d_output[outIndex] = d_input[inIndex];
    }
}

int main() {
    int *d_input, *d_output;

    int h_input[SIZE] = {
         1,  2,  3,  4,  5,  6,  7,
         8,  9, 10, 11, 12, 13, 14,
        15, 16, 17, 18, 19, 20, 21,
        22, 23, 24, 25, 26, 27, 28,
        29, 30, 31, 32, 33, 34, 35,
        36, 37, 38, 39, 40, 41, 42,
        43, 44, 45, 46, 47, 48, 49
    };

    int h_output[SIZE] = {0};

    dim3 threadsPerBlock(4, 4);
    dim3 blocksPerGrid(2, 2);

    cudaMalloc(&d_input, SIZE * sizeof(int));
    cudaMalloc(&d_output, SIZE * sizeof(int));

    cudaMemcpy(d_input, h_input, SIZE * sizeof(int), cudaMemcpyHostToDevice);

    transpose<<<blocksPerGrid, threadsPerBlock>>>(d_input, d_output, WIDTH);

    cudaMemcpy(h_output, d_output, SIZE * sizeof(int), cudaMemcpyDeviceToHost);

    for (int r = 0; r < WIDTH; r++) {
        for (int c = 0; c < WIDTH; c++) {
            std::cout << h_output[r * WIDTH + c] << " ";
        }
        std::cout << "\n";
    }

    cudaFree(d_input);
    cudaFree(d_output);

    return 0;
}
