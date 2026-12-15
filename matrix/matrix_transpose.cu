#include <iostream>
#include <cuda_runtime.h>

#define WIDTH 3
#define GRID 9

__global__ void Transpose(int *d_input, int *d_output) {
    int Idx = threadIdx.x;
    int Idy = threadIdx.y;

    int inIndex = Idy * WIDTH + Idx;
    int outIndex = Idx * WIDTH + Idy;

    d_output[outIndex] = d_input[inIndex];
}

int main() {
    int *d_input;
    int *d_output;

    int h_output[GRID] = {0};
    int h_input[GRID] = {
        1, 2, 3,
        4, 5, 6,
        7, 8, 9
    };

    cudaMalloc((void**)&d_input, GRID * sizeof(int));
    cudaMalloc((void**)&d_output, GRID * sizeof(int));

    cudaMemcpy(d_input, h_input, GRID * sizeof(int), cudaMemcpyHostToDevice);

    dim3 threadsPerBlock(WIDTH, WIDTH);

    Transpose<<<1, threadsPerBlock>>>(d_input, d_output);

    cudaMemcpy(h_output, d_output, GRID * sizeof(int), cudaMemcpyDeviceToHost);

    std::cout << "Transposed Matrix Result:" << std::endl;

    for (int r = 0; r < WIDTH; r++) {
        for (int c = 0; c < WIDTH; c++) {
            // Map linear output back to a 2D representation.
            std::cout << h_output[r * WIDTH + c] << " ";
        }
        std::cout << std::endl;
    }

    cudaFree(d_input);
    cudaFree(d_output);

    return 0;
}
