#include <iostream>
#include <cuda_runtime.h>

#define SIZE 32
#define ITERATIONS 5
#define CHANGE 2

__global__ void warp_red(int *input, int *output) {
    int tid = threadIdx.x;
    int OFFSET = 16;

    for (int k = 0; k < ITERATIONS; k++) {
        if (tid < OFFSET) {
            input[tid] += input[tid + OFFSET];
        }

        __syncthreads();

        OFFSET = OFFSET / CHANGE;
    }

    if (tid == 0) {
        output[0] = input[0];
    }
}

int main() {
    int *d_input, *d_output;
    int *h_input = new int[SIZE];
    int *h_output = new int[1];

    cudaMalloc((void**)&d_input, SIZE * sizeof(int));
    cudaMalloc((void**)&d_output, sizeof(int));

    for (int i = 0; i < SIZE; i++) {
        h_input[i] = i + 1;
    }

    cudaMemcpy(d_input, h_input, SIZE * sizeof(int), cudaMemcpyHostToDevice);

    warp_red<<<1, 32>>>(d_input, d_output);

    cudaMemcpy(h_output, d_output, sizeof(int), cudaMemcpyDeviceToHost);

    std::cout << h_output[0];

    cudaFree(d_input);
    cudaFree(d_output);

    delete[] h_input;
    delete[] h_output;

    return 0;
}
