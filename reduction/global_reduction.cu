#include <iostream>
#include <cuda_runtime.h>

#define SIZE 8

__global__ void reduction(int *d_input) {
    int Id = threadIdx.x;
    int smth = 1;

    for (smth = 1; smth < blockDim.x; smth *= 2) {
        if (Id % (2 * smth) == 0) {
            d_input[Id] += d_input[Id + smth];
        }

        __syncthreads();
    }
}

int main() {
    int *d_input;

    int h_input[SIZE] = {1, 2, 3, 4, 5, 6, 7, 8};
    int h_output[SIZE] = {0};

    cudaMalloc(&d_input, sizeof(int) * SIZE);

    cudaMemcpy(d_input, h_input, SIZE * sizeof(int), cudaMemcpyHostToDevice);

    reduction<<<1, 8>>>(d_input);

    cudaDeviceSynchronize();

    cudaMemcpy(h_output, d_input, SIZE * sizeof(int), cudaMemcpyDeviceToHost);

    std::cout << h_output[0];

    cudaFree(d_input);

    return 0;
}
