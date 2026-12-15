#include <iostream>
#include <cuda_runtime.h>

#define SIZE 8

__global__ void reduction(int *d_input, int *d_output) {
    int Id = threadIdx.x;
    int smth = 1;

    __shared__ int data[SIZE];

    data[Id] = d_input[Id];

    __syncthreads();

    for (smth = 1; smth < blockDim.x; smth *= 2) {
        if (Id % (2 * smth) == 0) {
            data[Id] += data[Id + smth];
        }

        __syncthreads();
    }

    if (Id == 0) {
        d_output[0] = data[0];
    }
}

int main() {
    int *d_input;
    int *d_output;

    int h_input[SIZE] = {1, 2, 3, 4, 5, 6, 7, 8};
    int h_output[SIZE] = {0};

    cudaMalloc(&d_input, sizeof(int) * SIZE);
    cudaMalloc(&d_output, sizeof(int) * SIZE);

    cudaMemcpy(d_input, h_input, SIZE * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_output, h_output, SIZE * sizeof(int), cudaMemcpyHostToDevice);

    reduction<<<1, 8>>>(d_input, d_output);

    cudaDeviceSynchronize();

    cudaMemcpy(h_output, d_output, SIZE * sizeof(int), cudaMemcpyDeviceToHost);

    std::cout << h_output[0];

    cudaFree(d_input);
    cudaFree(d_output);

    return 0;
}
