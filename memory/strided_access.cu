#include <iostream>
#include <cuda_runtime.h>

#define N (1 << 20)
#define threads 256
#define STRIDE 32

__global__ void memCoal(const int *input, int *output, int n) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;

    if (x < n) {
        output[x] = input[x * STRIDE];
    }
}

int main() {
    int *d_input, *d_output;
    int *h_input = new int[N * STRIDE];
    int *h_output = new int[N];

    cudaMalloc((void**)&d_input, N * STRIDE * sizeof(int));
    cudaMalloc((void**)&d_output, N * sizeof(int));

    for (int i = 0; i < N * STRIDE; i++) {
        h_input[i] = i;
    }

    cudaMemcpy(d_input, h_input, N * STRIDE * sizeof(int),
               cudaMemcpyHostToDevice);

    int blocks = (N + threads - 1) / threads;

    memCoal<<<blocks, threads>>>(d_input, d_output, N);

    cudaMemcpy(h_output, d_output, N * sizeof(int),
               cudaMemcpyDeviceToHost);

    bool correct = true;

    for (int i = 0; i < N; i++) {
        if (h_output[i] != h_input[i * STRIDE]) {
            correct = false;
            std::cout << "Error detected\n";
            break;
        }
    }

    if (correct) {
        std::cout << "All values match.\n";

        for (int i = 0; i < 20; i++) {
            std::cout << h_output[i] << " ";
        }

        std::cout << "\n";
    }

    cudaFree(d_input);
    cudaFree(d_output);

    delete[] h_input;
    delete[] h_output;

    return 0;
}
