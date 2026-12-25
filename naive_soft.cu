#include <stdio.h>
#include <cuda_runtime.h>

__global__ void softmax(float *input,float *output, int M, int N){

    int row = blockDim.x * blockIdx.x + threadIdx.x;
    if (row >= M) return;

    float x_max =-INFINITY;
    float norm =0.0f;
    for (int col =0;col <N;col++){


        int i = row *N +col;
        if (input[i] > x_max){
            x_max=input[i];
        }
    }

    for ( int col =0;col < N;col ++){


        int i =row * N +col;

        norm += expf(input[i] - x_max);
    }
    for (int col =0;col <N;col ++){
        int i =row * N + col;

        output[i] =expf(input[i] -x_max)/norm;
    }

}