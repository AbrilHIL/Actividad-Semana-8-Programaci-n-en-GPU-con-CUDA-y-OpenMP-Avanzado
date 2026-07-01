/*
 * vector_add_cuda.cu
 * -----------------------------------------------------------
 * Actividad Semana 8 - Fase 2: Suma de vectores en GPU con CUDA
 *
 * Suma C[i] = A[i] + B[i] para N = 1,048,576 (1 M) elementos
 * usando un kernel __global__, con 256 hilos por bloque.
 * Mide el tiempo TOTAL (reserva + transferencias H2D/D2H + kernel)
 * usando cudaEvent_t, que es el cronometro estandar y mas preciso
 * para eventos en el stream de la GPU.
 *
 * Compilacion:
 *   nvcc -O2 vector_add_cuda.cu -o vector_add_cuda
 *
 * Ejecucion:
 *   ./vector_add_cuda
 * -----------------------------------------------------------
 */

#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>

#define N (1 << 20)              /* 1,048,576 elementos = 1 M   */
#define HILOS_POR_BLOQUE 256

/* Macro para revisar errores de la API de CUDA en cada llamada */
#define CUDA_CHECK(call)                                                     \
    do {                                                                     \
        cudaError_t err = (call);                                           \
        if (err != cudaSuccess) {                                           \
            fprintf(stderr, "Error CUDA en %s:%d -> %s\n", __FILE__,         \
                    __LINE__, cudaGetErrorString(err));                      \
            exit(EXIT_FAILURE);                                             \
        }                                                                    \
    } while (0)

/* Kernel: cada hilo calcula un unico elemento del vector resultado */
__global__ void add_vectors(const float *A, const float *B, float *C, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        C[i] = A[i] + B[i];
    }
}

void inicializar(float *A, float *B, int n) {
    for (int i = 0; i < n; i++) {
        A[i] = (float) i * 0.5f;
        B[i] = (float) (n - i) * 0.25f;
    }
}

int verificar(const float *A, const float *B, const float *C, int n) {
    for (int i = 0; i < n; i++) {
        float esperado = A[i] + B[i];
        if (esperado != C[i]) {
            printf("Error de verificacion en i=%d: esperado=%f obtenido=%f\n",
                   i, esperado, C[i]);
            return 0;
        }
    }
    return 1;
}

int main(void) {
    size_t bytes = N * sizeof(float);

    /* --- Memoria en host (CPU) --- */
    float *h_A = (float *) malloc(bytes);
    float *h_B = (float *) malloc(bytes);
    float *h_C = (float *) malloc(bytes);
    if (!h_A || !h_B || !h_C) {
        fprintf(stderr, "Error: no se pudo reservar memoria en host.\n");
        return EXIT_FAILURE;
    }
    inicializar(h_A, h_B, N);

    /* --- Eventos para medir tiempo total en GPU --- */
    cudaEvent_t inicio, fin;
    CUDA_CHECK(cudaEventCreate(&inicio));
    CUDA_CHECK(cudaEventCreate(&fin));

    printf("=== Suma de vectores en GPU (CUDA) ===\n");
    printf("Tamano del vector N = %d elementos\n", N);
    printf("Configuracion: %d hilos por bloque, %d bloques\n",
           HILOS_POR_BLOQUE, (N + HILOS_POR_BLOQUE - 1) / HILOS_POR_BLOQUE);

    CUDA_CHECK(cudaEventRecord(inicio));

    /* --- 1. Reserva de memoria en el dispositivo (GPU) --- */
    float *d_A, *d_B, *d_C;
    CUDA_CHECK(cudaMalloc((void **) &d_A, bytes));
    CUDA_CHECK(cudaMalloc((void **) &d_B, bytes));
    CUDA_CHECK(cudaMalloc((void **) &d_C, bytes));

    /* --- 2. Transferencia Host -> Device --- */
    CUDA_CHECK(cudaMemcpy(d_A, h_A, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B, bytes, cudaMemcpyHostToDevice));

    /* --- 3. Configuracion y lanzamiento del kernel --- */
    int bloques = (N + HILOS_POR_BLOQUE - 1) / HILOS_POR_BLOQUE;
    add_vectors<<<bloques, HILOS_POR_BLOQUE>>>(d_A, d_B, d_C, N);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    /* --- 4. Transferencia Device -> Host --- */
    CUDA_CHECK(cudaMemcpy(h_C, d_C, bytes, cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaEventRecord(fin));
    CUDA_CHECK(cudaEventSynchronize(fin));

    float tiempo_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&tiempo_ms, inicio, fin));
    double tiempo_cuda = tiempo_ms / 1000.0; /* segundos */

    int ok = verificar(h_A, h_B, h_C, N);
    printf("Verificacion de resultados: %s\n", ok ? "CORRECTA" : "FALLIDA");
    printf("Tiempo total GPU (malloc+transferencias+kernel): %f segundos\n",
           tiempo_cuda);

    /* Se guarda el tiempo para el calculo posterior del speedup */
    FILE *f = fopen("tiempo_cuda.txt", "w");
    if (f) {
        fprintf(f, "%f\n", tiempo_cuda);
        fclose(f);
    }

    /* --- Liberacion de memoria --- */
    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_C));
    CUDA_CHECK(cudaEventDestroy(inicio));
    CUDA_CHECK(cudaEventDestroy(fin));
    free(h_A);
    free(h_B);
    free(h_C);

    return EXIT_SUCCESS;
}
