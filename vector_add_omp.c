/*
 * vector_add_omp.c
 * -----------------------------------------------------------
 * Actividad Semana 8 - Fase 1: Suma de vectores en CPU con OpenMP
 *
 * Suma C[i] = A[i] + B[i] para N = 1,048,576 (1 M) elementos,
 * paralelizando el bucle con #pragma omp parallel for y midiendo
 * el tiempo de ejecución con omp_get_wtime().
 *
 * Compilación:
 *   gcc -O2 -fopenmp vector_add_omp.c -o vector_add_omp
 *
 * Ejecución (opcional variar hilos):
 *   OMP_NUM_THREADS=4 ./vector_add_omp
 * -----------------------------------------------------------
 */

#include <stdio.h>
#include <stdlib.h>
#include <omp.h>

#define N (1 << 20)   /* 1,048,576 elementos = 1 M */

/* Inicializa los vectores de entrada con valores deterministas */
void inicializar(float *A, float *B, int n) {
    for (int i = 0; i < n; i++) {
        A[i] = (float) i * 0.5f;
        B[i] = (float) (n - i) * 0.25f;
    }
}

/* Verifica que C[i] == A[i] + B[i] para todo i */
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
    float *A = (float *) malloc(N * sizeof(float));
    float *B = (float *) malloc(N * sizeof(float));
    float *C = (float *) malloc(N * sizeof(float));

    if (!A || !B || !C) {
        fprintf(stderr, "Error: no se pudo reservar memoria.\n");
        return EXIT_FAILURE;
    }

    inicializar(A, B, N);

    int num_hilos = omp_get_max_threads();
    printf("=== Suma de vectores en CPU (OpenMP) ===\n");
    printf("Tamano del vector N = %d elementos\n", N);
    printf("Hilos disponibles (omp_get_max_threads) = %d\n", num_hilos);

    double t_inicio = omp_get_wtime();

    #pragma omp parallel for schedule(static)
    for (int i = 0; i < N; i++) {
        C[i] = A[i] + B[i];
    }

    double t_fin = omp_get_wtime();
    double tiempo_omp = t_fin - t_inicio;

    int ok = verificar(A, B, C, N);

    printf("Verificacion de resultados: %s\n", ok ? "CORRECTA" : "FALLIDA");
    printf("Tiempo de ejecucion OpenMP: %f segundos\n", tiempo_omp);

    /* Se guarda el tiempo en un archivo para usarlo luego en el calculo de speedup */
    FILE *f = fopen("tiempo_omp.txt", "w");
    if (f) {
        fprintf(f, "%d\n%f\n", num_hilos, tiempo_omp);
        fclose(f);
    }

    free(A);
    free(B);
    free(C);
    return EXIT_SUCCESS;
}
