#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cudnn.h>
#include <iomanip>
#include <iostream>
#include <omp.h>
#include <random>
#include <vector>

#define CUDA_CHECK(call)                                                       \
  do {                                                                         \
    cudaError_t e = (call);                                                    \
    if (e != cudaSuccess) {                                                    \
      std::cerr << "CUDA: " << cudaGetErrorString(e) << '\n';                  \
      return 1;                                                                \
    }                                                                          \
  } while (0)

#define CUDNN_CHECK(call)                                                      \
  do {                                                                         \
    cudnnStatus_t e = (call);                                                  \
    if (e != CUDNN_STATUS_SUCCESS) {                                           \
      std::cerr << "cuDNN: " << cudnnGetErrorString(e) << '\n';                \
      return 1;                                                                \
    }                                                                          \
  } while (0)

#define CUBLAS_CHECK(call)                                                     \
  do {                                                                         \
    cublasStatus_t e = (call);                                                 \
    if (e != CUBLAS_STATUS_SUCCESS) {                                          \
      std::cerr << "cuBLAS error: " << e << '\n';                              \
      return 1;                                                                \
    }                                                                          \
  } while (0)

// Genera un vector de n pesos aleatorios con dist en [-0.1, 0.1]
std::vector<float> random_weights(size_t n, unsigned seed) {
  std::mt19937 gen(seed);
  std::uniform_real_distribution<float> dist(-0.1f, 0.1f);

  std::vector<float> v(n);
  for (float &x : v)
    x = dist(gen);
  return v;
}

int main() {
  // ================================================
  // 1. HIPERPARAMETROS Y ARQUITECTURA DE LA RED
  // ================================================
  
  const int n_examples = 1048576; // 2^20 ejemplos totales
  const int B = 256;              // Batch size
  const int epochs = 16;          // Epocas de entrenamiento
  const int n_threads = 16;       // Hilos de CPU para OpenMP
  const float learning_rate = 0.01f;

  const int num_batches = n_examples / B; // 4096 batches por epoca

  // Arquitectura segun tabla:
  // Capa 0: 1 -> 64 | Capa 1: 64 -> 64 | Capa 2: 64 -> 64 | Capa 3: 64 -> 64 | Capa 4: 64 -> 1
  const int NUM_LAYERS = 5;
  const int in_dims[NUM_LAYERS]  = {1, 64, 64, 64, 64};
  const int out_dims[NUM_LAYERS] = {64, 64, 64, 64, 1};

  // ================================================
  // 2. GENERACION DE DATOS EN CPU (Y = 2*X^2 + 1)
  // ================================================
  double t_cpu_start = omp_get_wtime();

  srand48(42);
  float *X = (float *)malloc((size_t)in_dims[0] * n_examples * sizeof(float));
  float *Y = (float *)malloc((size_t)out_dims[NUM_LAYERS - 1] * n_examples * sizeof(float));

  // Generacion secuencial de X en [0, 1) (drand48 no es thread-safe)
  for (int i = 0; i < n_examples; i++) {
    X[i] = (float)drand48();
  }

  // Evaluacion paralela de Y = 2*X^2 + 1 usando OpenMP con 16 hilos
  #pragma omp parallel for num_threads(n_threads)
  for (int i = 0; i < n_examples; i++) {
    Y[i] = 2.0f * X[i] * X[i] + 1.0f;
  }

  double t_cpu_data = (omp_get_wtime() - t_cpu_start) * 1000.0; // ms

  std::vector<float> h_Y_pred((size_t)B * out_dims[NUM_LAYERS - 1], 0.0f);
  std::vector<float> h_ones(B, 1.0f); // Vector de unos [B x 1] para sumar gradientes de sesgos

  // ================================================
  // 3. RESERVA Y COPIA DE MEMORIA EN GPU (DEVICE)
  // ================================================
  float *d_X, *d_Y_target, *d_ones;
  CUDA_CHECK(cudaMalloc(&d_X, (size_t)B * in_dims[0] * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_Y_target, (size_t)B * out_dims[NUM_LAYERS - 1] * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_ones, (size_t)B * sizeof(float)));
  CUDA_CHECK(cudaMemcpy(d_ones, h_ones.data(), h_ones.size() * sizeof(float), cudaMemcpyHostToDevice));

  // Arreglos de punteros en GPU para las 5 capas (formato Column-Major para cuBLAS)
  float *d_W[NUM_LAYERS], *d_b[NUM_LAYERS];     // Parametros: W [out x in], b [out x 1]
  float *d_Z[NUM_LAYERS], *d_A[NUM_LAYERS];     // Pre-activacion Z [out x B] y Post-activacion A [out x B]
  float *d_dW[NUM_LAYERS], *d_db[NUM_LAYERS];   // Gradientes de parametros
  float *d_dZ[NUM_LAYERS], *d_dA[NUM_LAYERS];   // Gradientes de activaciones

  for (int l = 0; l < NUM_LAYERS; ++l) {
    size_t w_size = (size_t)out_dims[l] * in_dims[l];
    size_t b_size = (size_t)out_dims[l];
    size_t act_size = (size_t)out_dims[l] * B;

    // Inicializar pesos y sesgos en Host con semillas distintas por capa
    std::vector<float> h_W = random_weights(w_size, 2 + l * 2);
    std::vector<float> h_b = random_weights(b_size, 3 + l * 2);

    CUDA_CHECK(cudaMalloc(&d_W[l], w_size * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_b[l], b_size * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_Z[l], act_size * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_A[l], act_size * sizeof(float)));

    CUDA_CHECK(cudaMalloc(&d_dW[l], w_size * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_db[l], b_size * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_dZ[l], act_size * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_dA[l], act_size * sizeof(float)));

    CUDA_CHECK(cudaMemcpy(d_W[l], h_W.data(), w_size * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b[l], h_b.data(), b_size * sizeof(float), cudaMemcpyHostToDevice));
  }

  // ================================================
  // 4. INICIALIZAR cuBLAS, cuDNN Y DESCRIPTORES
  // ================================================
  cublasHandle_t blas;
  cudnnHandle_t cudnn;
  CUDNN_CHECK(cudnnCreate(&cudnn));
  CUBLAS_CHECK(cublasCreate(&blas));

  // Descriptores 4D (NCHW) por capa para sumar sesgos (broadcasting) y aplicar ReLU en cuDNN
  cudnnTensorDescriptor_t zDesc[NUM_LAYERS], biasDesc[NUM_LAYERS];
  for (int l = 0; l < NUM_LAYERS; ++l) {
    CUDNN_CHECK(cudnnCreateTensorDescriptor(&zDesc[l]));
    CUDNN_CHECK(cudnnCreateTensorDescriptor(&biasDesc[l]));

    CUDNN_CHECK(cudnnSetTensor4dDescriptor(zDesc[l], CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT, B, out_dims[l], 1, 1));
    CUDNN_CHECK(cudnnSetTensor4dDescriptor(biasDesc[l], CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT, 1, out_dims[l], 1, 1));
  }

  // Descriptor de activacion ReLU: f(x) = max(0, x)
  cudnnActivationDescriptor_t relu;
  CUDNN_CHECK(cudnnCreateActivationDescriptor(&relu));
  CUDNN_CHECK(cudnnSetActivationDescriptor(relu, CUDNN_ACTIVATION_RELU, CUDNN_PROPAGATE_NAN, 0.0));

  const float alpha = 1.0f;
  const float beta = 0.0f;
  const float neg_lr = -learning_rate;
  const float scale_grad = 2.0f / static_cast<float>(B); // Derivada de MSE: 2*(y_pred - y_true)/B
  const float neg_one = -1.0f;

  // ================================================
  // 4.5 EVENTOS CUDA PARA MEDICION DE TIEMPOS
  // ================================================
  cudaEvent_t start_total, stop_total;
  cudaEvent_t ev_start, ev_h2d, ev_fwd, ev_bwd, ev_upd;
  CUDA_CHECK(cudaEventCreate(&start_total));
  CUDA_CHECK(cudaEventCreate(&stop_total));
  CUDA_CHECK(cudaEventCreate(&ev_start));
  CUDA_CHECK(cudaEventCreate(&ev_h2d));
  CUDA_CHECK(cudaEventCreate(&ev_fwd));
  CUDA_CHECK(cudaEventCreate(&ev_bwd));
  CUDA_CHECK(cudaEventCreate(&ev_upd));

  float total_h2d_ms = 0.0f;
  float total_fwd_ms = 0.0f;
  float total_bwd_ms = 0.0f;
  float total_upd_ms = 0.0f;

  // ================================================
  // 5. BUCLE DE ENTRENAMIENTO (EPOCHS Y BATCHES)
  // ================================================
  CUDA_CHECK(cudaEventRecord(start_total));

  for (int epoch = 0; epoch < epochs; ++epoch) {
    for (int batch = 0; batch < num_batches; ++batch) {
      size_t offset_x = (size_t)batch * B * in_dims[0];
      size_t offset_y = (size_t)batch * B * out_dims[NUM_LAYERS - 1];

      CUDA_CHECK(cudaEventRecord(ev_start));

      // --- 5.1 TRANSFERENCIA HOST -> DEVICE (H2D) ---
      // Copia el mini-batch de entrada X [1 x 256] y el target Y [1 x 256] a la VRAM
      CUDA_CHECK(cudaMemcpy(d_X, X + offset_x, B * in_dims[0] * sizeof(float), cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(d_Y_target, Y + offset_y, B * out_dims[NUM_LAYERS - 1] * sizeof(float), cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaEventRecord(ev_h2d));

      // --- 5.2 FORWARD PASS (CAPAS 0 A 4) ---
      for (int l = 0; l < NUM_LAYERS; ++l) {
        // La entrada de la capa 0 es d_X; para las demas capas es la activacion d_A[l-1]
        const float *d_input = (l == 0) ? d_X : d_A[l - 1];

        // 1. Multiplicacion matricial SGEMM: Z[l] = W[l] * input  -->  [out x in] * [in x B] = [out x B]
        CUBLAS_CHECK(cublasSgemm(blas, CUBLAS_OP_N, CUBLAS_OP_N,
                                 out_dims[l], B, in_dims[l],
                                 &alpha, d_W[l], out_dims[l],
                                 d_input, in_dims[l],
                                 &beta, d_Z[l], out_dims[l]));

        // 2. Suma con broadcasting del sesgo b[l] [1 x out] a cada columna de Z[l] [B x out]
        CUDNN_CHECK(cudnnAddTensor(cudnn, &alpha, biasDesc[l], d_b[l], &alpha, zDesc[l], d_Z[l]));

        // 3. Activacion no lineal: ReLU en capas ocultas (0..3), lineal en capa de salida (4)
        if (l < NUM_LAYERS - 1) {
          CUDNN_CHECK(cudnnActivationForward(cudnn, relu, &alpha, zDesc[l], d_Z[l], &beta, zDesc[l], d_A[l]));
        } else {
          CUDA_CHECK(cudaMemcpy(d_A[l], d_Z[l], B * out_dims[l] * sizeof(float), cudaMemcpyDeviceToDevice));
        }
      }
      CUDA_CHECK(cudaEventRecord(ev_fwd));

      // --- 5.3 BACKWARD PASS (CAPAS 4 A 0) ---
      // 1. Derivada de la funcion de perdida MSE en la ultima capa (l = 4):
      //    dZ[4] = dA[4] = (2 / B) * (Y_pred - Y_target)
      int last = NUM_LAYERS - 1;
      CUDA_CHECK(cudaMemcpy(d_dZ[last], d_A[last], B * out_dims[last] * sizeof(float), cudaMemcpyDeviceToDevice));
      CUBLAS_CHECK(cublasSaxpy(blas, B * out_dims[last], &neg_one, d_Y_target, 1, d_dZ[last], 1));
      CUBLAS_CHECK(cublasSscal(blas, B * out_dims[last], &scale_grad, d_dZ[last], 1));

      // 2. Retropropagacion capa por capa desde la salida hasta la entrada
      for (int l = NUM_LAYERS - 1; l >= 0; --l) {
        const float *d_prev_act = (l == 0) ? d_X : d_A[l - 1];

        // Para capas ocultas (l < 4), aplicar derivada de ReLU: dZ[l] = dA[l] * ReLU'(Z[l])
        if (l < NUM_LAYERS - 1) {
          CUDNN_CHECK(cudnnActivationBackward(cudnn, relu,
                                              &alpha, zDesc[l], d_A[l],
                                              zDesc[l], d_dA[l],
                                              zDesc[l], d_Z[l],
                                              &beta, zDesc[l], d_dZ[l]));
        }

        // Gradiente respecto a los pesos: dW[l] = dZ[l] * prev_act^T  -->  [out x B] * [B x in] = [out x in]
        CUBLAS_CHECK(cublasSgemm(blas, CUBLAS_OP_N, CUBLAS_OP_T,
                                 out_dims[l], in_dims[l], B,
                                 &alpha, d_dZ[l], out_dims[l],
                                 d_prev_act, in_dims[l],
                                 &beta, d_dW[l], out_dims[l]));

        // Gradiente respecto al sesgo: db[l] = suma por filas de dZ[l]  -->  [out x B] * [B x 1] = [out x 1]
        CUBLAS_CHECK(cublasSgemv(blas, CUBLAS_OP_N,
                                 out_dims[l], B,
                                 &alpha, d_dZ[l], out_dims[l],
                                 d_ones, 1,
                                 &beta, d_db[l], 1));

        // Propagar el gradiente hacia la activacion de la capa anterior (si l > 0):
        // dA[l-1] = W[l]^T * dZ[l]  -->  [in x out] * [out x B] = [in x B]
        if (l > 0) {
          CUBLAS_CHECK(cublasSgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N,
                                   in_dims[l], B, out_dims[l],
                                   &alpha, d_W[l], out_dims[l],
                                   d_dZ[l], out_dims[l],
                                   &beta, d_dA[l - 1], in_dims[l]));
        }
      }
      CUDA_CHECK(cudaEventRecord(ev_bwd));

      // --- 5.4 ACTUALIZACION DE PARAMETROS (SGD) ---
      // Aplica W[l] = W[l] - lr * dW[l]  y  b[l] = b[l] - lr * db[l] en las 5 capas
      for (int l = 0; l < NUM_LAYERS; ++l) {
        CUBLAS_CHECK(cublasSaxpy(blas, out_dims[l] * in_dims[l], &neg_lr, d_dW[l], 1, d_W[l], 1));
        CUBLAS_CHECK(cublasSaxpy(blas, out_dims[l], &neg_lr, d_db[l], 1, d_b[l], 1));
      }
      CUDA_CHECK(cudaEventRecord(ev_upd));

      // Sincronizar batch y acumular tiempos parciales
      CUDA_CHECK(cudaEventSynchronize(ev_upd));
      float ms_h2d = 0, ms_fwd = 0, ms_bwd = 0, ms_upd = 0;
      CUDA_CHECK(cudaEventElapsedTime(&ms_h2d, ev_start, ev_h2d));
      CUDA_CHECK(cudaEventElapsedTime(&ms_fwd, ev_h2d, ev_fwd));
      CUDA_CHECK(cudaEventElapsedTime(&ms_bwd, ev_fwd, ev_bwd));
      CUDA_CHECK(cudaEventElapsedTime(&ms_upd, ev_bwd, ev_upd));

      total_h2d_ms += ms_h2d;
      total_fwd_ms += ms_fwd;
      total_bwd_ms += ms_bwd;
      total_upd_ms += ms_upd;
    }

    // Evaluar MSE en el ultimo batch de la epoca
    CUDA_CHECK(cudaMemcpy(h_Y_pred.data(), d_A[NUM_LAYERS - 1], h_Y_pred.size() * sizeof(float),
                          cudaMemcpyDeviceToHost));
    float mse = 0.0f;
    size_t last_offset = (size_t)(num_batches - 1) * B * out_dims[NUM_LAYERS - 1];
    for (int i = 0; i < B; ++i) {
      float diff = h_Y_pred[i] - Y[last_offset + i];
      mse += diff * diff;
    }
    mse /= B;

    std::cout << "Epoch " << std::setw(2) << (epoch + 1) << "/" << epochs
              << " - Loss (MSE): " << std::fixed << std::setprecision(6) << mse << '\n';
  }

  CUDA_CHECK(cudaEventRecord(stop_total));
  CUDA_CHECK(cudaEventSynchronize(stop_total));
  float total_train_ms = 0.0f;
  CUDA_CHECK(cudaEventElapsedTime(&total_train_ms, start_total, stop_total));

  // ================================================
  // 6. RESUMEN DE TIEMPOS DE EJECUCION
  // ================================================
  int total_steps = epochs * num_batches;
  std::cout << "\n================================================\n";
  std::cout << "RESUMEN DE TIEMPOS (" << total_steps << " iteraciones totales)\n";
  std::cout << "================================================\n";
  std::cout << std::fixed << std::setprecision(3);
  std::cout << "1. Generacion datos CPU (OpenMP) : " << t_cpu_data << " ms\n";
  std::cout << "2. Entrenamiento Total GPU       : " << total_train_ms << " ms ("
            << total_train_ms / 1000.0f << " s)\n";
  std::cout << "   - Tiempo promedio por epoca   : " << (total_train_ms / epochs) << " ms\n";
  std::cout << "   - Transferencia H2D (Batches) : " << total_h2d_ms << " ms ("
            << (total_h2d_ms / total_train_ms) * 100.0f << "%)\n";
  std::cout << "   - Forward Pass (5 capas)      : " << total_fwd_ms << " ms ("
            << (total_fwd_ms / total_train_ms) * 100.0f << "%)\n";
  std::cout << "   - Backward Pass (5 capas)     : " << total_bwd_ms << " ms ("
            << (total_bwd_ms / total_train_ms) * 100.0f << "%)\n";
  std::cout << "   - Actualizacion SGD (SAXPY)   : " << total_upd_ms << " ms ("
            << (total_upd_ms / total_train_ms) * 100.0f << "%)\n";

  // ================================================
  // 7. VALIDACION DE PREDICCIONES (Y = 2*X^2 + 1)
  // ================================================
  std::cout << "\n--- Ejemplos de prediccion (ultimo batch) ---\n";
  size_t last_offset = (size_t)(num_batches - 1) * B;
  for (int i = 0; i < 5; ++i) {
    float x_val = X[last_offset + i];
    float y_real = Y[last_offset + i];
    float y_pred = h_Y_pred[i];
    std::cout << "X = " << x_val << " | Real = " << y_real
              << " | Predicho = " << y_pred << '\n';
  }

  // ================================================
  // 8. LIBERAR RECURSOS
  // ================================================
  free(X);
  free(Y);

  CUDA_CHECK(cudaEventDestroy(start_total));
  CUDA_CHECK(cudaEventDestroy(stop_total));
  CUDA_CHECK(cudaEventDestroy(ev_start));
  CUDA_CHECK(cudaEventDestroy(ev_h2d));
  CUDA_CHECK(cudaEventDestroy(ev_fwd));
  CUDA_CHECK(cudaEventDestroy(ev_bwd));
  CUDA_CHECK(cudaEventDestroy(ev_upd));

  CUDNN_CHECK(cudnnDestroyActivationDescriptor(relu));

  for (int l = 0; l < NUM_LAYERS; ++l) {
    CUDNN_CHECK(cudnnDestroyTensorDescriptor(zDesc[l]));
    CUDNN_CHECK(cudnnDestroyTensorDescriptor(biasDesc[l]));

    CUDA_CHECK(cudaFree(d_W[l]));
    CUDA_CHECK(cudaFree(d_b[l]));
    CUDA_CHECK(cudaFree(d_Z[l]));
    CUDA_CHECK(cudaFree(d_A[l]));
    CUDA_CHECK(cudaFree(d_dW[l]));
    CUDA_CHECK(cudaFree(d_db[l]));
    CUDA_CHECK(cudaFree(d_dZ[l]));
    CUDA_CHECK(cudaFree(d_dA[l]));
  }

  CUBLAS_CHECK(cublasDestroy(blas));
  CUDNN_CHECK(cudnnDestroy(cudnn));

  CUDA_CHECK(cudaFree(d_X));
  CUDA_CHECK(cudaFree(d_Y_target));
  CUDA_CHECK(cudaFree(d_ones));

  return 0;
}