#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cudnn.h>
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
  // 1. HIPERPARAMETROS Y DIMENSIONES DE LA RED
  // ================================================
  const int n_examples = 1048576; // 2^20 ejemplos
  const int B = 256;              // batch_size
  const int epochs = 16;          // epochs
  const int n_threads = 16;       // n_threads
  const float learning_rate = 0.01f;

  const int num_batches = n_examples / B; // 4096 batches

  const int input_size = 1; // Neuronas de entrada (X)
  const int H = 256;        // Neuronas ocultas
  const int out_size = 1;   // Neuronas de salida (Y = 2*X^2 + 1)

  // ================================================
  // 2. GENERACION DE DATOS EN CPU (Y = 2*X^2 + 1)
  // ================================================
  srand48(42);
  float *X = (float *)malloc((size_t)input_size * n_examples * sizeof(float));
  float *Y = (float *)malloc((size_t)out_size * n_examples * sizeof(float));

  // drand48() no es thread-safe, por lo que X se llena secuencialmente
  for (int i = 0; i < n_examples; i++) {
    X[i] = (float)drand48();
  }

  // Calculo paralelo de Y usando n_threads = 16
#pragma omp parallel for num_threads(n_threads)
  for (int i = 0; i < n_examples; i++) {
    Y[i] = 2.0f * X[i] * X[i] + 1.0f;
  }

  // Inicializacion de pesos y sesgos
  std::vector<float> h_W1 = random_weights((size_t)input_size * H, 2);
  std::vector<float> h_b1 = random_weights(H, 3);
  std::vector<float> h_W2 = random_weights((size_t)H * out_size, 4);
  std::vector<float> h_b2 = random_weights(out_size, 5);

  std::vector<float> h_Y_pred((size_t)B * out_size, 0.0f);
  std::vector<float> h_ones(B, 1.0f);

  // ================================================
  // 3. MEMORIA EN GPU
  // ================================================
  float *d_X, *d_Y_target, *d_W1, *d_b1, *d_Z1, *d_A1;
  float *d_W2, *d_b2, *d_Y;
  float *d_dY, *d_dW2, *d_db2, *d_dA1, *d_dZ1, *d_dW1, *d_db1, *d_ones;

  CUDA_CHECK(cudaMalloc(&d_X, (size_t)B * input_size * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_Y_target, (size_t)B * out_size * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_W1, (size_t)input_size * H * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_b1, (size_t)H * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_Z1, (size_t)B * H * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_A1, (size_t)B * H * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_W2, (size_t)H * out_size * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_b2, (size_t)out_size * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_Y, (size_t)B * out_size * sizeof(float)));

  CUDA_CHECK(cudaMalloc(&d_dY, (size_t)B * out_size * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_dW2, (size_t)H * out_size * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_db2, (size_t)out_size * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_dA1, (size_t)B * H * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_dZ1, (size_t)B * H * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_dW1, (size_t)input_size * H * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_db1, (size_t)H * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_ones, (size_t)B * sizeof(float)));

  CUDA_CHECK(cudaMemcpy(d_W1, h_W1.data(), h_W1.size() * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_b1, h_b1.data(), h_b1.size() * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_W2, h_W2.data(), h_W2.size() * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_b2, h_b2.data(), h_b2.size() * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_ones, h_ones.data(), h_ones.size() * sizeof(float), cudaMemcpyHostToDevice));

  // ================================================
  // 4. INICIALIZAR cuBLAS, cuDNN Y DESCRIPTORES
  // ================================================
  cublasHandle_t blas;
  cudnnHandle_t cudnn;
  CUDNN_CHECK(cudnnCreate(&cudnn));
  CUBLAS_CHECK(cublasCreate(&blas));

  cudnnTensorDescriptor_t z1Desc, bias1Desc, yDesc, bias2Desc;
  CUDNN_CHECK(cudnnCreateTensorDescriptor(&z1Desc));
  CUDNN_CHECK(cudnnCreateTensorDescriptor(&bias1Desc));
  CUDNN_CHECK(cudnnCreateTensorDescriptor(&yDesc));
  CUDNN_CHECK(cudnnCreateTensorDescriptor(&bias2Desc));

  CUDNN_CHECK(cudnnSetTensor4dDescriptor(z1Desc, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT, B, H, 1, 1));
  CUDNN_CHECK(cudnnSetTensor4dDescriptor(bias1Desc, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT, 1, H, 1, 1));
  CUDNN_CHECK(cudnnSetTensor4dDescriptor(yDesc, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT, B, out_size, 1, 1));
  CUDNN_CHECK(cudnnSetTensor4dDescriptor(bias2Desc, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT, 1, out_size, 1, 1));

  cudnnActivationDescriptor_t relu;
  CUDNN_CHECK(cudnnCreateActivationDescriptor(&relu));
  CUDNN_CHECK(cudnnSetActivationDescriptor(relu, CUDNN_ACTIVATION_RELU, CUDNN_PROPAGATE_NAN, 0.0));

  const float alpha = 1.0f;
  const float beta = 0.0f;
  const float neg_lr = -learning_rate;
  const float scale_grad = 2.0f / static_cast<float>(B); // Derivada de MSE: 2*(y_pred - y_true)/B
  const float neg_one = -1.0f;

  // ================================================
  // 5. BUCLE DE ENTRENAMIENTO (EPOCHS Y BATCHES)
  // ================================================
  for (int epoch = 0; epoch < epochs; ++epoch) {
    for (int batch = 0; batch < num_batches; ++batch) {
      size_t offset_x = (size_t)batch * B * input_size;
      size_t offset_y = (size_t)batch * B * out_size;

      CUDA_CHECK(cudaMemcpy(d_X, X + offset_x, B * input_size * sizeof(float), cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(d_Y_target, Y + offset_y, B * out_size * sizeof(float), cudaMemcpyHostToDevice));

      // --- FORWARD PASS ---
      CUBLAS_CHECK(cublasSgemm(blas, CUBLAS_OP_N, CUBLAS_OP_N, H, B, input_size, &alpha, d_W1, H, d_X, input_size, &beta, d_Z1, H));
      CUDNN_CHECK(cudnnAddTensor(cudnn, &alpha, bias1Desc, d_b1, &alpha, z1Desc, d_Z1));
      CUDNN_CHECK(cudnnActivationForward(cudnn, relu, &alpha, z1Desc, d_Z1, &beta, z1Desc, d_A1));

      CUBLAS_CHECK(cublasSgemm(blas, CUBLAS_OP_N, CUBLAS_OP_N, out_size, B, H, &alpha, d_W2, out_size, d_A1, H, &beta, d_Y, out_size));
      CUDNN_CHECK(cudnnAddTensor(cudnn, &alpha, bias2Desc, d_b2, &alpha, yDesc, d_Y));

      // --- BACKWARD PASS ---
      // dY = 2 * (Y - Y_target) / B
      CUDA_CHECK(cudaMemcpy(d_dY, d_Y, B * out_size * sizeof(float), cudaMemcpyDeviceToDevice));
      CUBLAS_CHECK(cublasSaxpy(blas, B * out_size, &neg_one, d_Y_target, 1, d_dY, 1));
      CUBLAS_CHECK(cublasSscal(blas, B * out_size, &scale_grad, d_dY, 1));

      // dW2 y db2
      CUBLAS_CHECK(cublasSgemm(blas, CUBLAS_OP_N, CUBLAS_OP_T, out_size, H, B, &alpha, d_dY, out_size, d_A1, H, &beta, d_dW2, out_size));
      CUBLAS_CHECK(cublasSgemv(blas, CUBLAS_OP_N, out_size, B, &alpha, d_dY, out_size, d_ones, 1, &beta, d_db2, 1));

      // dA1 y dZ1
      CUBLAS_CHECK(cublasSgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N, H, B, out_size, &alpha, d_W2, out_size, d_dY, out_size, &beta, d_dA1, H));
      CUDNN_CHECK(cudnnActivationBackward(cudnn, relu, &alpha, z1Desc, d_A1, z1Desc, d_dA1, z1Desc, d_Z1, &beta, z1Desc, d_dZ1));

      // dW1 y db1
      CUBLAS_CHECK(cublasSgemm(blas, CUBLAS_OP_N, CUBLAS_OP_T, H, input_size, B, &alpha, d_dZ1, H, d_X, input_size, &beta, d_dW1, H));
      CUBLAS_CHECK(cublasSgemv(blas, CUBLAS_OP_N, H, B, &alpha, d_dZ1, H, d_ones, 1, &beta, d_db1, 1));

      // --- ACTUALIZACION DE PESOS (SGD) ---
      CUBLAS_CHECK(cublasSaxpy(blas, H * out_size, &neg_lr, d_dW2, 1, d_W2, 1));
      CUBLAS_CHECK(cublasSaxpy(blas, out_size, &neg_lr, d_db2, 1, d_b2, 1));
      CUBLAS_CHECK(cublasSaxpy(blas, input_size * H, &neg_lr, d_dW1, 1, d_W1, 1));
      CUBLAS_CHECK(cublasSaxpy(blas, H, &neg_lr, d_db1, 1, d_b1, 1));
    }

    // Evaluar MSE en el ultimo batch de la epoca
    CUDA_CHECK(cudaMemcpy(h_Y_pred.data(), d_Y, h_Y_pred.size() * sizeof(float), cudaMemcpyDeviceToHost));
    float mse = 0.0f;
    size_t last_offset = (size_t)(num_batches - 1) * B * out_size;
    for (int i = 0; i < B; ++i) {
      float diff = h_Y_pred[i] - Y[last_offset + i];
      mse += diff * diff;
    }
    mse /= B;

    std::cout << "Epoch " << (epoch + 1) << "/" << epochs << " - Loss (MSE): " << mse << '\n';
  }

  // ================================================
  // 6. VALIDACION DE PREDICCIONES (Y = 2*X^2 + 1)
  // ================================================
  std::cout << "\n--- Ejemplos de prediccion (ultimo batch) ---\n";
  size_t last_offset = (size_t)(num_batches - 1) * B;
  for (int i = 0; i < 5; ++i) {
    float x_val = X[last_offset + i];
    float y_real = Y[last_offset + i];
    float y_pred = h_Y_pred[i];
    std::cout << "X = " << x_val << " | Real = " << y_real << " | Predicho = " << y_pred << '\n';
  }

  // ================================================
  // 7. LIBERAR RECURSOS
  // ================================================
  free(X);
  free(Y);

  CUDNN_CHECK(cudnnDestroyActivationDescriptor(relu));
  CUDNN_CHECK(cudnnDestroyTensorDescriptor(z1Desc));
  CUDNN_CHECK(cudnnDestroyTensorDescriptor(bias1Desc));
  CUDNN_CHECK(cudnnDestroyTensorDescriptor(yDesc));
  CUDNN_CHECK(cudnnDestroyTensorDescriptor(bias2Desc));

  CUBLAS_CHECK(cublasDestroy(blas));
  CUDNN_CHECK(cudnnDestroy(cudnn));

  CUDA_CHECK(cudaFree(d_X));
  CUDA_CHECK(cudaFree(d_Y_target));
  CUDA_CHECK(cudaFree(d_W1));
  CUDA_CHECK(cudaFree(d_b1));
  CUDA_CHECK(cudaFree(d_Z1));
  CUDA_CHECK(cudaFree(d_A1));
  CUDA_CHECK(cudaFree(d_W2));
  CUDA_CHECK(cudaFree(d_b2));
  CUDA_CHECK(cudaFree(d_Y));
  CUDA_CHECK(cudaFree(d_dY));
  CUDA_CHECK(cudaFree(d_dW2));
  CUDA_CHECK(cudaFree(d_db2));
  CUDA_CHECK(cudaFree(d_dA1));
  CUDA_CHECK(cudaFree(d_dZ1));
  CUDA_CHECK(cudaFree(d_dW1));
  CUDA_CHECK(cudaFree(d_db1));
  CUDA_CHECK(cudaFree(d_ones));

  return 0;
}