#include <cmath>
#include <cstdio>
#include <vector>

#include "dense_fitq.hip"
#define TRY(x)                                                 \
  do {                                                         \
    auto e = (x);                                              \
    if (e != hipSuccess) {                                     \
      fprintf(stderr, "HIP error %s\n", hipGetErrorString(e)); \
      return 2;                                                \
    }                                                          \
  } while (0)
int main() {
  unsigned h[4];
  for (int test = 0; test < 6; ++test) {
    if (fread(h, 4, 4, stdin) != 4) return 5;
    int m = h[0], n = h[1], k = h[2], len = h[3];
    std::vector<unsigned char> data(len);
    std::vector<float> truth(n * m), sc(m, 1.0f);
    std::vector<signed char> a(((m + 15) / 16) * 16 * k);
    std::vector<hip_bfloat16> out(m * n);
    if (fread(data.data(), 1, len, stdin) != len ||
        fread(a.data(), 1, a.size(), stdin) != a.size() ||
        fread(truth.data(), 4, m * n, stdin) != m * n)
      return 3;
    unsigned char* w;
    signed char* x;
    float* s;
    hip_bfloat16* y;
    TRY(hipMalloc(&w, len));
    TRY(hipMalloc(&x, a.size()));
    TRY(hipMalloc(&s, 4 * m));
    TRY(hipMalloc(&y, 2 * n * m));
    TRY(hipMemcpy(w, data.data(), len, hipMemcpyHostToDevice));
    TRY(hipMemcpy(x, a.data(), a.size(), hipMemcpyHostToDevice));
    TRY(hipMemcpy(s, sc.data(), 4 * m, hipMemcpyHostToDevice));
    dense_fitq_linear<<<dim3((n + 127) / 128, (m + 15) / 16), 256>>>(
        x, w, s, nullptr, y, m, n, k);
    TRY(hipGetLastError());
    TRY(hipMemcpy(out.data(), y, n * m * 2, hipMemcpyDeviceToHost));
    double diff = 0, sum = 0;
    for (int i = 0; i < n * m; i++) {
      diff += pow(double(float(out[i])) - truth[i], 2);
      sum += pow(double(truth[i]), 2);
    }
    printf("codec=%d m=%d n=%d k=%d relative L2 %.6g\n", data[0], m, n, k,
           sqrt(diff / sum));
    if (!(sqrt(diff / sum) < 0.004)) return 4;
    TRY(hipFree(x));
    TRY(hipFree(w));
    TRY(hipFree(y));
    TRY(hipFree(s));
  }
}
