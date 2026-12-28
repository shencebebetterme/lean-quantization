// Controlled lowering of four-input U8×S8 MatMulInteger on CPU.
// No changes to ONNX Runtime. Only the operators in the example domain opt in.
#define ORT_API_MANUAL_INIT
#include <onnxruntime_cxx_api.h>
#include <immintrin.h>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <vector>
#ifdef WITH_ONEDNN
#include "../onednn/kernel.hpp"
#endif

namespace {
enum class Mode { Raw, Split, Sparse, Dnnl };
struct Edit { size_t k, n; int delta; };

void require(bool ok, const char* why) {
  if (!ok) throw std::invalid_argument(why);
}

struct Kernel {
  Mode mode;
  size_t k, n;
  std::vector<int32_t> sums;
  std::vector<int8_t> packed;
  std::vector<Edit> edits;
#ifdef WITH_ONEDNN
  std::unique_ptr<lf_dnnl::Kernel> native;
#endif

  Kernel(Mode which, const OrtKernelInfo* info) : mode(which) {
    auto cfg = Ort::ConstKernelInfo{info};
    int fixed = 0;
    auto weights = cfg.GetTensorConstantInput(1, &fixed);
    require(fixed, "requires a constant B");
    const auto shape = weights.GetTensorTypeAndShapeInfo().GetShape();
    require(shape.size() == 2 && 0 < shape[0] && shape[0] <= 16384 && shape[0] % 4 == 0 &&
            0 < shape[1] && shape[1] % 16 == 0,
            "requires K multiple of 4 in [4,16384] and N a positive multiple of 16");
    k = shape[0];
    n = shape[1];
    auto bzero = cfg.GetTensorConstantInput(3, &fixed);
    require(fixed, "B zero point must be constant");
    const auto zs = bzero.GetTensorTypeAndShapeInfo().GetShape();
    const auto count = bzero.GetTensorTypeAndShapeInfo().GetElementCount();
    require(zs.empty() || (zs.size() == 1 && (count == 1 || count == n)), "bad B zero point shape");
    const auto* zp = bzero.GetTensorData<int8_t>();
    require(std::all_of(zp, zp + count, [](int8_t v){ return v == 0; }), "requires symmetric B");
    const auto* b = weights.GetTensorData<int8_t>();
#ifdef WITH_ONEDNN
    if (mode == Mode::Dnnl) {
      native = std::make_unique<lf_dnnl::Kernel>(k, n, b);
      return;
    }
#endif
    sums.resize(n);
    packed.resize(k * n);
    for (size_t j = 0; j < n; ++j)
      for (size_t i = 0; i < k; i += 2) {
        const int x = b[i*n+j], y = b[(i+1)*n+j];
        const int d = mode == Mode::Sparse ? x+y-std::clamp(x+y, -128, 128) : 0;
        if (d) edits.push_back({i+1, j, d});
        sums[j] += x + y;  // compensation uses original, unsplit column
        const auto p = (j/16)*16*k + (i/4)*64 + (j%16)*4 + (i%4);
        packed[p] = x;
        packed[p+1] = y-d;
      }
  }

// Four products, two saturating i16 sums, one widened i32 sum.
  template<bool split>
  static inline __m256i dot(__m256i a, __m256i b) {
    const auto ones = _mm256_set1_epi16(1);
    if constexpr (split) {
      const auto mask = _mm256_set1_epi8(127);
      auto lo = _mm256_maddubs_epi16(_mm256_and_si256(mask, a), b);
      auto hi = _mm256_maddubs_epi16(_mm256_andnot_si256(mask, a), b);
      return _mm256_add_epi32(_mm256_madd_epi16(lo, ones), _mm256_madd_epi16(hi, ones));
    }
    return _mm256_madd_epi16(_mm256_maddubs_epi16(a, b), ones);
  }

  template<int R, bool split>
  void tile(const uint8_t* a, uint8_t az, int32_t* out) const {
    for (size_t j = 0; j < n; j += 16) {
      __m256i left[R], right[R];
      auto neg = _mm256_set1_epi32(-int(az));
      auto l = _mm256_mullo_epi32(neg, _mm256_loadu_si256((const __m256i*)&sums[j]));
      auto r = _mm256_mullo_epi32(neg, _mm256_loadu_si256((const __m256i*)&sums[j+8]));
      for (int t = 0; t < R; ++t) { left[t] = l; right[t] = r; }
      const int8_t* block = packed.data() + j*k;
      for (size_t i = 0; i < k; i += 4) {
        auto b0 = _mm256_loadu_si256((const __m256i*)(block + i*16));
        auto b1 = _mm256_loadu_si256((const __m256i*)(block + i*16+32));
        for (int t = 0; t < R; ++t) {
          int32_t bits;
          std::memcpy(&bits, a+t*k+i, sizeof(bits));
          auto x = _mm256_set1_epi32(bits);
          left[t] = _mm256_add_epi32(left[t], dot<split>(x,b0));
          right[t] = _mm256_add_epi32(right[t], dot<split>(x,b1));
        }
      }
      for (int t = 0; t < R; ++t) {
        _mm256_storeu_si256((__m256i*)(out+t*n+j), left[t]);
        _mm256_storeu_si256((__m256i*)(out+t*n+j+8), right[t]);
      }
    }
    for (const auto& e : edits)
      for (int t = 0; t < R; ++t)
        out[t*n+e.n] += int(a[t*k+e.k]) * e.delta;
  }

  struct Work {
    const Kernel* op;
    const uint8_t* a;
    uint8_t az;
    int32_t* out;
    size_t rows;
  };

  template<bool split>
  static void multiply(void* ptr, size_t index) {
    auto& w = *static_cast<Work*>(ptr);
    const size_t row = index*4;
    const auto* a = w.a + row*w.op->k;
    auto* y = w.out + row*w.op->n;
    if (w.rows-row >= 4)
      w.op->tile<4, split>(a, w.az, y);
    else for (size_t i = 0; i < w.rows-row; ++i)
      w.op->tile<1, split>(a+i*w.op->k, w.az, y+i*w.op->n);
  }

  OrtStatusPtr ComputeV2(OrtKernelContext* context) noexcept {
    try {
      Ort::KernelContext ctx(context);
      auto a = ctx.GetInput(0);
      auto az = ctx.GetInput(2);
      auto dims = a.GetTensorTypeAndShapeInfo().GetShape();
      require(dims.size() >= 2 && size_t(dims.back()) == k, "A shape must be [...,M,K]");
      require(az.GetTensorTypeAndShapeInfo().GetElementCount() == 1, "requires scalar A zero point");
      const size_t rows = a.GetTensorTypeAndShapeInfo().GetElementCount() / k;
      dims.back() = n;
      auto out = ctx.GetOutput(0, dims);
      if (rows == 0) return nullptr;
      Work work{this, a.GetTensorData<uint8_t>(), *az.GetTensorData<uint8_t>(),
                out.GetTensorMutableData<int32_t>(), rows};
#ifdef WITH_ONEDNN
      if (native) {
        native->run(rows, work.a, work.az, work.out);
        return nullptr;
      }
#endif
      ctx.ParallelFor(mode == Mode::Split ? multiply<true> : multiply<false>, (rows+3)/4, 0, &work);
      return nullptr;
    } catch (const std::exception& e) { return Ort::Status(e).release(); }
  }
};

struct Op : Ort::CustomOpBase<Op, Kernel, true> {
  const char* name;
  Mode mode;
  Op(const char* label, Mode m) : name(label), mode(m) {}
  const char* GetName() const { return name; }
  size_t GetInputTypeCount() const { return 4; }
  size_t GetOutputTypeCount() const { return 1; }
  ONNXTensorElementDataType GetInputType(size_t i) const {
    return (i%2) ? ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8 : ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8;
  }
  ONNXTensorElementDataType GetOutputType(size_t) const {
    return ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32;
  }
  OrtStatusPtr CreateKernelV2(const OrtApi&, const OrtKernelInfo* info, void** out) const noexcept {
    try {
      *out = new Kernel(mode, info);
      return nullptr;
    } catch (const std::exception& e) { return Ort::Status(e).release(); }
  }
};

struct Domain {
  Op raw{"PairRaw", Mode::Raw}, split{"PairSplit", Mode::Split}, sparse{"PairSparse", Mode::Sparse};
#ifdef WITH_ONEDNN
  Op dnnl{"PairDnnl", Mode::Dnnl};
#endif
  Ort::CustomOpDomain domain{"org.leanfactory.pair"};
  Domain() {
    domain.Add(&raw);
    domain.Add(&split);
    domain.Add(&sparse);
#ifdef WITH_ONEDNN
    domain.Add(&dnnl);
#endif
  }
};
}  // namespace

extern "C" ORT_EXPORT OrtStatus* ORT_API_CALL
RegisterCustomOps(OrtSessionOptions* options, const OrtApiBase* base) {
  static std::once_flag initialized;
  std::call_once(initialized, [base](){ Ort::InitApi(base->GetApi(ORT_API_VERSION)); });
  try {
    static Domain registration;
    Ort::UnownedSessionOptions{options}.Add(registration.domain);
    return nullptr;
  } catch (const std::exception& e) { return Ort::Status(e).release(); }
}
