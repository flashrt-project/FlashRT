// SPDX-License-Identifier: Apache-2.0
//
// Host side of tma.cuh: tensor maps through the driver's cuTensorMapEncodeTiled, kept per (pointer, shape, box).
#include <cstring>
#include <mutex>
#include <unordered_map>

#include "hybrid_sm90/tma.cuh"

namespace frt_hybrid {
namespace {

typedef CUresult (*EncodeTiledFn)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*,
                                  const cuuint64_t*, const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave,
                                  CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);

EncodeTiledFn encode_tiled() {
  static EncodeTiledFn fn = [] {
    void* p = nullptr;
    cudaDriverEntryPointQueryResult q;
    if (cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &p, cudaEnableDefault, &q) != cudaSuccess ||
        q != cudaDriverEntryPointSuccess)
      p = nullptr;
    return reinterpret_cast<EncodeTiledFn>(p);
  }();
  return fn;
}

struct Key {
  uintptr_t ptr;
  long rows, row_bytes, stride;
  int box_rows, box_bytes, swizzle, pad;
  bool operator==(const Key& o) const { return std::memcmp(this, &o, sizeof(Key)) == 0; }
};
struct KeyHash {
  size_t operator()(const Key& k) const noexcept {
    size_t h = std::hash<uintptr_t>()(k.ptr);
    for (long v : {k.rows, k.row_bytes, k.stride, (long)k.box_rows, (long)k.box_bytes, (long)k.swizzle})
      h = h * 1099511628211ull ^ std::hash<long>()(v);
    return h;
  }
};

}  // namespace

const CUtensorMap* tensor_map(const void* p, long rows, long row_bytes, long stride, int box_rows, int box_bytes,
                              bool swizzle) {
  static std::mutex mu;
  static std::unordered_map<Key, CUtensorMap, KeyHash> cache;
  Key key;
  std::memset(&key, 0, sizeof(key));
  key.ptr = reinterpret_cast<uintptr_t>(p);
  key.rows = rows; key.row_bytes = row_bytes; key.stride = stride;
  key.box_rows = box_rows; key.box_bytes = box_bytes; key.swizzle = swizzle;
  std::lock_guard<std::mutex> lock(mu);
  auto it = cache.find(key);
  if (it != cache.end()) return &it->second;
  EncodeTiledFn fn = encode_tiled();
  if (!fn) return nullptr;
  CUtensorMap m;
  cuuint64_t dims[2] = {(cuuint64_t)row_bytes, (cuuint64_t)rows};
  cuuint64_t strides[1] = {(cuuint64_t)stride};
  cuuint32_t box[2] = {(cuuint32_t)box_bytes, (cuuint32_t)box_rows};
  cuuint32_t es[2] = {1, 1};
  if (fn(&m, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<void*>(p), dims, strides, box, es,
         CU_TENSOR_MAP_INTERLEAVE_NONE, swizzle ? CU_TENSOR_MAP_SWIZZLE_128B : CU_TENSOR_MAP_SWIZZLE_NONE,
         CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS)
    return nullptr;
  return &cache.emplace(key, m).first->second;
}

}  // namespace frt_hybrid
