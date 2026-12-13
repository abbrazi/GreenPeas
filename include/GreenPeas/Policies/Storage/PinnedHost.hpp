#ifndef GREENPEAS_POLICIES_STORAGE_PINNEDHOST_HPP
#define GREENPEAS_POLICIES_STORAGE_PINNEDHOST_HPP

/// Standard headers
#include <cstddef>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>

/// CUDA headers
#include <cuda_runtime_api.h>

/// Project headers
#include "GreenPeas/Policies/Storage/Host.hpp"

namespace gp {

/// @brief Page-locked host storage for CUDA transfers.
struct PinnedHostStorage : HostStorage {
  /// @brief Allocate zero-initialized, page-locked host memory.
  template <typename T>
  HOST static auto allocate(size_t size) -> T * {
    static_assert(std::is_trivially_default_constructible_v<T> &&
                  std::is_trivially_destructible_v<T>);
    if (size == 0) {
      return nullptr;
    }
    void *storage = nullptr;
    if (const auto status = cudaMallocHost(&storage, size * sizeof(T));
        status != cudaSuccess) {
      throw std::runtime_error(std::string("cudaMallocHost: ") +
                               cudaGetErrorString(status));
    }
    auto *data = static_cast<T *>(storage);
    std::uninitialized_value_construct_n(data, size);
    return data;
  }

  /// @brief Release a page-locked allocation, if any.
  template <typename T>
  HOST static void deallocate(T *data) {
    if (data) {
      cudaFreeHost(data);
    }
  }
};

} // namespace gp

#endif // GREENPEAS_POLICIES_STORAGE_PINNEDHOST_HPP
