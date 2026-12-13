#ifndef GREENPEAS_POLICIES_STORAGE_CUDA_HPP
#define GREENPEAS_POLICIES_STORAGE_CUDA_HPP

/// Standard headers
#include <cstddef>
#include <stdexcept>
#include <string>
#include <type_traits>

/// CUDA headers
#include <cuda_runtime_api.h>

/// Project headers
#include "GreenPeas/Common.hpp"
#include "GreenPeas/Policies/Storage/PinnedHost.hpp"

namespace gp {

/// @brief Device (GPU) heap storage.
struct CUDAStorage {
  using TransferStorage = PinnedHostStorage;

  /// @brief Allocate an array of `size` elements in device memory.
  /// @tparam T Element type.
  /// @param size Number of elements.
  /// @return Pointer to the array; caller must pass it to `deallocate`.
  template <typename T>
  HOST static auto allocate(size_t size) -> T * {
    if (size == 0) {
      return nullptr;
    }
    T *data = nullptr;
    if (const auto status = cudaMalloc(&data, size * sizeof(T));
        status != cudaSuccess) {
      throw std::runtime_error(std::string("cudaMalloc: ") +
                               cudaGetErrorString(status));
    }
    return data;
  }

  /// @brief Deallocate an array allocated by `allocate`.
  /// @tparam T Element type.
  /// @param data Pointer returned by `allocate` (or null).
  template <typename T>
  HOST static void deallocate(T *data) {
    if (data) {
      cudaFree(data);
    }
  }

  /// @brief Copy `size` elements from `src` to `dst` (device or host).
  /// @tparam T Element type.
  /// @tparam DestinationStorage CUDA or host storage policy.
  /// @param dst Destination buffer.
  /// @param src Source buffer.
  /// @param size Number of `T` elements to copy.
  template <typename T, typename DestinationStorage>
  requires std::is_same_v<DestinationStorage, CUDAStorage> ||
      std::is_base_of_v<HostStorage, DestinationStorage>
          HOST static void
          copyTo(T *dst, const T *src, size_t size, DestinationStorage) {
    constexpr auto kind = std::is_same_v<DestinationStorage, CUDAStorage>
                              ? cudaMemcpyDeviceToDevice
                              : cudaMemcpyDeviceToHost;
    if (size == 0) {
      return;
    }
    const auto status = cudaMemcpy(dst, src, size * sizeof(T), kind);
    if (status != cudaSuccess) {
      throw std::runtime_error(std::string("cudaMemcpy: ") +
                               cudaGetErrorString(status));
    }
  }

  /// @brief Copy `size` elements from `src` (device or host) to `dst`.
  /// @tparam T Element type.
  /// @tparam SourceStorage CUDA or host storage policy.
  /// @param dst Destination buffer.
  /// @param src Source buffer.
  /// @param size Number of `T` elements to copy.
  template <typename T, typename SourceStorage>
  requires std::is_same_v<SourceStorage, CUDAStorage> ||
      std::is_base_of_v<HostStorage, SourceStorage>
          HOST static void
          copyFrom(T *dst, const T *src, size_t size, SourceStorage) {
    constexpr auto kind = std::is_same_v<SourceStorage, CUDAStorage>
                              ? cudaMemcpyDeviceToDevice
                              : cudaMemcpyHostToDevice;
    if (size == 0) {
      return;
    }
    const auto status = cudaMemcpy(dst, src, size * sizeof(T), kind);
    if (status != cudaSuccess) {
      throw std::runtime_error(std::string("cudaMemcpy: ") +
                               cudaGetErrorString(status));
    }
  }

  /// @brief Fill `[0, size)` with `0xFF` per byte.
  /// @tparam T Element type.
  /// @param data Buffer to fill.
  /// @param size Number of `T` elements.
  template <typename T>
  HOST static void set(T *data, size_t size) {
    if (size == 0) {
      return;
    }
    const auto status = cudaMemset(data, 0xFF, size * sizeof(T));
    if (status != cudaSuccess) {
      throw std::runtime_error(std::string("cudaMemset: ") +
                               cudaGetErrorString(status));
    }
  }

  /// @brief Zero-fill `[0, size)`.
  /// @tparam T Element type.
  /// @param data Buffer to clear.
  /// @param size Number of `T` elements.
  template <typename T>
  HOST static void clear(T *data, size_t size) {
    if (size == 0) {
      return;
    }
    const auto status = cudaMemset(data, 0x00, size * sizeof(T));
    if (status != cudaSuccess) {
      throw std::runtime_error(std::string("cudaMemset: ") +
                               cudaGetErrorString(status));
    }
  }
};

} // namespace gp

#endif // GREENPEAS_POLICIES_STORAGE_CUDA_HPP
