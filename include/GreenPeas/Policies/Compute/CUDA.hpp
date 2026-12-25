#ifndef GREENPEAS_POLICIES_COMPUTE_CUDA_HPP
#define GREENPEAS_POLICIES_COMPUTE_CUDA_HPP

/// Standard headers
#include <algorithm>
#include <stdexcept>
#include <string>

/// CUDA headers
#include <cooperative_groups.h>
#include <cub/cub.cuh>
#include <cuda_runtime_api.h>
#include <thrust/iterator/zip_iterator.h>
#include <thrust/tuple.h>

/// Project headers
#include "GreenPeas/Common.hpp"
#include "GreenPeas/Policies/Compute/CUDAHandlers.hpp"
#include "GreenPeas/QEC/ErrorAnalysis/Workspace.hpp"

namespace gp {

/// @brief Cooperative kernel: traverse layers backwards, invoking @p handle.
/// @tparam Handler Callable invoked as `handle(node, word, neighbors)`.
/// @param graph Non-owning STEPG adjacency view.
/// @param numLayers Number of time layers.
/// @param numNodesPerLayer Number of error nodes per layer.
/// @param numWordsPerNode Number of 64-bit sensitivity words per node.
/// @param handle Per-(node, word) functor.
template <typename Handler>
GLOBAL void backwardsLayerTraversalKernel(CUDAGraphView graph,
                                          uint32_t numLayers,
                                          uint32_t numNodesPerLayer,
                                          uint32_t numWordsPerNode,
                                          Handler handle) {
  auto grid = cooperative_groups::this_grid();

  const uint32_t workPerLayer = numNodesPerLayer * numWordsPerNode;

  // The nodes in the final layer have zero degree
  for (int layer = numLayers - 2; layer >= 0; --layer) {
    // Grid-stride loop (word-major order)
    for (uint32_t i = grid.thread_rank(); i < workPerLayer; i += grid.size()) {
      const uint32_t k = i / numNodesPerLayer;
      const uint32_t j = i % numNodesPerLayer;

      const uint32_t node = layer * numNodesPerLayer + j;
      const uint64_t neighbors = __ldg(&graph[node]);

      handle(node, k, neighbors);
    }

    // Global sync between layers
    grid.sync();
  }
}

/// @brief Invoke @p handle once per index in `[0, count)`.
/// @tparam Handler Callable invoked as `handle(index)`.
/// @param count Number of items to visit.
/// @param handle Per-item functor.
template <typename Handler>
GLOBAL void monolithicTraversalKernel(uint32_t count, Handler handle) {
  const uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;

  if (index < count) {
    handle(index);
  }
}

/// @brief Kernel: scatter matrix rows from @p from into @p to at @p newRows.
/// @tparam ValueT Element type.
/// @param from Source matrix.
/// @param to Destination matrix.
/// @param newRows Destination row for each source row.
/// @param numRows Number of rows to scatter.
/// @param numCols Number of columns per row.
template <typename ValueT>
GLOBAL void scatterKernel(CUDAMatrixView<ValueT> from,
                          CUDAMatrixView<ValueT> to,
                          CUDAVectorView<uint32_t> newRows,
                          uint32_t numRows,
                          uint32_t numCols) {
  const uint32_t row = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t col = blockIdx.y * blockDim.y + threadIdx.y;

  if (row < numRows && col < numCols) {
    to(newRows[row], col) = from(row, col);
  }
}

/// @brief Kernel: gather matrix rows from @p from at @p oldRows into @p to.
/// @tparam ValueT Element type.
/// @param from Source matrix.
/// @param to Destination matrix.
/// @param oldRows Source row for each destination row.
/// @param numRows Number of rows to gather.
/// @param numCols Number of columns per row.
template <typename ValueT>
GLOBAL void gatherKernel(CUDAMatrixView<ValueT> from,
                         CUDAMatrixView<ValueT> to,
                         CUDAVectorView<uint32_t> oldRows,
                         uint32_t numRows,
                         uint32_t numCols) {
  const uint32_t row = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t col = blockIdx.y * blockDim.y + threadIdx.y;

  if (row < numRows && col < numCols) {
    to(row, col) = from(oldRows[row], col);
  }
}

/// @brief Kernel: scatter vector from @p from into @p to at @p newIndices.
/// @tparam ValueT Element type.
/// @param from Source vector.
/// @param to Destination vector.
/// @param newIndices Destination index for each source element.
/// @param size Number of elements to scatter.
template <typename ValueT>
GLOBAL void scatterKernel(CUDAVectorView<ValueT> from,
                          CUDAVectorView<ValueT> to,
                          CUDAVectorView<uint32_t> newIndices,
                          uint32_t size) {
  const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;

  if (idx < size) {
    to[newIndices[idx]] = from[idx];
  }
}

/// @brief Kernel: gather vector from @p from at @p oldIndices into @p to.
/// @tparam ValueT Element type.
/// @param from Source vector.
/// @param to Destination vector.
/// @param oldIndices Source index for each destination element.
/// @param size Number of elements to gather.
template <typename ValueT>
GLOBAL void gatherKernel(CUDAVectorView<ValueT> from,
                         CUDAVectorView<ValueT> to,
                         CUDAVectorView<uint32_t> oldIndices,
                         uint32_t size) {
  const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;

  if (idx < size) {
    to[idx] = from[oldIndices[idx]];
  }
}

/// @brief CUDA compute policy for the error-analysis pipeline.
struct CUDACompute {
  // Below this size the extra scan and transfer can outweigh packing savings.
  static constexpr uint32_t minPackedClasses = 4096;

  /// @brief Launch cooperative backwards layer traversal.
  /// @tparam Handler Callable invoked as `handle(node, word, neighbors)`.
  /// @param graph Non-owning STEPG adjacency view.
  /// @param numLayers Number of time layers.
  /// @param numNodesPerLayer Number of error nodes per layer.
  /// @param numWordsPerNode Number of 64-bit sensitivity words per node.
  /// @param handle Per-(node, word) functor.
  template <typename Handler>
  HOST static void backwardLayerTraversal(CUDAGraphView graph,
                                          uint32_t numLayers,
                                          uint32_t numNodesPerLayer,
                                          uint32_t numWordsPerNode,
                                          Handler handle) {
    dim3 blockSize(32, 8);
    int numSMs = 0;
    int device = 0;
    if (const auto status = cudaGetDevice(&device); status != cudaSuccess) {
      throw std::runtime_error(std::string("cudaGetDevice: ") +
                               cudaGetErrorString(status));
    }
    if (const auto status = cudaDeviceGetAttribute(
            &numSMs, cudaDevAttrMultiProcessorCount, device);
        status != cudaSuccess) {
      throw std::runtime_error(std::string("cudaDeviceGetAttribute: ") +
                               cudaGetErrorString(status));
    }
    dim3 gridSize(static_cast<unsigned>(numSMs * 2));

    // Pack kernel arguments
    void *kernelArgs[] = {(void *)&graph,
                          (void *)&numLayers,
                          (void *)&numNodesPerLayer,
                          (void *)&numWordsPerNode,
                          (void *)&handle};

    // Launch the kernel with cooperative groups for synchronization
    const auto status = cudaLaunchCooperativeKernel(
        (void *)backwardsLayerTraversalKernel<Handler>,
        gridSize,
        blockSize,
        kernelArgs);
    if (status != cudaSuccess) {
      throw std::runtime_error(std::string("backwardsLayerTraversalKernel: ") +
                               cudaGetErrorString(status));
    }
  }

  /// @brief Launch one thread per item.
  /// @tparam Handler Callable invoked as `handle(index)`.
  /// @param count Number of items to visit.
  /// @param handle Per-item functor.
  template <typename Handler>
  HOST static void monolithicTraversal(uint32_t count, Handler handle) {
    if (count == 0) {
      return;
    }
    constexpr uint32_t threadsPerBlock = 256;
    const uint32_t blocks = 1 + (count - 1) / threadsPerBlock;

    monolithicTraversalKernel<<<blocks, threadsPerBlock>>>(count, handle);
    if (const auto status = cudaGetLastError(); status != cudaSuccess) {
      throw std::runtime_error(std::string("monolithicTraversalKernel: ") +
                               cudaGetErrorString(status));
    }
  }

  /// @brief Scatter matrix rows according to @p newRows.
  /// @tparam ValueT Element type.
  /// @param from Source matrix.
  /// @param to Destination matrix.
  /// @param newRows Destination row for each source row.
  /// @param numRows Number of rows to scatter.
  /// @param numCols Number of columns per row.
  template <typename ValueT>
  HOST static void scatter(CUDAMatrixView<ValueT> from,
                           CUDAMatrixView<ValueT> to,
                           CUDAVectorView<uint32_t> newRows,
                           uint32_t numRows,
                           uint32_t numCols) {
    dim3 blockSize(32, 8);
    dim3 gridSize((numRows + blockSize.x - 1) / blockSize.x,
                  (numCols + blockSize.y - 1) / blockSize.y);

    scatterKernel<<<gridSize, blockSize>>>(from, to, newRows, numRows, numCols);
    if (const auto status = cudaGetLastError(); status != cudaSuccess) {
      throw std::runtime_error(std::string("scatterKernel: ") +
                               cudaGetErrorString(status));
    }
  }

  /// @brief Gather matrix rows according to @p oldRows.
  /// @tparam ValueT Element type.
  /// @param from Source matrix.
  /// @param to Destination matrix.
  /// @param oldRows Source row for each destination row.
  /// @param numRows Number of rows to gather.
  /// @param numCols Number of columns per row.
  template <typename ValueT>
  HOST static void gather(CUDAMatrixView<ValueT> from,
                          CUDAMatrixView<ValueT> to,
                          CUDAVectorView<uint32_t> oldRows,
                          uint32_t numRows,
                          uint32_t numCols) {
    dim3 blockSize(32, 8);
    dim3 gridSize((numRows + blockSize.x - 1) / blockSize.x,
                  (numCols + blockSize.y - 1) / blockSize.y);

    gatherKernel<<<gridSize, blockSize>>>(from, to, oldRows, numRows, numCols);
    if (const auto status = cudaGetLastError(); status != cudaSuccess) {
      throw std::runtime_error(std::string("gatherKernel: ") +
                               cudaGetErrorString(status));
    }
  }

  /// @brief Scatter vector elements according to @p newIndices.
  /// @tparam ValueT Element type.
  /// @param from Source vector.
  /// @param to Destination vector.
  /// @param newIndices Destination index for each source element.
  /// @param size Number of elements to scatter.
  template <typename ValueT>
  HOST static void scatter(CUDAVectorView<ValueT> from,
                           CUDAVectorView<ValueT> to,
                           CUDAVectorView<uint32_t> newIndices,
                           uint32_t size) {
    int threadsPerBlock = 256;
    int blocks = (size + threadsPerBlock - 1) / threadsPerBlock;

    scatterKernel<<<blocks, threadsPerBlock>>>(from, to, newIndices, size);
    if (const auto status = cudaGetLastError(); status != cudaSuccess) {
      throw std::runtime_error(std::string("scatterKernel: ") +
                               cudaGetErrorString(status));
    }
  }

  /// @brief Gather vector elements according to @p oldIndices.
  /// @tparam ValueT Element type.
  /// @param from Source vector.
  /// @param to Destination vector.
  /// @param oldIndices Source index for each destination element.
  /// @param size Number of elements to gather.
  template <typename ValueT>
  HOST static void gather(CUDAVectorView<ValueT> from,
                          CUDAVectorView<ValueT> to,
                          CUDAVectorView<uint32_t> oldIndices,
                          uint32_t size) {
    int threadsPerBlock = 256;
    int blocks = (size + threadsPerBlock - 1) / threadsPerBlock;

    gatherKernel<<<blocks, threadsPerBlock>>>(from, to, oldIndices, size);
    if (const auto status = cudaGetLastError(); status != cudaSuccess) {
      throw std::runtime_error(std::string("gatherKernel: ") +
                               cudaGetErrorString(status));
    }
  }

  /// @brief Key-value radix sort via CUB double buffers (result in buffer A).
  /// @tparam KeyT Key type.
  /// @tparam ValT Value type.
  /// @param keysA Primary key buffer (receives sorted keys).
  /// @param keysB Alternate key buffer.
  /// @param valsA Primary value buffer (receives sorted values).
  /// @param valsB Alternate value buffer.
  /// @param numItems Number of key-value pairs.
  /// @param scratch CUB temporary storage (null to query size).
  /// @return Temporary storage size reported by CUB, in bytes.
  template <typename KeyT, typename ValT>
  HOST static auto sort(CUDAVectorView<KeyT> &keysA,
                        CUDAVectorView<KeyT> &keysB,
                        CUDAVectorView<ValT> &valsA,
                        CUDAVectorView<ValT> &valsB,
                        uint32_t numItems,
                        CUDAVectorView<uint8_t> scratch) -> size_t {
    // Wrap in double buffers
    cub::DoubleBuffer<KeyT> keys(keysA.data, keysB.data);
    cub::DoubleBuffer<ValT> vals(valsA.data, valsB.data);

    size_t bytes = scratch.size;
    const auto status = cub::DeviceRadixSort::SortPairs(
        scratch.data, bytes, keys, vals, numItems);
    if (status != cudaSuccess) {
      throw std::runtime_error(
          std::string("cub::DeviceRadixSort::SortPairs: ") +
          cudaGetErrorString(status));
    }

    // Sync keys, result in buffer A
    keysA.data = keys.Current();
    keysB.data = keys.Alternate();

    // Sync vals, result in buffer A
    valsA.data = vals.Current();
    valsB.data = vals.Alternate();
    return bytes;
  }

  /// @brief Reduce-by-key via CUB; writes run count to @p numRuns.
  /// @tparam KeyT Key type.
  /// @tparam ValT First zipped value type.
  /// @tparam ExtT Second zipped value type.
  /// @tparam Handler Binary reduction operator over `(ValT, ExtT)` tuples.
  /// @param keysA Input keys.
  /// @param keysB Output unique keys.
  /// @param valsA Input first values.
  /// @param valsB Output reduced first values.
  /// @param extsA Input second values.
  /// @param extsB Output reduced second values.
  /// @param numRuns Output number of unique keys / runs.
  /// @param handle Binary reduction operator.
  /// @param numItems Number of input items.
  /// @param scratch CUB temporary storage (null to query size).
  /// @return Temporary storage size reported by CUB, in bytes.
  template <typename KeyT, typename ValT, typename ExtT, typename Handler>
  HOST static auto reduce(CUDAVectorView<KeyT> &keysA,
                          CUDAVectorView<KeyT> &keysB,
                          CUDAVectorView<ValT> &valsA,
                          CUDAVectorView<ValT> &valsB,
                          CUDAVectorView<ExtT> &extsA,
                          CUDAVectorView<ExtT> &extsB,
                          CUDAScalarView<uint32_t> numRuns,
                          Handler handle,
                          uint32_t numItems,
                          CUDAVectorView<uint8_t> scratch) -> size_t {
    // Create I/O iterators
    auto zipi =
        thrust::make_zip_iterator(thrust::make_tuple(valsA.data, extsA.data));
    auto zipo =
        thrust::make_zip_iterator(thrust::make_tuple(valsB.data, extsB.data));

    size_t bytes = scratch.size;
    const auto status = cub::DeviceReduce::ReduceByKey(scratch.data,
                                                       bytes,
                                                       keysA.data,
                                                       keysB.data,
                                                       zipi,
                                                       zipo,
                                                       numRuns.data,
                                                       handle,
                                                       numItems);
    if (status != cudaSuccess) {
      throw std::runtime_error(std::string("cub::DeviceReduce::ReduceByKey: ") +
                               cudaGetErrorString(status));
    }
    return bytes;
  }

  /// @brief Compute an in-place exclusive prefix sum.
  /// @param values Counts to replace with their starting offsets.
  /// @param scratch CUB temporary storage (null to query size).
  /// @return Temporary storage size reported by CUB, in bytes.
  HOST static auto exclusiveSum(CUDAVectorView<uint32_t> values,
                                CUDAVectorView<uint8_t> scratch) -> size_t {
    size_t bytes = scratch.size;
    const auto status = cub::DeviceScan::ExclusiveSum(
        scratch.data, bytes, values.data, values.data, values.size);
    if (status != cudaSuccess) {
      throw std::runtime_error(std::string("cub::DeviceScan::ExclusiveSum: ") +
                               cudaGetErrorString(status));
    }
    return bytes;
  }

  /// @brief Query CUB scratch sizes for sort, reduce, and output packing.
  /// @tparam Worldview Non-owning driver / workspace view.
  /// @param view World view used to size CUB queries.
  /// @param numNodes Number of error nodes.
  /// @return Maximum scratch size in bytes.
  template <typename Worldview>
  HOST static auto getScratchpadSize(Worldview view, uint32_t numNodes)
      -> uint32_t {
    // A null scratchpad makes CUB report sizes without launching kernels.
    view.scratchpad = {};
    const size_t sortBytes = sortErrorClasses(view, numNodes);
    const size_t reduceBytes = reduceErrorClasses(view, numNodes);

    size_t scanBytes = 0;
    if (numNodes >= minPackedClasses) {
      // Each packed row needs an offset, plus one for the total.
      // UINT32_MAX rows fall back to dense output.
      const uint32_t maxOffsets = std::min(numNodes, UINT32_MAX - 1) + 1;
      scanBytes = exclusiveSum({maxOffsets, nullptr}, {});
    }

    const size_t bytes = std::max({sortBytes, reduceBytes, scanBytes});
    if (bytes > UINT32_MAX) {
      throw std::overflow_error(
          "CUB scratchpad exceeds the 32-bit size limit.");
    }
    return static_cast<uint32_t>(bytes);
  }

  /// @brief Scatter compressed sensitivity map into the dense matrix.
  /// @tparam Worldview Non-owning driver / workspace view.
  /// @param view World view containing sensitivity map and matrix.
  /// @param numMeasurements Number of non-zero sensitivity map rows.
  /// @param numWordsPerNode Number of 64-bit sensitivity words per node.
  template <typename Worldview>
  HOST static void scatterInitialSensitivities(Worldview view,
                                               uint32_t numMeasurements,
                                               uint32_t numWordsPerNode) {
    scatter(view.sense.map.vals,
            view.sense.matrix,
            view.sense.map.keys,
            numMeasurements,
            numWordsPerNode);
  }

  /// @brief Propagate sensitivities backwards through the STEPG.
  /// @tparam Worldview Non-owning driver / workspace view.
  /// @param view World view containing graph and sensitivity matrix.
  /// @param numLayers Number of time layers.
  /// @param numNodesPerLayer Number of error nodes per layer.
  /// @param numWordsPerNode Number of 64-bit sensitivity words per node.
  template <typename Worldview>
  HOST static void genSensitivities(Worldview view,
                                    uint32_t numLayers,
                                    uint32_t numNodesPerLayer,
                                    uint32_t numWordsPerNode) {
    backwardLayerTraversal(view.graph,
                           numLayers,
                           numNodesPerLayer,
                           numWordsPerNode,
                           CUDASensitivityGenerator(view.sense.matrix));
  }

  /// @brief Build error classes, hashes, and indices from sensitivities.
  /// @tparam Worldview Non-owning driver / workspace view.
  /// @param view World view containing sensitivities and error workspace.
  /// @param numNodes Number of error nodes.
  /// @param numWordsPerNode Number of 64-bit sensitivity words per node.
  template <size_t W = 32, typename Worldview>
  HOST static void
  genErrorClasses(Worldview view, uint32_t numNodes, uint32_t numWordsPerNode) {
    monolithicTraversal(numNodes,
                        CUDAErrorClassGenerator<W>(view.sense.matrix,
                                                   view.error.classes.a,
                                                   view.error.hashes.a,
                                                   view.error.indices.a,
                                                   numWordsPerNode,
                                                   view.error.overflow));
  }

  /// @brief Sort error classes by hash.
  /// @tparam Worldview Non-owning driver / workspace view.
  /// @param view World view containing hashes, indices, and scratchpad.
  /// @param numNodes Number of error nodes.
  /// @return Temporary storage size reported by CUB, in bytes.
  template <typename Worldview>
  HOST static auto sortErrorClasses(Worldview &view, uint32_t numNodes)
      -> size_t {
    return sort(view.error.hashes.a,
                view.error.hashes.b,
                view.error.indices.a,
                view.error.indices.b,
                numNodes,
                view.scratchpad);
  }

  /// @brief Gather error probabilities into sort order.
  /// @tparam Worldview Non-owning driver / workspace view.
  /// @param view World view containing probabilities and sorted indices.
  /// @param numNodes Number of error nodes.
  template <typename Worldview>
  HOST static void permuteErrorProbabilities(Worldview view,
                                             uint32_t numNodes) {
    gather(view.error.probabilities.a,
           view.error.probabilities.b,
           view.error.indices.a,
           numNodes);
  }

  /// @brief Reduce equal-hash classes by XOR-merging probabilities.
  /// @tparam Worldview Non-owning driver / workspace view.
  /// @param view World view containing hashes, indices, and probabilities.
  /// @param numNodes Number of error nodes.
  /// @return Temporary storage size reported by CUB, in bytes.
  template <typename Worldview>
  HOST static auto reduceErrorClasses(Worldview view, uint32_t numNodes)
      -> size_t {
    return reduce(view.error.hashes.a,
                  view.error.hashes.b,
                  view.error.indices.a,
                  view.error.indices.b,
                  view.error.probabilities.b,
                  view.error.probabilities.a,
                  view.error.numClasses,
                  CUDAErrorClassReducer{},
                  numNodes,
                  view.scratchpad);
  }

  /// @brief Gather reduced error classes into contiguous output rows.
  /// @tparam Worldview Non-owning driver / workspace view.
  /// @param view World view containing classes and reduced indices.
  /// @param numClasses Number of unique error classes.
  /// @param maxClassSize Maximum packed class width (`W`).
  template <typename Worldview>
  HOST static void gatherFinalErrorClasses(Worldview view,
                                           uint32_t numClasses,
                                           uint32_t maxClassSize) {
    gather(view.error.classes.a,
           view.error.classes.b,
           view.error.indices.b,
           numClasses,
           maxClassSize);
  }

  /// @brief Pack and download the targets of a large reduced hypergraph.
  /// @return False if the caller should gather fixed-width rows instead.
  template <typename Worldview, typename Storage, typename TransferStorage>
  HOST static auto
  tryGatherPackedErrorClasses(Worldview view,
                              PackedClassWorkspace<Storage> &device,
                              PackedClassWorkspace<TransferStorage> &host,
                              uint32_t numDetectors) -> bool {
    const auto rows = view.error.indices.b;
    const auto classes = view.error.classes.a;
    if (rows.size < minPackedClasses || rows.size == UINT32_MAX) {
      return false;
    }

    // One extra count makes the last exclusive sum the total target count.
    const uint32_t offsetCount = rows.size + 1;
    device.offsets.resizeForOverwrite(offsetCount);
    host.offsets.resizeForOverwrite(offsetCount);
    monolithicTraversal(
        offsetCount,
        CUDAClassTargetCounter{classes, rows, device.offsets.getView()});

    exclusiveSum(device.offsets.getView(), view.scratchpad);
    device.offsets.copyTo(host.offsets);

    // The total cannot exceed the 32-bit size of the source matrix.
    const uint32_t numTargets = host.offsets[rows.size];
    device.targets.resizeForOverwrite(numTargets);
    host.targets.resizeForOverwrite(numTargets);
    if (numTargets != 0) {
      monolithicTraversal(
          rows.size,
          CUDAClassTargetPacker{classes,
                                rows,
                                device.offsets.getView(),
                                device.targets.getView(),
                                DemTargetEncoder{numDetectors}});
      device.targets.copyTo(host.targets);
    }
    return true;
  }
};

} // namespace gp

#endif // GREENPEAS_POLICIES_COMPUTE_CUDA_HPP
