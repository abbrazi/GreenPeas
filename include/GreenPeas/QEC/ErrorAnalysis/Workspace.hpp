#ifndef GREENPEAS_QEC_ERRORANALYSIS_WORKSPACE_HPP
#define GREENPEAS_QEC_ERRORANALYSIS_WORKSPACE_HPP

/// Standard headers
#include <span>
#include <stdexcept>
#include <string>

/// Project headers
#include "GreenPeas/Core/DoubleBuffer.hpp"
#include "GreenPeas/Core/Matrix.hpp"
#include "GreenPeas/Core/Scalar.hpp"
#include "GreenPeas/Core/Vector.hpp"
#include "GreenPeas/Policies/Storage/Host.hpp"
#include "GreenPeas/QEC/ErrorAnalysis/Circuit.hpp"

namespace gp {

/// @brief CUB / compute scratch buffer.
/// @tparam Storage Storage policy for allocation/copy.
template <typename Storage>
using Scratchpad = Vector<uint32_t, uint8_t, Storage>;

/// @brief Non-owning view of a compute scratch buffer.
using ScratchpadView = VectorView<uint32_t, uint8_t>;

/// @brief Non-owning view of sensitivity map and dense matrix buffers.
/// @tparam Layout Layout policy.
template <typename Layout>
struct SensitivityWorkspaceView {
  /// @brief Compressed sensitivity map view.
  CircuitSensitivityMapView<Layout> map;

  /// @brief Dense sensitivity matrix view.
  CircuitSensitivityMatrixView<Layout> matrix;
};

/// @brief Owning sensitivity map and dense matrix buffers.
/// @tparam Storage Storage policy for allocation/copy.
/// @tparam Layout Layout policy.
template <typename Storage, typename Layout>
struct SensitivityWorkspace {
  /// @brief Compressed sensitivity map.
  CircuitSensitivityMap<Storage, Layout> map;

  /// @brief Dense sensitivity matrix.
  CircuitSensitivityMatrix<Storage, Layout> matrix;

  /// @brief Construct from unpacked sizes.
  /// @param numNodes Number of error nodes (matrix rows).
  /// @param numMeasurements Number of measurements (map rows).
  /// @param numWordsPerNode Number of 64-bit sensitivity words per node.
  HOST SensitivityWorkspace(uint32_t numNodes,
                            uint32_t numMeasurements,
                            uint32_t numWordsPerNode)
      : map(numMeasurements, numWordsPerNode),
        matrix(numNodes, numWordsPerNode) {}

  /// @brief Fit new unpacked sizes.
  /// @param numNodes New number of error nodes (matrix rows).
  /// @param numMeasurements New number of measurements (map rows).
  /// @param numWordsPerNode New number of 64-bit sensitivity words per node.
  HOST void
  fitto(uint32_t numNodes, uint32_t numMeasurements, uint32_t numWordsPerNode) {
    map.fitto(numMeasurements, numWordsPerNode);
    matrix.fitto(numNodes, numWordsPerNode);
  }

  /// @brief Clear map and matrix contents.
  HOST void clear() {
    map.clear();
    matrix.clear();
  }

  /// @brief Get a non-owning view of this workspace.
  /// @return SensitivityWorkspaceView sharing this workspace's storage.
  HOST auto getView() -> SensitivityWorkspaceView<Layout> {
    return {map.getView(), matrix.getView()};
  }
};

/// @brief Return the class count and width check in one device transfer.
struct ErrorClassSummary {
  uint32_t numClasses;
  uint32_t overflow;
};

/// @brief Non-owning view of error-class hashing and reduction buffers.
/// @tparam Layout Layout policy for class matrices.
template <typename Layout>
struct ErrorWorkspaceView {
  /// @brief Double-buffered per-node class hashes.
  DoubleBufferView<VectorView<uint32_t, uint64_t>> hashes;

  /// @brief Double-buffered per-node identity / permute indices.
  DoubleBufferView<VectorView<uint32_t, uint32_t>> indices;

  /// @brief Double-buffered packed error-class matrices.
  DoubleBufferView<MatrixView<uint32_t, uint32_t, Layout>> classes;

  /// @brief Double-buffered per-node / per-class probabilities.
  DoubleBufferView<VectorView<uint32_t, double>> probabilities;

  /// @brief Number of unique error classes after reduction.
  ScalarView<uint32_t> numClasses;

  /// @brief Set when any sensitivity has more than W targets.
  ScalarView<uint32_t> overflow;
};

/// @brief Owning error-class hashing and reduction buffers.
/// @tparam Storage Storage policy for allocation/copy.
/// @tparam Layout Layout policy for class matrices.
/// @tparam W Maximum packed class width.
template <typename Storage, typename Layout, size_t W = 32>
struct ErrorWorkspace {
  static_assert(W > 0 && W <= UINT32_MAX);

  /// @brief Double-buffered per-node class hashes.
  DoubleBuffer<Vector<uint32_t, uint64_t, Storage>> hashes;

  /// @brief Double-buffered per-node identity / permute indices.
  DoubleBuffer<Vector<uint32_t, uint32_t, Storage>> indices;

  /// @brief Double-buffered packed error-class matrices.
  DoubleBuffer<Matrix<uint32_t, uint32_t, Storage, Layout>> classes;

  /// @brief Double-buffered per-node / per-class probabilities.
  DoubleBuffer<Vector<uint32_t, double, Storage>> probabilities;

  /// @brief Class count and overflow flag produced by the compute pipeline.
  Scalar<ErrorClassSummary, Storage> summary;

  /// @brief Construct buffers sized for @p numNodes error nodes.
  /// @param numNodes Number of error nodes.
  HOST explicit ErrorWorkspace(uint32_t numNodes)
      : hashes(numNodes), indices(numNodes), classes(numNodes, W),
        probabilities(numNodes) {}

  /// @brief Fit buffers to @p numNodes error nodes.
  /// @param numNodes New number of error nodes.
  HOST void fitto(uint32_t numNodes) {
    hashes.fitto(numNodes);
    indices.fitto(numNodes);
    classes.fitto(numNodes, W);
    probabilities.fitto(numNodes);
  }

  /// @brief Clear hashes, indices, classes, probabilities, and class count.
  HOST void clear() {
    hashes.clear();
    indices.clear();
    classes.clear();
    probabilities.clear();
    summary.clear();
  }

  /// @brief Get a non-owning view of this workspace.
  /// @return ErrorWorkspaceView sharing this workspace's storage.
  HOST auto getView() -> ErrorWorkspaceView<Layout> {
    return {hashes.getView(),
            indices.getView(),
            classes.getView(),
            probabilities.getView(),
            {&summary.data->numClasses},
            {&summary.data->overflow}};
  }
};

/// @brief Encode a detector or observable index as a Stim DEM target.
struct DemTargetEncoder {
  uint32_t numDetectors;
  // Read the observable flag once per export.
  uint64_t observableFlag = stim::DemTarget::observable_id(0).data;

  HOST FORCE_INLINE auto operator()(uint32_t index) const -> stim::DemTarget {
    return {index < numDetectors ? uint64_t{index}
                                 : observableFlag | (index - numDetectors)};
  }
};

/// @brief Host-side reduced detector-error hypergraph buffers.
/// @tparam Layout Layout policy for the class matrix.
/// @tparam W Maximum packed class width.
/// @tparam TransferStorage Host storage for the transferred probabilities.
template <typename Layout,
          size_t W = 32,
          typename TransferStorage = HostStorage>
struct HypergraphWorkspace {
  /// @brief Packed detector/observable indices per error class.
  Matrix<uint32_t, uint32_t, HostStorage, Layout> classes{0, W};

  /// @brief Probability of each error class.
  Vector<uint32_t, double, TransferStorage> probabilities{0};

  /// @brief Number of unique error classes.
  uint32_t numClasses{};

  /// @brief Size the host buffers for the reduced classes, reusing capacity.
  HOST void reset(uint32_t count) {
    if (count > classes.maxDimensions.numRows) {
      classes = decltype(classes)(count, W);
    } else {
      classes.fitto(count, W);
    }
    probabilities.resizeForOverwrite(count);
    numClasses = count;
  }

  /// @brief Build a Stim detector error model from the compiled hypergraph.
  /// @param numDetectors First observable index in a dense class.
  HOST auto toDetectorErrorModel(uint32_t numDetectors) const
      -> stim::DetectorErrorModel {
    stim::DetectorErrorModel dem;
    if (numClasses == 0) {
      return dem;
    }

    // Instructions reference the DEM's own buffers after the driver is reused.
    dem.instructions.reserve(numClasses);
    const auto args = dem.arg_buf.take_copy(
        std::span<const double>{probabilities.data, numClasses});

    const DemTargetEncoder encode{numDetectors};
    dem.target_buf.ensure_available(numClasses * W);
    for (uint32_t row = 0; row < numClasses; ++row) {
      for (uint32_t col = 0; col < W; ++col) {
        const uint32_t d = classes(row, col);
        if (d == UINT32_MAX) {
          break; // remaining slots are padding
        }
        dem.target_buf.append_tail(encode(d));
      }
      const auto targets = dem.target_buf.commit_tail();
      if (targets.empty()) {
        continue;
      }

      // Targets are always detectors or observables. Validate the probability.
      const double &p = args[row];
      if (!(p >= 0 && p <= 1)) {
        throw std::invalid_argument("Invalid error probability: " +
                                    std::to_string(p));
      }
      dem.instructions.push_back(
          {&p, targets, {}, stim::DemInstructionType::DEM_ERROR});
    }

    return dem;
  }
};

} // namespace gp

#endif // GREENPEAS_QEC_ERRORANALYSIS_WORKSPACE_HPP
