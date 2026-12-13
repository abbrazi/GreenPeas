#ifndef GREENPEAS_QEC_ERRORANALYSIS_DRIVER_HPP
#define GREENPEAS_QEC_ERRORANALYSIS_DRIVER_HPP

/// Standard headers
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

/// Project headers
#include "GreenPeas/Core/Graph.hpp"
#include "GreenPeas/QEC/ErrorAnalysis/Circuit.hpp"
#include "GreenPeas/QEC/ErrorAnalysis/Workspace.hpp"

namespace gp {

/// @brief Non-owning view of driver graph, sense, error, and scratch buffers.
/// @tparam Layout Layout policy.
template <typename Layout>
struct DriverView {
  /// @brief STEPG adjacency view used by compute kernels.
  GraphView graph;

  /// @brief Sensitivity workspace view.
  SensitivityWorkspaceView<Layout> sense;

  /// @brief Error-class workspace view.
  ErrorWorkspaceView<Layout> error;

  /// @brief Compute scratchpad view.
  ScratchpadView scratchpad;
};

/// @brief Error-analysis driver that compiles a Stim circuit to a DEM.
/// @tparam Storage Compute storage and associated host transfer policy.
/// @tparam Compute Compute policy (e.g. `CUDACompute`, `HostCompute`).
/// @tparam Layout Layout policy.
/// @tparam Level Correlation level.
/// @tparam W Maximum packed class width.
template <typename Storage,
          typename Compute,
          typename Layout,
          CorrelationLevel Level,
          size_t W = 32>
struct Driver {
  using TransferStorage = typename Storage::TransferStorage;
  using ParsedCircuit = Circuit<Layout, Level, TransferStorage>;

  /// @brief Parsed syndrome-measurement circuit.
  ParsedCircuit circuit;

  /// @brief Working copy of the STEPG adjacency.
  Graph<Storage> graph;

  /// @brief Sensitivity map and dense matrix workspace.
  SensitivityWorkspace<Storage, Layout> sense;

  /// @brief Error-class hashing and reduction workspace.
  ErrorWorkspace<Storage, Layout, W> error;

  /// @brief Host-side reduced detector-error hypergraph.
  HypergraphWorkspace<Layout, W, TransferStorage> model;

  /// @brief CUB temporary storage size for radix sort.
  size_t sortBytes{};

  /// @brief CUB temporary storage size for reduce-by-key.
  size_t reduceBytes{};

  /// @brief Scratch buffer sized for sort/reduce.
  Scratchpad<Storage> scratchpad;

  /// @brief Construct a driver around an existing SM circuit.
  /// @param circuit Parsed syndrome-measurement circuit (moved).
  HOST explicit Driver(ParsedCircuit circuit)
      : circuit(std::move(circuit)), graph(this->circuit.parameters.numNodes()),
        sense(this->circuit.parameters.numNodes(),
              this->circuit.parameters.numMeasurements,
              this->circuit.parameters.numWordsPerNode()),
        error(this->circuit.parameters.numNodes()),
        model(this->circuit.parameters.numNodes()), scratchpad(0) {
    scratchpad = Scratchpad<Storage>(getScratchpadSize());
  }

  /// @brief Copy a parsed circuit into the driver's host transfer storage.
  template <typename OtherStorage>
  requires(!std::is_same_v<OtherStorage, TransferStorage>) HOST
      explicit Driver(const Circuit<Layout, Level, OtherStorage> &source)
      : Driver(ParsedCircuit(source.parameters)) {
    circuit.stepg.graph.copyFrom(source.stepg.graph);
    circuit.stepg.probs.copyFrom(source.stepg.probs);
    circuit.sensitivityMap.copyFrom(source.sensitivityMap);
    circuit.counters = source.counters;
  }

  /// @brief Get a non-owning view of this driver's buffers.
  /// @return DriverView sharing this driver's storage.
  HOST auto getView() -> DriverView<Layout> {
    return {graph.getView(),
            sense.getView(),
            error.getView(),
            scratchpad.getView()};
  }

  /// @brief Query and cache CUB scratch sizes; return max bytes needed.
  /// @return `max(sortBytes, reduceBytes)`.
  HOST auto getScratchpadSize() -> uint32_t {
    if (error.hashes.a.size == 0) {
      return 0;
    }

    auto view = getView();

    return Compute::getScratchpadSize(
        view, error.hashes.a.size, sortBytes, reduceBytes);
  }

  /// @brief Clear sensitivity and error workspaces for reuse.
  HOST void reset() {
    sense.clear();
    error.clear();
  }

  /// @brief Resize all buffers to match @p parameters.
  /// @param parameters Circuit parameters driving buffer sizes.
  HOST void fitto(CircuitParameters<Level> parameters) {
    graph.fitto(parameters.numNodes());
    sense.fitto(parameters.numNodes(),
                parameters.numMeasurements,
                parameters.numWordsPerNode());
    error.fitto(parameters.numNodes());
    model.fitto(parameters.numNodes());
    scratchpad.fitto(getScratchpadSize());
  }

  /// @brief Run the compute pipeline that builds reduced error classes.
  /// @param parameters Circuit parameters for the current compile.
  HOST void runComputePipeline(CircuitParameters<Level> parameters) {
    auto world = getView();

    const uint32_t nLayers = parameters.numLayers;
    const uint32_t nMeasurements = parameters.numMeasurements;
    const uint32_t nNodesPerLayer = parameters.numNodesPerLayer();
    const uint32_t nNodes = parameters.numNodes();
    const uint32_t nWordsPerNode = parameters.numWordsPerNode();

    Compute::scatterInitialSensitivities(world, nMeasurements, nWordsPerNode);
    Compute::genSensitivities(world, nLayers, nNodesPerLayer, nWordsPerNode);
    Compute::template genErrorClasses<W>(world, nNodes, nWordsPerNode);
    Compute::sortErrorClasses(world, nNodes, sortBytes);
    Compute::permuteErrorProbabilities(world, nNodes);
    Compute::reduceErrorClasses(world, nNodes, reduceBytes);

    ErrorClassSummary summary;
    error.summary.copyTo(summary);
    if (summary.overflow) {
      throw std::overflow_error("Error class exceeds " + std::to_string(W) +
                                " targets.");
    }
    model.numClasses = summary.numClasses;

    Compute::gatherFinalErrorClasses(world, model.numClasses, W);
  }

  /// @brief Compile `circuit` into the reduced detector-error hypergraph.
  HOST void compile() {
    if (circuit.parameters.numMeasurements == 0 ||
        circuit.parameters.numWordsPerNode() == 0) {
      model.numClasses = 0;
      return;
    }

    // 0. Reset persistent state
    reset();

    // 1. Resize all buffers to match circuit parameters
    fitto(circuit.parameters);

    // 2. Copy graph
    graph.copyFrom(circuit.stepg.graph);

    // 3. Copy initial probabilities
    error.probabilities.a.copyFrom(circuit.stepg.probs);

    // 4. Copy sensitivity map
    sense.map.copyFrom(circuit.sensitivityMap);

    // 5. Delegate core workload to `Compute`
    runComputePipeline(circuit.parameters);

    // 6. Copy final error classes
    error.classes.b.copyTo(model.classes);

    // 7. Copy final error probabilities
    error.probabilities.a.copyTo(model.probabilities);
  }

  /// @brief Build a Stim detector error model from the compiled hypergraph.
  /// @return Stim `DetectorErrorModel` with one error per reduced class.
  HOST auto getDetectorErrorModel() -> stim::DetectorErrorModel {
    const uint32_t numDetectors = circuit.parameters.numDetectors;

    stim::DetectorErrorModel dem;
    dem.instructions.reserve(model.numClasses);

    stim::DemTarget targets[W];
    for (uint32_t row = 0; row < model.numClasses; ++row) {
      const double p = model.probabilities[row];
      uint32_t nTargets = 0;
      for (uint32_t col = 0; col < W; ++col) {
        const uint32_t d = model.classes(row, col);
        if (d == UINT32_MAX) {
          break; // remaining slots are padding
        }
        targets[nTargets++] =
            d >= numDetectors ? stim::DemTarget::observable_id(d - numDetectors)
                              : stim::DemTarget::relative_detector_id(d);
      }
      if (nTargets != 0) {
        dem.append_error_instruction(
            p,
            stim::SpanRef<const stim::DemTarget>{targets, targets + nTargets},
            "");
      }
    }

    return dem;
  }

  /// @brief Parse @p stimCircuit, compile, and return its DEM.
  /// @param stimCircuit Input Stim circuit.
  /// @return Compiled Stim `DetectorErrorModel`.
  HOST auto compileDetectorErrorModel(const stim::Circuit &stimCircuit)
      -> stim::DetectorErrorModel {
    circuit.parseFromStimCircuit(stimCircuit);
    compile();
    return getDetectorErrorModel();
  }

  /// @brief Compile the currently parsed circuit and return its DEM.
  /// @return Compiled Stim `DetectorErrorModel`.
  HOST auto compileDetectorErrorModel() -> stim::DetectorErrorModel {
    compile();
    return getDetectorErrorModel();
  }

  /// @brief Construct a driver by parsing @p stimCircuit.
  /// @param stimCircuit Input Stim circuit.
  /// @return Driver owning the parsed SM circuit and workspaces.
  HOST static auto fromStimCircuit(const stim::Circuit &stimCircuit) -> Driver {
    return Driver(ParsedCircuit::fromStimCircuit(stimCircuit));
  }
};

} // namespace gp

#endif // GREENPEAS_QEC_ERRORANALYSIS_DRIVER_HPP
