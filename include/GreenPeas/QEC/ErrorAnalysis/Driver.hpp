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

/// @brief Compile a detector error model with Stim.
HOST inline auto compileWithStim(const stim::Circuit &stimCircuit)
    -> stim::DetectorErrorModel {
  return stim::ErrorAnalyzer::circuit_to_detector_error_model(
      stimCircuit,
      false, // decompose_errors
      false, // fold_loops
      false, // allow_gauge_detectors
      0.0,   // approximate_disjoint_errors_threshold
      false, // ignore_decomposition_failures
      true); // block_decomposition_from_introducing_remnant_edges
}

/// @brief CPU compiler using the same Stim settings as the CLI reference.
struct HostDriver {
  /// @brief Snapshot of the circuit used by the no-argument overload.
  stim::Circuit circuit;

  /// @brief Create a Stim driver for the full correlation model (L2).
  HOST static auto
  fromStimCircuit(const stim::Circuit &circuit,
                  CorrelationLevel level = CorrelationLevel::L2) -> HostDriver {
    if (level != CorrelationLevel::L2) {
      throw std::invalid_argument("The Stim host backend supports only L2. L0 "
                                  "and L1 require a GPU backend.");
    }
    return HostDriver{circuit};
  }

  /// @brief Compile the most recently stored circuit.
  HOST auto compileDetectorErrorModel() const -> stim::DetectorErrorModel {
    return compileWithStim(circuit);
  }

  /// @brief Replace the stored circuit only after compilation succeeds.
  HOST auto compileDetectorErrorModel(stim::Circuit input)
      -> stim::DetectorErrorModel {
    auto dem = compileWithStim(input);
    circuit = std::move(input);
    return dem;
  }
};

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

/// @brief GPU driver for the GreenPeas error-analysis pipeline.
/// @tparam Storage Device storage and associated host transfer policy.
/// @tparam Compute GPU compute policy, e.g. `CUDACompute`.
/// @tparam Layout Layout policy.
/// @tparam Level Correlation level.
/// @tparam W Maximum packed class width.
template <typename Storage,
          typename Compute,
          typename Layout,
          CorrelationLevel Level,
          size_t W = 32>
struct GPUDriver {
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

  /// @brief Device staging buffers for variable-width class output.
  PackedClassWorkspace<Storage> packedClasses;

  /// @brief Shared temporary storage for sorting, reduction and packing.
  Scratchpad<Storage> scratchpad;

  /// @brief Construct a driver around an existing SM circuit.
  /// @param circuit Parsed syndrome-measurement circuit (moved).
  HOST explicit GPUDriver(ParsedCircuit circuit)
      : circuit(std::move(circuit)), graph(this->circuit.parameters.numNodes()),
        sense(this->circuit.parameters.numNodes(),
              this->circuit.parameters.numMeasurements,
              this->circuit.parameters.numWordsPerNode()),
        error(this->circuit.parameters.numNodes()), scratchpad(0) {
    scratchpad.resizeForOverwrite(getScratchpadSize());
  }

  /// @brief Copy a parsed circuit into the driver's host transfer storage.
  template <typename OtherStorage>
  requires(!std::is_same_v<OtherStorage, TransferStorage>) HOST
      explicit GPUDriver(const Circuit<Layout, Level, OtherStorage> &source)
      : GPUDriver(ParsedCircuit(source.parameters)) {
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

  /// @brief Query the shared scratch size for the current workspace.
  /// @return Maximum compute scratch size in bytes.
  HOST auto getScratchpadSize() -> uint32_t {
    if (error.hashes.a.size == 0) {
      return 0;
    }

    return Compute::getScratchpadSize(getView(), error.hashes.a.size);
  }

  /// @brief Clear sensitivity and error workspaces for reuse.
  HOST void reset() {
    sense.clear();
    error.clear();
  }

  /// @brief Resize compute buffers to match @p parameters.
  /// @param parameters Circuit parameters driving buffer sizes.
  HOST void fitto(CircuitParameters<Level> parameters) {
    graph.fitto(parameters.numNodes());
    sense.fitto(parameters.numNodes(),
                parameters.numMeasurements,
                parameters.numWordsPerNode());
    error.fitto(parameters.numNodes());
    scratchpad.fitto(getScratchpadSize());
  }

  /// @brief Build reduced error classes and copy them to the host.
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
    Compute::sortErrorClasses(world, nNodes);
    Compute::permuteErrorProbabilities(world, nNodes);
    Compute::reduceErrorClasses(world, nNodes);

    // Sorting can swap the index buffers. Keep the post-sort view.
    gatherReducedClasses(world);
  }

  /// @brief Gather the reduced rows and copy only those rows to the host.
  /// @param world Compute buffers after sorting and reduction.
  HOST void gatherReducedClasses(DriverView<Layout> &world) {
    ErrorClassSummary summary;
    error.summary.copyTo(summary);
    if (summary.overflow) {
      throw std::overflow_error("Error class exceeds " + std::to_string(W) +
                                " targets.");
    }
    const uint32_t numClasses = summary.numClasses;
    model.reset(numClasses);
    if (numClasses == 0) {
      return;
    }

    // Only the first numClasses indices identify reduced rows.
    world.error.indices.b.size = numClasses;
    const uint32_t numDetectors = circuit.parameters.numDetectors;
    if (!Compute::tryGatherPackedErrorClasses(
            world, packedClasses, model.packed, numDetectors)) {
      model.prepareDenseClasses();

      // The reduced row count is also the column-major output stride.
      world.error.classes.b.dimensions = model.classes.dimensions;
      Compute::gatherFinalErrorClasses(world, numClasses, W);
      Storage::copyTo(model.classes.data,
                      world.error.classes.b.data,
                      model.classes.dimensions.size(),
                      HostStorage{});
    }
    Storage::copyTo(model.probabilities.data,
                    world.error.probabilities.a.data,
                    numClasses,
                    TransferStorage{});
  }

  /// @brief Compile `circuit` into the reduced detector-error hypergraph.
  HOST void compile() {
    if (circuit.parameters.numMeasurements == 0 ||
        circuit.parameters.numWordsPerNode() == 0) {
      model.reset(0);
      return;
    }

    // 0. Resize compute buffers to match circuit parameters
    fitto(circuit.parameters);

    // 1. Clear only the buffers that are not fully overwritten
    sense.matrix.clear();
    error.summary.clear();

    // 2. Copy graph
    graph.copyFrom(circuit.stepg.graph);

    // 3. Copy initial probabilities
    error.probabilities.a.copyFrom(circuit.stepg.probs);

    // 4. Copy sensitivity map
    sense.map.copyFrom(circuit.sensitivityMap);

    // 5. Delegate core workload to `Compute`
    runComputePipeline(circuit.parameters);
  }

  /// @brief Export the most recently compiled hypergraph to Stim.
  HOST auto getDetectorErrorModel() const -> stim::DetectorErrorModel {
    return model.toDetectorErrorModel(circuit.parameters.numDetectors);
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
  HOST static auto fromStimCircuit(const stim::Circuit &stimCircuit)
      -> GPUDriver {
    return GPUDriver(ParsedCircuit::fromStimCircuit(stimCircuit));
  }
};

/// @brief Preserve the original C++ name for existing GPU clients.
template <typename Storage,
          typename Compute,
          typename Layout,
          CorrelationLevel Level,
          size_t W = 32>
using Driver = GPUDriver<Storage, Compute, Layout, Level, W>;

} // namespace gp

#endif // GREENPEAS_QEC_ERRORANALYSIS_DRIVER_HPP
