#ifndef GREENPEAS_POLICIES_COMPUTE_HOST_HPP
#define GREENPEAS_POLICIES_COMPUTE_HOST_HPP

/// Project headers
#include "GreenPeas/Common.hpp"
#include "GreenPeas/Policies/Compute/HostHandlers.hpp"
#include "GreenPeas/QEC/ErrorAnalysis/Workspace.hpp"

namespace gp {

struct HostCompute {
  template <typename Worldview>
  HOST static auto getScratchpadSize(Worldview view, uint32_t numNodes)
      -> uint32_t {
    (void)view;
    (void)numNodes;
    return 0;
  }

  template <typename Worldview>
  HOST static void scatterInitialSensitivities(Worldview view,
                                               uint32_t numMeasurements,
                                               uint32_t numWordsPerNode) {
    (void)view;
    (void)numMeasurements;
    (void)numWordsPerNode;
  }

  template <typename Worldview>
  HOST static void genSensitivities(Worldview view,
                                    uint32_t numLayers,
                                    uint32_t numNodesPerLayer,
                                    uint32_t numWordsPerNode) {
    (void)view;
    (void)numLayers;
    (void)numNodesPerLayer;
    (void)numWordsPerNode;
  }

  template <size_t W = 32, typename Worldview>
  HOST static void
  genErrorClasses(Worldview view, uint32_t numNodes, uint32_t numWordsPerNode) {
    (void)view;
    (void)numNodes;
    (void)numWordsPerNode;
  }

  template <typename Worldview>
  HOST static void sortErrorClasses(Worldview &view, uint32_t numNodes) {
    (void)view;
    (void)numNodes;
  }

  template <typename Worldview>
  HOST static void permuteErrorProbabilities(Worldview view,
                                             uint32_t numNodes) {
    (void)view;
    (void)numNodes;
  }

  template <typename Worldview>
  HOST static void reduceErrorClasses(Worldview view, uint32_t numNodes) {
    (void)view;
    (void)numNodes;
  }

  template <typename Worldview>
  HOST static void gatherFinalErrorClasses(Worldview view,
                                           uint32_t numClasses,
                                           uint32_t maxClassSize) {
    (void)view;
    (void)numClasses;
    (void)maxClassSize;
  }

  /// @brief The host policy uses fixed-width rows.
  template <typename Worldview, typename Storage, typename TransferStorage>
  HOST static auto
  tryGatherPackedErrorClasses(Worldview,
                              PackedClassWorkspace<Storage> &,
                              PackedClassWorkspace<TransferStorage> &,
                              uint32_t) -> bool {
    return false;
  }
};

} // namespace gp

#endif // GREENPEAS_POLICIES_COMPUTE_HOST_HPP
