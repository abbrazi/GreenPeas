/// Standard headers
#include <cstdint>
#include <limits>
#include <stdexcept>

/// Helper headers
#include "../../Helpers/Macros.hpp"

/// Project headers
#include "GreenPeas/Policies/Data/Layout.hpp"
#include "GreenPeas/QEC/ErrorAnalysis/Workspace.hpp"

using namespace gp;

constexpr uint32_t numDetectors = 2;

template <typename Layout>
static auto makeDenseWorkspace() -> HypergraphWorkspace<Layout, 2> {
  HypergraphWorkspace<Layout, 2> model;
  model.reset(3);
  model.probabilities[0] = 0.125;
  model.probabilities[1] = 0.25;
  model.probabilities[2] = 0.5;

  // Leave the middle class empty.
  model.classes.set();
  model.classes(0, 0) = 1;
  model.classes(0, 1) = 2;
  model.classes(2, 0) = 0;
  return model;
}

template <typename Layout>
static void testEmptyExport() {
  HypergraphWorkspace<Layout, 2> model;
  REQUIRE(model.toDetectorErrorModel(numDetectors).instructions.empty());

  model = makeDenseWorkspace<Layout>();
  model.reset(0);
  REQUIRE(model.toDetectorErrorModel(numDetectors).instructions.empty());
}

template <typename Layout>
static void testExportSkipsEmptyClasses() {
  const auto model = makeDenseWorkspace<Layout>();
  const stim::DetectorErrorModel expected("error(0.125) D1 L0\nerror(0.5) D0");
  REQUIRE(model.toDetectorErrorModel(numDetectors) == expected);
}

template <typename Layout>
static void testExportRejectsInvalidProbability() {
  auto model = makeDenseWorkspace<Layout>();
  model.probabilities[0] = std::numeric_limits<double>::quiet_NaN();

  bool threw = false;
  try {
    model.toDetectorErrorModel(numDetectors);
  } catch (const std::invalid_argument &) {
    threw = true;
  }
  REQUIRE(threw);
}

template <typename Layout>
static void testResetReusesStorage() {
  auto model = makeDenseWorkspace<Layout>();
  const auto *data = model.classes.data;
  model.reset(1);
  REQUIRE(model.classes.data == data);
  REQUIRE(model.classes.dimensions.numRows == 1);

  model.probabilities[0] = 0.25;
  model.classes(0, 0) = 0;
  model.classes(0, 1) = 3;
  REQUIRE(model.toDetectorErrorModel(numDetectors) ==
          stim::DetectorErrorModel("error(0.25) D0 L1"));
}

template <typename Layout>
static void testExportOwnsData() {
  stim::DetectorErrorModel dem;
  {
    auto model = makeDenseWorkspace<Layout>();
    dem = model.toDetectorErrorModel(numDetectors);
    model.probabilities.clear();
    model.classes.clear();
  }
  REQUIRE(dem == stim::DetectorErrorModel("error(0.125) D1 L0\nerror(0.5) D0"));
}

template <typename Layout>
static void runWorkspaceTests() {
  testEmptyExport<Layout>();
  testExportSkipsEmptyClasses<Layout>();
  testExportRejectsInvalidProbability<Layout>();
  testResetReusesStorage<Layout>();
  testExportOwnsData<Layout>();
}

int main() {
  runWorkspaceTests<RowMajorLayout>();
  runWorkspaceTests<ColMajorLayout>();
}
