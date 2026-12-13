/// Standard headers
#include <stdexcept>

/// Helper headers
#include "../../Helpers/Macros.hpp"

/// Project headers
#include "GreenPeas/QEC/ErrorAnalysis/Driver.hpp"

using namespace gp;

static void testHostDriverReusesCircuit() {
  const stim::Circuit circuit("M(0.125) 0\nDETECTOR rec[-1]");
  auto driver = HostDriver::fromStimCircuit(circuit);
  REQUIRE(driver.compileDetectorErrorModel() ==
          stim::DetectorErrorModel("error(0.125) D0"));

  const stim::Circuit replacement("M(0.25) 0\nDETECTOR rec[-1]");
  const stim::DetectorErrorModel expected("error(0.25) D0");
  REQUIRE(driver.compileDetectorErrorModel(replacement) == expected);
  REQUIRE(driver.compileDetectorErrorModel() == expected);
}

static void testHostDriverKeepsCircuitOnFailure() {
  auto driver = HostDriver::fromStimCircuit(
      stim::Circuit("M(0.125) 0\nDETECTOR rec[-1]"));
  const stim::Circuit nondeterministic("H 0\nM 0\nDETECTOR rec[-1]");

  bool threw = false;
  try {
    driver.compileDetectorErrorModel(nondeterministic);
  } catch (const std::invalid_argument &) {
    threw = true;
  }
  REQUIRE(threw);
  REQUIRE(driver.compileDetectorErrorModel() ==
          stim::DetectorErrorModel("error(0.125) D0"));
}

static void testHostDriverRejectsReducedLevels() {
  for (auto level : {CorrelationLevel::L0, CorrelationLevel::L1}) {
    bool threw = false;
    try {
      HostDriver::fromStimCircuit(stim::Circuit(), level);
    } catch (const std::invalid_argument &) {
      threw = true;
    }
    REQUIRE(threw);
  }
}

int main() {
  testHostDriverReusesCircuit();
  testHostDriverKeepsCircuitOnFailure();
  testHostDriverRejectsReducedLevels();
}
