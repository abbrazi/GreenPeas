#ifndef GREENPEAS_CLI_COMPILE_HPP
#define GREENPEAS_CLI_COMPILE_HPP

/// Standard headers
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

/// Project headers
#include "GreenPeas/Cli/IO.hpp"
#include "GreenPeas/Common.hpp"
#include "GreenPeas/Perf/Timing.hpp"
#include "GreenPeas/QEC/Codes/ConcatenatedSurfaceCode.hpp"
#include "GreenPeas/QEC/ErrorAnalysis/Driver.hpp"
#include "GreenPeas/QEC/ErrorAnalysis/Mixer.hpp"

/// External headers
#include "stim.h"

namespace gp::cli {

template <typename Driver>
struct CompileRun {
  using Duration = std::chrono::microseconds;

  Driver driver;
  std::vector<Duration> times;

  HOST explicit CompileRun(const stim::Circuit &circuit)
      : driver(Driver::fromStimCircuit(circuit)) {
    (void)driver.compileDetectorErrorModel();
  }

  HOST void measureStatic(size_t n) {
    times.reserve(n);
    for (size_t i = 0; i < n; ++i) {
      measure();
    }
  }

  template <typename Circuit>
  HOST void measureAdaptive(Circuit &&circuit) {
    if constexpr (std::is_same_v<Driver, HostDriver>) {
      driver.circuit = std::forward<Circuit>(circuit);
    } else {
      driver.circuit.parseFromStimCircuit(circuit);
    }
    measure();
  }

  HOST auto finish(MeasurementStrategy strategy) -> TimingStats {
    if (strategy == MeasurementStrategy::Static) {
      dropTimingExtremes(times);
    }
    const auto stats = timingStats(times);
    times.clear();
    return stats;
  }

private:
  HOST void measure() {
    times.push_back(
        timeOnce<Duration>([&] { (void)driver.compileDetectorErrorModel(); }));
  }
};

template <typename Driver>
HOST auto compile(const stim::Circuit &circuit, size_t n) -> TimingStats {
  CompileRun<Driver> run(circuit);
  run.measureStatic(n);
  return run.finish(MeasurementStrategy::Static);
}

template <template <CorrelationLevel> typename Driver>
HOST auto compileSingle(const stim::Circuit &circuit0,
                        const stim::Circuit &circuit1,
                        size_t n) -> std::array<TimingStats, 4> {
  return {compile<Driver<CorrelationLevel::L0>>(circuit0, n),
          compile<Driver<CorrelationLevel::L1>>(circuit1, n),
          compile<Driver<CorrelationLevel::L2>>(circuit1, n),
          compile<HostDriver>(circuit1, n)};
}

template <template <CorrelationLevel> typename Driver>
struct MultiCompileRuns {
  CompileRun<Driver<CorrelationLevel::L0>> gp0;
  CompileRun<Driver<CorrelationLevel::L1>> gp1;
  CompileRun<Driver<CorrelationLevel::L2>> gp2;
  CompileRun<HostDriver> phe;
  CompileRun<HostDriver> ref;

  HOST MultiCompileRuns(const CircuitPair &circuit0,
                        const CircuitPair &circuit1)
      : gp0(circuit0.circl), gp1(circuit1.circl), gp2(circuit1.circl),
        phe(circuit0.pheno), ref(circuit1.circl) {}
};

template <template <CorrelationLevel> typename Driver>
HOST auto compileMulti(ConcatenatedSurfaceCode &code,
                       uint32_t d,
                       double errorRate,
                       MultiCompileRuns<Driver> &runs,
                       MeasurementStrategy strategy,
                       size_t n) -> std::array<TimingStats, 5> {
  if (strategy == MeasurementStrategy::Static) {
    runs.phe.measureStatic(n);
    runs.gp0.measureStatic(n);
    runs.gp1.measureStatic(n);
    runs.gp2.measureStatic(n);
    runs.ref.measureStatic(n);
  } else {
    for (size_t i = 0; i < n; ++i) {
      auto circuit0 = code.getMemory(d, errorRate, strategy, false).first;
      auto circuit1 = code.getMemory(d, errorRate, strategy).first;
      runs.phe.measureAdaptive(std::move(circuit0.pheno));
      runs.gp0.measureAdaptive(circuit0.circl);
      runs.gp1.measureAdaptive(circuit1.circl);
      runs.gp2.measureAdaptive(circuit1.circl);
      runs.ref.measureAdaptive(std::move(circuit1.circl));
    }
  }

  return {runs.phe.finish(strategy),
          runs.gp0.finish(strategy),
          runs.gp1.finish(strategy),
          runs.gp2.finish(strategy),
          runs.ref.finish(strategy)};
}

template <template <CorrelationLevel> typename Driver>
HOST void benchSingleLevelCompile(const std::string &name,
                                  const stim::Circuit &circuit0,
                                  const stim::Circuit &circuit1,
                                  size_t n,
                                  std::string_view filename) {
  const auto stats = compileSingle<Driver>(circuit0, circuit1, n);
  const auto &gp0 = stats[0];
  const auto &gp1 = stats[1];
  const auto &gp2 = stats[2];
  const auto &ref = stats[3];
  appendResultsCsvRow(filename, n, name, gp0, gp1, gp2, ref);
}

template <template <CorrelationLevel> typename Driver>
HOST void benchMultiLevelCompile(ConcatenatedSurfaceCode &code,
                                 uint32_t d,
                                 double errorRate,
                                 size_t n,
                                 std::string_view filename) {
  using enum MeasurementStrategy;

  const auto name = "csc" + std::to_string(d);

  const auto initial0 = code.getMemory(d, errorRate, Static, false).first;
  const auto initial1 = code.getMemory(d, errorRate, Static).first;

  MultiCompileRuns<Driver> runs(initial0, initial1);

  constexpr std::array strategies{Static, Adaptive};
  for (const auto strategy : strategies) {
    const auto label = toString(strategy);
    log("Evaluating " + name + "/" + label);

    const auto stats = compileMulti(code, d, errorRate, runs, strategy, n);
    const auto &phe = stats[0];
    const auto &gp0 = stats[1];
    const auto &gp1 = stats[2];
    const auto &gp2 = stats[3];
    const auto &ref = stats[4];
    appendResultsCsvRow(filename, n, name, label, phe, gp0, gp1, gp2, ref);
  }
}

} // namespace gp::cli

#endif // GREENPEAS_CLI_COMPILE_HPP
