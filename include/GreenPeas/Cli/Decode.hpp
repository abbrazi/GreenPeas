#ifndef GREENPEAS_CLI_DECODE_HPP
#define GREENPEAS_CLI_DECODE_HPP

/// Standard headers
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <future>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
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
#include "tesseract.h"
#include "utils.h"

namespace gp::cli {

using Shots = std::vector<stim::SparseShot>;

template <typename Driver>
struct DecodeRun {
  using Duration = std::chrono::microseconds;

  std::vector<Duration> times;
  size_t failures{};

  HOST explicit DecodeRun(const stim::Circuit &circuit)
      : driver(Driver::fromStimCircuit(circuit)),
        staticConfig(makeConfig(driver.compileDetectorErrorModel())) {}

  HOST void start(size_t n, MeasurementStrategy strategy) {
    adaptive = strategy == MeasurementStrategy::Adaptive;
    times.clear();
    times.reserve(n);
    failures = 0;
    adaptiveConfigs.clear();
  }

  HOST void prepareShot(stim::Circuit &&circuit) {
    if (adaptive) {
      adaptiveConfigs.push_back(
          makeConfig(driver.compileDetectorErrorModel(std::move(circuit))));
    }
  }

  HOST void decodeShots(const Shots &shots, size_t j) {
    if (adaptive && adaptiveConfigs.size() != shots.size()) {
      throw std::invalid_argument("Expected one model per adaptive shot.");
    }

    const size_t offset = times.size();
    times.resize(offset + shots.size());
    const size_t numThreads = std::min(shots.size(), std::max<size_t>(1, j));
    std::atomic<size_t> next{0};

    const auto worker = [&] {
      size_t failed = 0;
      std::optional<TesseractDecoder> decoder;
      if (!adaptive) {
        decoder.emplace(staticConfig);
      }
      for (size_t i; (i = next++) < shots.size();) {
        if (adaptive) {
          decoder.emplace(adaptiveConfigs[i]);
        }

        std::vector<int> prediction;
        times[offset + i] = timeOnce<Duration>(
            [&] { prediction = decoder->decode(shots[i].hits); });
        if (vector_to_u64_mask(prediction) != shots[i].obs_mask_as_u64()) {
          ++failed;
        }
      }
      return failed;
    };

    std::vector<std::future<size_t>> workers;
    workers.reserve(numThreads);
    for (size_t i = 0; i < numThreads; ++i) {
      workers.push_back(std::async(std::launch::async, worker));
    }
    for (auto &task : workers) {
      failures += task.get();
    }
    adaptiveConfigs.clear();
  }

  HOST auto result() const -> DecodeResult {
    return {failures, timingStats(times)};
  }

private:
  Driver driver;
  TesseractConfig staticConfig;
  bool adaptive{};
  std::vector<TesseractConfig> adaptiveConfigs;

  HOST static auto makeConfig(stim::DetectorErrorModel dem) -> TesseractConfig {
    TesseractConfig config{std::move(dem)};
    config.pqlimit = 200'000;
    config.det_beam = 15;
    config.beam_climbing = true;
    config.no_revisit_dets = true;
    config.merge_errors = false;
    config.det_orders = build_det_orders(config.dem, 16, DetOrder::DetIndex, 0);
    return config;
  }
};

HOST inline auto sample(const stim::Circuit &stimCircuit, size_t n) -> Shots {
  auto rng = stim::externally_seeded_rng();

  const auto [dets, obss] =
      stim::sample_batch_detection_events<64>(stimCircuit, n, rng);

  const auto obssT = obss.transposed();
  const auto detsT = dets.transposed();

  Shots shots(n);
  for (size_t k = 0; k < n; k++) {
    shots[k].obs_mask = obssT[k];
    auto row = detsT[k];
    row.for_each_set_bit([&](size_t d) { shots[k].hits.push_back(d); });
  }
  return shots;
}

struct ShotData {
  const stim::Circuit &circuit;
  Shots shots;

  HOST ShotData(const stim::Circuit &circuit, size_t n)
      : circuit(circuit), shots(sample(circuit, n)) {}

  HOST ShotData(const stim::Circuit &&, size_t) = delete;
};

template <typename Driver>
HOST auto decode(const ShotData &data, size_t j) -> DecodeResult {
  DecodeRun<Driver> run(data.circuit);
  run.start(data.shots.size(), MeasurementStrategy::Static);
  run.decodeShots(data.shots, j);
  return run.result();
}

template <template <CorrelationLevel> typename Driver>
HOST auto decodeSingle(const stim::Circuit &circuit0,
                       const stim::Circuit &circuit1,
                       size_t n,
                       size_t j) -> std::array<DecodeResult, 4> {
  const ShotData data0(circuit0, n);
  const ShotData data1(circuit1, n);
  return {decode<Driver<CorrelationLevel::L0>>(data0, j),
          decode<Driver<CorrelationLevel::L1>>(data1, j),
          decode<Driver<CorrelationLevel::L2>>(data1, j),
          decode<HostDriver>(data1, j)};
}

template <typename Driver>
struct MultiDecodeRuns {
  DecodeRun<Driver> gp0;
  DecodeRun<HostDriver> phe;

  HOST explicit MultiDecodeRuns(const CircuitPair &circuit0)
      : gp0(circuit0.circl), phe(circuit0.pheno) {}
};

template <typename Driver>
HOST auto decodeMulti(ConcatenatedSurfaceCode &code,
                      uint32_t d,
                      double errorRate,
                      MultiDecodeRuns<Driver> &runs,
                      MeasurementStrategy strategy,
                      size_t n,
                      size_t j) -> std::array<DecodeResult, 2> {
  runs.gp0.start(n, strategy);
  runs.phe.start(n, strategy);

  const size_t batchSize = std::max<size_t>(1, j);

  Shots shots0;
  shots0.reserve(std::min(batchSize, n));

  for (size_t offset = 0; offset < n; offset += batchSize) {
    const size_t count = std::min(batchSize, n - offset);
    shots0.clear();
    for (size_t i = 0; i < count; ++i) {
      auto [circuit0, shot0] = code.getMemory(d, errorRate, strategy, false);
      shots0.push_back(std::move(shot0));
      runs.gp0.prepareShot(std::move(circuit0.circl));
      runs.phe.prepareShot(std::move(circuit0.pheno));
    }
    runs.gp0.decodeShots(shots0, j);
    runs.phe.decodeShots(shots0, j);
  }

  return {runs.phe.result(), runs.gp0.result()};
}

template <template <CorrelationLevel> typename Driver>
HOST void benchSingleLevelDecode(const std::string &name,
                                 const stim::Circuit &circuit0,
                                 const stim::Circuit &circuit1,
                                 size_t n,
                                 size_t j,
                                 std::string_view filename) {
  const auto results = decodeSingle<Driver>(circuit0, circuit1, n, j);
  const auto &gp0 = results[0];
  const auto &gp1 = results[1];
  const auto &gp2 = results[2];
  const auto &ref = results[3];
  appendResultsCsvRow(filename, n, name, gp0, gp1, gp2, ref);
}

template <template <CorrelationLevel> typename Driver>
HOST void benchMultiLevelDecode(ConcatenatedSurfaceCode &code,
                                uint32_t d,
                                double errorRate,
                                size_t n,
                                size_t j,
                                std::string_view filename) {
  using enum MeasurementStrategy;

  const auto name = "csc" + std::to_string(d);

  const auto initial0 = code.getMemory(d, errorRate, Static, false).first;

  MultiDecodeRuns<Driver<CorrelationLevel::L0>> runs(initial0);

  constexpr std::array strategies{Static, Adaptive};
  for (const auto strategy : strategies) {
    const auto label = toString(strategy);
    log("Evaluating " + name + "/" + label);

    const auto results = decodeMulti(code, d, errorRate, runs, strategy, n, j);
    const auto &phe = results[0];
    const auto &gp0 = results[1];
    appendResultsCsvRow(filename, n, name, label, phe, gp0);
  }
}

} // namespace gp::cli

#endif // GREENPEAS_CLI_DECODE_HPP
