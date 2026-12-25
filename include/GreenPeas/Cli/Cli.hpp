#ifndef GREENPEAS_CLI_CLI_HPP
#define GREENPEAS_CLI_CLI_HPP

/// Standard headers
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

/// Project headers
#include "GreenPeas/Cli/Compile.hpp"
#include "GreenPeas/Cli/Decode.hpp"
#include "GreenPeas/Cli/IO.hpp"
#include "GreenPeas/Common.hpp"
#include "GreenPeas/QEC/Codes/Code.hpp"
#include "GreenPeas/QEC/Codes/ConcatenatedSurfaceCode.hpp"
#include "GreenPeas/QEC/ErrorAnalysis/Driver.hpp"
#include "GreenPeas/QEC/ErrorAnalysis/Mixer.hpp"

namespace gp {

/// @brief Command-line entry points for GreenPeas artifact evaluation.
template <typename Storage, typename Compute, typename Layout>
struct Cli {
  template <CorrelationLevel Level>
  using Driver = GPUDriver<Storage, Compute, Layout, Level>;

  static constexpr double errorRate = 0.001;

  CodeType codeType = CodeType::Surface;
  std::vector<uint32_t> distances;

  /// @brief Generate compilation results for single-level codes (Fig. 3(a)).
  HOST auto singleLevelCompile(size_t n) const -> int {
    log("Generating compilation results for single-level codes");
    log("Running n = " + std::to_string(n) + " shots");

    const std::string base = "single_level_compile_";
    const auto filename = base + toString(codeType) + ".csv";
    writeResultsCsvHeader(filename,
                          "n,code,"
                          "gp0_tavg,gp0_tstd,"
                          "gp1_tavg,gp1_tstd,"
                          "gp2_tavg,gp2_tstd,"
                          "ref_tavg,ref_tstd");

    forEachSingleLevelCode(cli::benchSingleLevelCompile<Driver>, n, filename);

    log("Wrote " + csvPath(filename).string());
    return 0;
  }

  /// @brief Generate decoding results for single-level codes (Fig. 3(b/c)).
  HOST auto singleLevelDecode(size_t n, size_t j) const -> int {
    log("Generating decoding results for single-level codes");
    log("Running n = " + std::to_string(n) + " shots");
    log("Using j = " + std::to_string(j) + " threads");

    const std::string base = "single_level_decode_";
    const auto filename = base + toString(codeType) + ".csv";
    writeResultsCsvHeader(filename,
                          "n,code,"
                          "gp0_fails,gp0_tavg,gp0_tstd,"
                          "gp1_fails,gp1_tavg,gp1_tstd,"
                          "gp2_fails,gp2_tavg,gp2_tstd,"
                          "ref_fails,ref_tavg,ref_tstd");

    forEachSingleLevelCode(cli::benchSingleLevelDecode<Driver>, n, j, filename);

    log("Wrote " + csvPath(filename).string());
    return 0;
  }

  /// @brief Generate compilation results for multi-level codes (Fig. 6(a)).
  HOST auto multiLevelCompile(size_t n) const -> int {
    log("Generating compilation results for multi-level codes");
    log("Running n = " + std::to_string(n) + " shots");

    constexpr std::string_view filename = "multi_level_compile.csv";
    writeResultsCsvHeader(filename,
                          "n,code,strategy,"
                          "phe_tavg,phe_tstd,"
                          "gp0_tavg,gp0_tstd,"
                          "gp1_tavg,gp1_tstd,"
                          "gp2_tavg,gp2_tstd,"
                          "ref_tavg,ref_tstd");

    forEachMultiLevelCode(cli::benchMultiLevelCompile<Driver>, n, filename);

    log("Wrote " + csvPath(filename).string());
    return 0;
  }

  /// @brief Generate decoding results for multi-level codes (Fig. 6(b,c)).
  HOST auto multiLevelDecode(size_t n, size_t j) const -> int {
    log("Generating decoding results for multi-level codes");
    log("Running n = " + std::to_string(n) + " shots");
    log("Using j = " + std::to_string(j) + " threads");

    constexpr std::string_view filename = "multi_level_decode.csv";
    writeResultsCsvHeader(filename,
                          "n,code,strategy,"
                          "phe_fails,phe_tavg,phe_tstd,"
                          "gp0_fails,gp0_tavg,gp0_tstd");

    forEachMultiLevelCode(cli::benchMultiLevelDecode<Driver>, n, j, filename);

    log("Wrote " + csvPath(filename).string());
    return 0;
  }

  template <typename Benchmark, typename... Args>
  HOST void forEachSingleLevelCode(Benchmark bench, Args... args) const {
    for (const auto d : distances) {
      const Code code(codeType, d, GP_DATA_PATH);
      const auto name = toString(codeType) + std::to_string(d);
      log("Evaluating " + name);
      const auto circuit0 = code.getMemory(d, errorRate, false);
      const auto circuit1 = code.getMemory(d, errorRate);
      bench(name, circuit0, circuit1, args...);
    }
  }

  template <typename Benchmark, typename... Args>
  HOST void forEachMultiLevelCode(Benchmark bench, Args... args) const {
    for (const auto d : distances) {
      ConcatenatedSurfaceCode code(d, GP_DATA_PATH);
      bench(code, d, errorRate, args...);
    }
  }
};

} // namespace gp

#endif // GREENPEAS_CLI_CLI_HPP
