#ifndef GREENPEAS_CLI_CLI_HPP
#define GREENPEAS_CLI_CLI_HPP

/// Standard headers
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <string>
#include <string_view>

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

  /// @brief Generate compilation results for single-level codes (Fig. 3(a)).
  HOST static auto singleLevelCompile(size_t n) -> int {
    log("Generating compilation results for single-level codes");
    log("Running n = " + std::to_string(n) + " shots");

    constexpr std::string_view filename = "single_level_compile.csv";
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
  HOST static auto singleLevelDecode(size_t n, size_t j) -> int {
    log("Generating decoding results for single-level codes");
    log("Running n = " + std::to_string(n) + " shots");
    log("Using j = " + std::to_string(j) + " threads");

    constexpr std::string_view filename = "single_level_decode.csv";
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
  HOST static auto multiLevelCompile(size_t n) -> int {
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
  HOST static auto multiLevelDecode(size_t n, size_t j) -> int {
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
  HOST static void forEachSingleLevelCode(Benchmark bench, Args... args) {
    const auto run =
        [&](const Code &code, uint32_t d, const std::string &name) {
          log("Evaluating " + name);
          const auto circuit0 = code.getMemory(d, errorRate, false);
          const auto circuit1 = code.getMemory(d, errorRate);
          bench(name, circuit0, circuit1, args...);
        };

    for (const uint32_t d : {3u, 5u, 7u, 9u}) {
      run(SurfaceCode(d, GP_DATA_PATH), d, "surface" + std::to_string(d));
    }

    for (const uint32_t d : {6u, 10u, 12u}) {
      run(BBCode(d, GP_DATA_PATH), d, "bb" + std::to_string(d));
    }
  }

  template <typename Benchmark, typename... Args>
  HOST static void forEachMultiLevelCode(Benchmark bench, Args... args) {
    for (const uint32_t d : {4u, 6u, 8u, 10u}) {
      ConcatenatedSurfaceCode code(d, GP_DATA_PATH);
      bench(code, d, errorRate, args...);
    }
  }
};

} // namespace gp

#endif // GREENPEAS_CLI_CLI_HPP
