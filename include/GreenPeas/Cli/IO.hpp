#ifndef GREENPEAS_CLI_IO_HPP
#define GREENPEAS_CLI_IO_HPP

/// Standard headers
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>

/// Project headers
#include "GreenPeas/Common.hpp"
#include "GreenPeas/Perf/Timing.hpp"

namespace gp {

/// @brief Write a prefixed log line to stdout.
/// @param msg Message body.
HOST inline void log(std::string_view msg) {
  std::cout << "[GreenPeas AE] " << msg << "\n";
}

/// @brief Absolute path to a results CSV under `GP_RESULTS_PATH`.
/// @param filename Result CSV filename.
/// @return Path to the CSV file.
HOST inline auto csvPath(std::string_view filename) -> std::filesystem::path {
  return std::filesystem::path(GP_RESULTS_PATH) / std::string(filename);
}

/// @brief Write a CSV header under `ae/results/`.
/// @param filename Result CSV filename.
/// @param header Comma-separated header row (no trailing newline).
HOST inline void writeResultsCsvHeader(std::string_view filename,
                                       std::string_view header) {
  const auto file = csvPath(filename);
  std::filesystem::create_directories(file.parent_path());
  std::ofstream out(file, std::ios::trunc);
  if (!out) {
    throw std::runtime_error("Failed to write results CSV: " + file.string());
  }
  out << header << '\n';
}

/// @brief A decode result contributes three consecutive CSV columns.
struct DecodeResult {
  size_t fails{};
  TimingStats timing{};
};

HOST inline auto operator<<(std::ostream &out, const DecodeResult &result)
    -> std::ostream & {
  return out << result.fails << ',' << result.timing;
}

/// @brief Append fields in the same order as the results header.
template <typename First, typename... Rest>
HOST void appendResultsCsvRow(std::string_view filename,
                              const First &first,
                              const Rest &...rest) {
  const auto file = csvPath(filename);
  std::ofstream out(file, std::ios::app);
  if (!out) {
    throw std::runtime_error("Failed to append results CSV: " + file.string());
  }
  out << first;
  ((out << ',' << rest), ...);
  out << '\n';
}

} // namespace gp

#endif // GREENPEAS_CLI_IO_HPP
