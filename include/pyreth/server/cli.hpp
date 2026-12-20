#pragma once

#include <cstddef>
#include <cstdint>
#include <pyreth/common.hpp>
#include <pyreth/result.hpp>
#include <pyreth/server/server_config.hpp>
#include <string>
#include <string_view>

namespace pyreth::server {

/**
 * @struct CliOptions
 * @brief Parsed command-line options for the standalone `pyreth-server` executable.
 */
struct PYRETH_API CliOptions {
  std::string model_path;
  std::string model_name;
  std::string host{"0.0.0.0"};
  uint32_t port{8080};
  size_t io_threads{0};  ///< 0 preserves ServerConfig's hardware_concurrency default
  int64_t request_timeout_ms{30000};
  int64_t batch_size{1};
  int64_t batch_delay_ms{5};
  size_t intra_op_threads{1};
  size_t arena_block_size{0};  ///< 0 preserves DynamicBatcherConfig's default block size
  bool enable_cors{false};
  bool show_help{false};
  bool show_version{false};

  /**
   * @brief Converts parsed CLI options into a validated ServerConfig.
   */
  [[nodiscard]] ServerConfig toServerConfig() const;
};

/**
 * @brief Parses CLI arguments for `pyreth-server`.
 *
 * @param argc Argument count.
 * @param argv Argument vector.
 * @param check_model_exists When true, verifies that the model file exists on disk.
 * @return Result containing CliOptions or diagnostic Error.
 */
[[nodiscard]] PYRETH_API Result<CliOptions> parseCliArgs(int argc, const char* const* argv,
                                                         bool check_model_exists = true);

/**
 * @brief Formats usage and flag reference text for `pyreth-server`.
 */
[[nodiscard]] PYRETH_API std::string formatCliUsage(
    std::string_view program_name = "pyreth-server");

}  // namespace pyreth::server
