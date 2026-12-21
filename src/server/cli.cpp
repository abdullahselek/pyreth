#include <charconv>
#include <filesystem>
#include <pyreth/server/cli.hpp>
#include <sstream>
#include <string>
#include <string_view>

namespace pyreth::server {

namespace {

Result<int64_t> parseSignedInt(std::string_view value, std::string_view flag_name) {
  if (value.empty()) {
    return Result<int64_t>::failure(StatusCode::INVALID_ARGUMENT,
                                    std::string("Empty value for ") + std::string(flag_name));
  }
  int64_t parsed = 0;
  const char* begin = value.data();
  const char* end = value.data() + value.size();
  auto [ptr, ec] = std::from_chars(begin, end, parsed);
  if (ec != std::errc{} || ptr != end) {
    return Result<int64_t>::failure(StatusCode::INVALID_ARGUMENT,
                                    std::string("Invalid integer value '") + std::string(value) +
                                        "' for " + std::string(flag_name));
  }
  return Result<int64_t>::success(parsed);
}

}  // namespace

ServerConfig CliOptions::toServerConfig() const {
  ServerConfig cfg;
  cfg.host = host;
  cfg.port = port;
  if (io_threads > 0) {
    cfg.io_threads = io_threads;
  }
  cfg.request_timeout_ms = request_timeout_ms;
  cfg.enable_cors = enable_cors;
  return cfg;
}

std::string formatCliUsage(std::string_view program_name) {
  std::ostringstream oss;
  oss << "Usage: " << program_name << " --model <path.onnx> [options]\n\n"
      << "Options:\n"
      << "  --model <path>             Path to the ONNX model file (required)\n"
      << "  --name <name>              Model name for HTTP routes (default: model filename stem)\n"
      << "  --host <addr>              Bind address (default: 0.0.0.0)\n"
      << "  --port <port>              Listen port in [1, 65535] (default: 8080)\n"
      << "  --io-threads <n>           Drogon I/O event-loop threads (default: auto)\n"
      << "  --request-timeout-ms <ms>  Request timeout in milliseconds (default: 30000)\n"
      << "  --batch-size <n>           Dynamic batch size (>1 enables DynamicBatcher, default: 1)\n"
      << "  --batch-delay-ms <ms>      Dynamic batcher max delay in ms (default: 5)\n"
      << "  --intra-op-threads <n>     ONNX Runtime intra-op threads (default: 1)\n"
      << "  --arena-block-size <bytes> DynamicBatcher arena block size in bytes (0 = default)\n"
      << "  --cors                     Enable permissive CORS headers\n"
      << "  -h, --help                 Show this help message and exit\n"
      << "  -v, --version              Show version information and exit\n";
  return oss.str();
}

Result<CliOptions> parseCliArgs(int argc, const char* const* argv, bool check_model_exists) {
  CliOptions opts;

  auto require_value = [&](int& i, std::string_view flag) -> Result<std::string_view> {
    if (i + 1 >= argc || argv[i + 1] == nullptr) {
      return Result<std::string_view>::failure(
          StatusCode::INVALID_ARGUMENT, std::string("Missing value for flag ") + std::string(flag));
    }
    ++i;
    return Result<std::string_view>::success(argv[i]);
  };

  for (int i = 1; i < argc; ++i) {
    if (argv[i] == nullptr) {
      continue;
    }
    std::string_view arg(argv[i]);

    if (arg == "-h" || arg == "--help") {
      opts.show_help = true;
      return Result<CliOptions>::success(std::move(opts));
    }
    if (arg == "-v" || arg == "--version") {
      opts.show_version = true;
      return Result<CliOptions>::success(std::move(opts));
    }
    if (arg == "--cors") {
      opts.enable_cors = true;
      continue;
    }

    if (arg == "--model") {
      auto val = require_value(i, arg);
      if (!val.isOk()) {
        return Result<CliOptions>::failure(val.error());
      }
      opts.model_path = std::string(val.value());
    } else if (arg == "--name") {
      auto val = require_value(i, arg);
      if (!val.isOk()) {
        return Result<CliOptions>::failure(val.error());
      }
      opts.model_name = std::string(val.value());
    } else if (arg == "--host") {
      auto val = require_value(i, arg);
      if (!val.isOk()) {
        return Result<CliOptions>::failure(val.error());
      }
      opts.host = std::string(val.value());
    } else if (arg == "--port") {
      auto val = require_value(i, arg);
      if (!val.isOk()) {
        return Result<CliOptions>::failure(val.error());
      }
      auto parsed = parseSignedInt(val.value(), arg);
      if (!parsed.isOk()) {
        return Result<CliOptions>::failure(parsed.error());
      }
      if (parsed.value() < 1 || parsed.value() > 65535) {
        return Result<CliOptions>::failure(StatusCode::INVALID_ARGUMENT,
                                           "Port must be between 1 and 65535");
      }
      opts.port = static_cast<uint32_t>(parsed.value());
    } else if (arg == "--io-threads") {
      auto val = require_value(i, arg);
      if (!val.isOk()) {
        return Result<CliOptions>::failure(val.error());
      }
      auto parsed = parseSignedInt(val.value(), arg);
      if (!parsed.isOk()) {
        return Result<CliOptions>::failure(parsed.error());
      }
      if (parsed.value() <= 0) {
        return Result<CliOptions>::failure(StatusCode::INVALID_ARGUMENT,
                                           "I/O threads must be greater than zero");
      }
      opts.io_threads = static_cast<size_t>(parsed.value());
    } else if (arg == "--request-timeout-ms") {
      auto val = require_value(i, arg);
      if (!val.isOk()) {
        return Result<CliOptions>::failure(val.error());
      }
      auto parsed = parseSignedInt(val.value(), arg);
      if (!parsed.isOk()) {
        return Result<CliOptions>::failure(parsed.error());
      }
      if (parsed.value() < 0) {
        return Result<CliOptions>::failure(StatusCode::INVALID_ARGUMENT,
                                           "Request timeout must be non-negative");
      }
      opts.request_timeout_ms = parsed.value();
    } else if (arg == "--batch-size") {
      auto val = require_value(i, arg);
      if (!val.isOk()) {
        return Result<CliOptions>::failure(val.error());
      }
      auto parsed = parseSignedInt(val.value(), arg);
      if (!parsed.isOk()) {
        return Result<CliOptions>::failure(parsed.error());
      }
      if (parsed.value() <= 0) {
        return Result<CliOptions>::failure(StatusCode::INVALID_ARGUMENT,
                                           "Batch size must be greater than zero");
      }
      opts.batch_size = parsed.value();
    } else if (arg == "--batch-delay-ms") {
      auto val = require_value(i, arg);
      if (!val.isOk()) {
        return Result<CliOptions>::failure(val.error());
      }
      auto parsed = parseSignedInt(val.value(), arg);
      if (!parsed.isOk()) {
        return Result<CliOptions>::failure(parsed.error());
      }
      if (parsed.value() < 0) {
        return Result<CliOptions>::failure(StatusCode::INVALID_ARGUMENT,
                                           "Batch delay must be non-negative");
      }
      opts.batch_delay_ms = parsed.value();
    } else if (arg == "--intra-op-threads") {
      auto val = require_value(i, arg);
      if (!val.isOk()) {
        return Result<CliOptions>::failure(val.error());
      }
      auto parsed = parseSignedInt(val.value(), arg);
      if (!parsed.isOk()) {
        return Result<CliOptions>::failure(parsed.error());
      }
      if (parsed.value() <= 0) {
        return Result<CliOptions>::failure(StatusCode::INVALID_ARGUMENT,
                                           "Intra-op threads must be greater than zero");
      }
      opts.intra_op_threads = static_cast<size_t>(parsed.value());
    } else if (arg == "--arena-block-size") {
      auto val = require_value(i, arg);
      if (!val.isOk()) {
        return Result<CliOptions>::failure(val.error());
      }
      auto parsed = parseSignedInt(val.value(), arg);
      if (!parsed.isOk()) {
        return Result<CliOptions>::failure(parsed.error());
      }
      if (parsed.value() < 0) {
        return Result<CliOptions>::failure(StatusCode::INVALID_ARGUMENT,
                                           "Arena block size must be non-negative");
      }
      opts.arena_block_size = static_cast<size_t>(parsed.value());
    } else {
      return Result<CliOptions>::failure(StatusCode::INVALID_ARGUMENT,
                                         std::string("Unknown argument: ") + std::string(arg));
    }
  }

  if (opts.model_path.empty()) {
    return Result<CliOptions>::failure(StatusCode::INVALID_ARGUMENT,
                                       "Missing required --model <path> flag");
  }

  if (check_model_exists) {
    std::error_code ec;
    if (!std::filesystem::exists(opts.model_path, ec) ||
        !std::filesystem::is_regular_file(opts.model_path, ec)) {
      return Result<CliOptions>::failure(StatusCode::INVALID_ARGUMENT,
                                         "Model file does not exist: " + opts.model_path);
    }
  }

  if (opts.model_name.empty()) {
    std::string stem = std::filesystem::path(opts.model_path).stem().string();
    opts.model_name = stem.empty() ? "model" : std::move(stem);
  }

  if (opts.host.empty()) {
    return Result<CliOptions>::failure(StatusCode::INVALID_ARGUMENT, "Host must not be empty");
  }

  auto cfg_val = opts.toServerConfig().validate();
  if (!cfg_val.isOk()) {
    return Result<CliOptions>::failure(cfg_val.error());
  }

  return Result<CliOptions>::success(std::move(opts));
}

}  // namespace pyreth::server
