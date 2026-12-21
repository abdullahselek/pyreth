#include <gtest/gtest.h>

#include <chrono>
#include <filesystem>
#include <fstream>
#include <pyreth/server/cli.hpp>
#include <string>
#include <vector>

namespace {

using namespace pyreth::server;

class ScopedTempFile {
public:
  explicit ScopedTempFile(const std::string& filename) {
    auto dir = std::filesystem::temp_directory_path();
    auto nonce = std::chrono::steady_clock::now().time_since_epoch().count();
    path_ = dir / (std::to_string(nonce) + "_" + filename);
    std::ofstream out(path_, std::ios::binary);
    out << "dummy onnx payload";
  }

  ~ScopedTempFile() {
    std::error_code ec;
    std::filesystem::remove(path_, ec);
  }

  [[nodiscard]] std::string pathString() const { return path_.string(); }

private:
  std::filesystem::path path_;
};

TEST(ServerCliTest, ArgParsingDefaults) {
  ScopedTempFile model_file("sample_model.onnx");
  std::string model_path = model_file.pathString();

  const char* argv[] = {"pyreth-server", "--model", model_path.c_str()};
  auto res = parseCliArgs(3, argv);
  ASSERT_TRUE(res.isOk()) << res.error().message();

  const auto& opts = res.value();
  EXPECT_EQ(opts.model_path, model_path);
  EXPECT_FALSE(opts.model_name.empty());
  EXPECT_EQ(opts.port, 8080u);
  EXPECT_EQ(opts.host, "0.0.0.0");
  EXPECT_EQ(opts.batch_size, 1);
  EXPECT_FALSE(opts.enable_cors);

  ServerConfig cfg = opts.toServerConfig();
  EXPECT_TRUE(cfg.isValid());
  EXPECT_EQ(cfg.host, "0.0.0.0");
  EXPECT_EQ(cfg.port, 8080u);
  EXPECT_FALSE(cfg.enable_cors);
}

TEST(ServerCliTest, ArgParsingOverrides) {
  ScopedTempFile model_file("m.onnx");
  std::string model_path = model_file.pathString();

  const char* argv[] = {
      "pyreth-server",
      "--model",
      model_path.c_str(),
      "--name",
      "custom",
      "--port",
      "9090",
      "--host",
      "127.0.0.1",
      "--io-threads",
      "4",
      "--batch-size",
      "32",
      "--batch-delay-ms",
      "10",
      "--intra-op-threads",
      "2",
      "--arena-block-size",
      "8388608",
      "--cors",
  };
  int argc = static_cast<int>(sizeof(argv) / sizeof(argv[0]));
  auto res = parseCliArgs(argc, argv);
  ASSERT_TRUE(res.isOk()) << res.error().message();

  const auto& opts = res.value();
  EXPECT_EQ(opts.model_path, model_path);
  EXPECT_EQ(opts.model_name, "custom");
  EXPECT_EQ(opts.port, 9090u);
  EXPECT_EQ(opts.host, "127.0.0.1");
  EXPECT_EQ(opts.io_threads, 4u);
  EXPECT_EQ(opts.batch_size, 32);
  EXPECT_EQ(opts.batch_delay_ms, 10);
  EXPECT_EQ(opts.intra_op_threads, 2u);
  EXPECT_EQ(opts.arena_block_size, 8388608u);
  EXPECT_TRUE(opts.enable_cors);

  ServerConfig cfg = opts.toServerConfig();
  EXPECT_TRUE(cfg.isValid());
  EXPECT_EQ(cfg.host, "127.0.0.1");
  EXPECT_EQ(cfg.port, 9090u);
  EXPECT_EQ(cfg.io_threads, 4u);
  EXPECT_TRUE(cfg.enable_cors);
}

TEST(ServerCliTest, MissingRequiredFlags) {
  const char* argv_empty[] = {"pyreth-server"};
  auto res_empty = parseCliArgs(1, argv_empty);
  EXPECT_FALSE(res_empty.isOk());

  const char* argv_no_model[] = {"pyreth-server", "--port", "8080"};
  auto res_no_model = parseCliArgs(3, argv_no_model);
  EXPECT_FALSE(res_no_model.isOk());

  const char* argv_missing_val[] = {"pyreth-server", "--model"};
  auto res_missing_val = parseCliArgs(2, argv_missing_val);
  EXPECT_FALSE(res_missing_val.isOk());

  std::string usage = formatCliUsage("pyreth-server");
  EXPECT_NE(usage.find("--model"), std::string::npos);
}

TEST(ServerCliTest, InvalidParameterValidation) {
  ScopedTempFile model_file("valid.onnx");
  std::string model_path = model_file.pathString();

  // Invalid port: 0
  {
    const char* argv[] = {"pyreth-server", "--model", model_path.c_str(), "--port", "0"};
    EXPECT_FALSE(parseCliArgs(5, argv).isOk());
  }
  // Invalid port: 70000
  {
    const char* argv[] = {"pyreth-server", "--model", model_path.c_str(), "--port", "70000"};
    EXPECT_FALSE(parseCliArgs(5, argv).isOk());
  }
  // Negative batch size
  {
    const char* argv[] = {"pyreth-server", "--model", model_path.c_str(), "--batch-size", "-4"};
    EXPECT_FALSE(parseCliArgs(5, argv).isOk());
  }
  // Zero I/O threads
  {
    const char* argv[] = {"pyreth-server", "--model", model_path.c_str(), "--io-threads", "0"};
    EXPECT_FALSE(parseCliArgs(5, argv).isOk());
  }
  // Nonexistent model file path
  {
    const char* argv[] = {"pyreth-server", "--model", "/nonexistent/path/to/model_xyz_123.onnx"};
    EXPECT_FALSE(parseCliArgs(3, argv).isOk());
  }
  // Unknown flag
  {
    const char* argv[] = {"pyreth-server", "--model", model_path.c_str(), "--unknown-flag"};
    EXPECT_FALSE(parseCliArgs(4, argv).isOk());
  }
}

}  // namespace
