#include <atomic>
#include <csignal>
#include <iostream>
#include <memory>
#include <pyreth/common.hpp>
#include <pyreth/dynamic_batcher.hpp>
#include <pyreth/inference_session.hpp>
#include <pyreth/server/cli.hpp>
#include <pyreth/server/http_server.hpp>
#include <thread>

namespace {

std::atomic<pyreth::server::HttpServer*> g_active_server{nullptr};
std::atomic<bool> g_shutdown_requested{false};

void signalHandler(int /*sig*/) {
  g_shutdown_requested.store(true, std::memory_order_release);
}

}  // namespace

int main(int argc, char** argv) {
  auto parsed_res = pyreth::server::parseCliArgs(argc, argv, /*check_model_exists=*/true);
  if (!parsed_res.isOk()) {
    std::cerr << "Error: " << parsed_res.error().message() << "\n\n"
              << pyreth::server::formatCliUsage(argc > 0 && argv[0] ? argv[0] : "pyreth-server");
    return 1;
  }

  const auto& opts = parsed_res.value();
  if (opts.show_help) {
    std::cout << pyreth::server::formatCliUsage(argc > 0 && argv[0] ? argv[0] : "pyreth-server");
    return 0;
  }
  if (opts.show_version) {
    std::cout << "pyreth-server " << pyreth::PYRETH_VERSION << "\n";
    return 0;
  }

  pyreth::SessionConfig session_cfg;
  session_cfg.intra_op_num_threads = static_cast<int>(opts.intra_op_threads);
  auto session_res = pyreth::InferenceSession::create(opts.model_path, session_cfg);
  if (!session_res.isOk()) {
    std::cerr << "Failed to load model '" << opts.model_path
              << "': " << session_res.error().message() << "\n";
    return 1;
  }

  auto session = std::make_shared<pyreth::InferenceSession>(std::move(session_res.value()));
  pyreth::server::HttpServer server(opts.toServerConfig());

  if (opts.batch_size > 1) {
    pyreth::DynamicBatcherConfig batch_cfg;
    batch_cfg.max_batch_size = static_cast<size_t>(opts.batch_size);
    batch_cfg.max_batch_delay_ms = static_cast<uint64_t>(opts.batch_delay_ms);
    if (opts.arena_block_size > 0) {
      batch_cfg.arena_block_size = opts.arena_block_size;
    }

    auto batcher_res = pyreth::DynamicBatcher::create(*session, batch_cfg);
    if (!batcher_res.isOk()) {
      std::cerr << "Failed to create DynamicBatcher: " << batcher_res.error().message() << "\n";
      return 1;
    }

    auto reg_model = server.registerModel(opts.model_name, session);
    if (!reg_model.isOk()) {
      std::cerr << "Failed to register model '" << opts.model_name
                << "': " << reg_model.error().message() << "\n";
      return 1;
    }

    auto batcher = std::make_shared<pyreth::DynamicBatcher>(std::move(batcher_res.value()));
    auto reg_batcher = server.registerBatcher(opts.model_name, std::move(batcher));
    if (!reg_batcher.isOk()) {
      std::cerr << "Failed to register batcher '" << opts.model_name
                << "': " << reg_batcher.error().message() << "\n";
      return 1;
    }
  } else {
    auto reg_res = server.registerModel(opts.model_name, std::move(session));
    if (!reg_res.isOk()) {
      std::cerr << "Failed to register model '" << opts.model_name
                << "': " << reg_res.error().message() << "\n";
      return 1;
    }
  }

  g_active_server.store(&server, std::memory_order_release);
  std::signal(SIGINT, signalHandler);
  std::signal(SIGTERM, signalHandler);

  auto start_res = server.startAsync();
  if (!start_res.isOk()) {
    std::cerr << "Failed to start server: " << start_res.error().message() << "\n";
    return 1;
  }

  std::cout << "pyreth-server listening on " << server.host() << ":" << server.port()
            << " (model=" << opts.model_name << ", batch_size=" << opts.batch_size << ")\n";

  while (!g_shutdown_requested.load(std::memory_order_acquire) && server.isRunning()) {
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
  }

  server.stop();
  g_active_server.store(nullptr, std::memory_order_release);
  return 0;
}
