#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <pyreth/backend.hpp>
#include <pyreth/dynamic_batcher.hpp>
#include <pyreth/inference_session.hpp>
#include <pyreth/memory_pool.hpp>
#include <pyreth/tensor.hpp>
#include <pyreth/thread_pool.hpp>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

struct BenchConfig {
  std::string model_path;
  std::string task{"llm_prefill"};  // llm_prefill | llm_decode | regression
  std::string inputs_file;
  std::string json_out;
  std::vector<int64_t> batch_sizes{1, 2, 4, 8};
  std::vector<std::string> modes{"sync_heap", "sync_arena", "async_thread_pool", "dynamic_batcher"};
  int warmup{1};
  int iterations{4};
  int dynamic_requests{64};
  int client_threads{8};
  int num_workers{4};
  int intra_op_threads{1};
  int max_new_tokens{32};
  int64_t seq_len{32};
};

struct BenchEntry {
  std::string engine{"pyreth_cpp"};
  std::string task;
  std::string mode;
  int64_t batch_size{1};
  double p50_ms{0.0};
  double p90_ms{0.0};
  double p95_ms{0.0};
  double p99_ms{0.0};
  double mean_ms{0.0};
  double requests_per_sec{0.0};
  double samples_per_sec{0.0};
  double tokens_per_sec{0.0};
  double avg_coalesced_batch{1.0};
};

std::vector<std::string> splitCsv(std::string_view input) {
  std::vector<std::string> out;
  size_t start = 0;
  while (start <= input.size()) {
    size_t pos = input.find(',', start);
    if (pos == std::string_view::npos) {
      auto item = input.substr(start);
      if (!item.empty()) {
        out.emplace_back(item);
      }
      break;
    }
    auto item = input.substr(start, pos - start);
    if (!item.empty()) {
      out.emplace_back(item);
    }
    start = pos + 1;
  }
  return out;
}

double percentile(std::vector<double> sorted_vals, double pct) {
  if (sorted_vals.empty()) {
    return 0.0;
  }
  std::sort(sorted_vals.begin(), sorted_vals.end());
  if (sorted_vals.size() == 1) {
    return sorted_vals[0];
  }
  double rank = (pct / 100.0) * static_cast<double>(sorted_vals.size() - 1);
  size_t lower = static_cast<size_t>(std::floor(rank));
  size_t upper = static_cast<size_t>(std::ceil(rank));
  double weight = rank - static_cast<double>(lower);
  return sorted_vals[lower] * (1.0 - weight) + sorted_vals[upper] * weight;
}

BenchEntry summarizeLatencies(const std::string& task, const std::string& mode, int64_t batch_size,
                              const std::vector<double>& latencies_ms, double total_wall_s,
                              int64_t total_requests, int64_t total_samples, int64_t total_tokens,
                              double avg_coalesced_batch) {
  BenchEntry entry;
  entry.task = task;
  entry.mode = mode;
  entry.batch_size = batch_size;
  entry.p50_ms = percentile(latencies_ms, 50.0);
  entry.p90_ms = percentile(latencies_ms, 90.0);
  entry.p95_ms = percentile(latencies_ms, 95.0);
  entry.p99_ms = percentile(latencies_ms, 99.0);
  if (!latencies_ms.empty()) {
    double sum = std::accumulate(latencies_ms.begin(), latencies_ms.end(), 0.0);
    entry.mean_ms = sum / static_cast<double>(latencies_ms.size());
  }
  double denom = std::max(total_wall_s, 1e-9);
  entry.requests_per_sec = static_cast<double>(total_requests) / denom;
  entry.samples_per_sec = static_cast<double>(total_samples) / denom;
  entry.tokens_per_sec = static_cast<double>(total_tokens) / denom;
  entry.avg_coalesced_batch = avg_coalesced_batch;
  return entry;
}

std::vector<std::vector<int64_t>> loadTokenPrompts(const std::string& path, int64_t fallback_seq,
                                                   int64_t min_rows) {
  std::vector<std::vector<int64_t>> prompts;
  if (!path.empty()) {
    std::ifstream in(path);
    if (!in) {
      throw std::runtime_error("Failed to open inputs file: " + path);
    }
    std::string line;
    while (std::getline(in, line)) {
      std::istringstream iss(line);
      std::vector<int64_t> row;
      int64_t tok = 0;
      while (iss >> tok) {
        row.push_back(tok);
      }
      if (!row.empty()) {
        prompts.push_back(std::move(row));
      }
    }
  }
  if (prompts.empty()) {
    for (int64_t r = 0; r < std::max<int64_t>(min_rows, 1); ++r) {
      std::vector<int64_t> row(static_cast<size_t>(fallback_seq));
      for (int64_t c = 0; c < fallback_seq; ++c) {
        row[static_cast<size_t>(c)] = 10 + ((r * 31 + c * 17) % 900);
      }
      prompts.push_back(std::move(row));
    }
  }
  return prompts;
}

std::string errMsg(std::string_view prefix, const pyreth::Error& err) {
  return std::string(prefix) + std::string(err.message());
}

pyreth::Tensor makeInt64Tensor(int64_t rows, int64_t cols) {
  auto res = pyreth::Tensor::create(pyreth::Shape({rows, cols}), pyreth::DataType::Int64);
  if (!res.isOk()) {
    throw std::runtime_error(errMsg("Tensor::create failed: ", res.error()));
  }
  return std::move(res.value());
}

std::vector<pyreth::Tensor> buildTokenBatchTensors(const std::vector<std::vector<int64_t>>& prompts,
                                                   int64_t batch_size) {
  const int64_t seq_len = static_cast<int64_t>(prompts[0].size());
  auto ids = makeInt64Tensor(batch_size, seq_len);
  auto mask = makeInt64Tensor(batch_size, seq_len);
  auto* ids_ptr = ids.data<int64_t>();
  auto* mask_ptr = mask.data<int64_t>();
  for (int64_t b = 0; b < batch_size; ++b) {
    const auto& row = prompts[static_cast<size_t>(b) % prompts.size()];
    std::memcpy(ids_ptr + b * seq_len, row.data(), static_cast<size_t>(seq_len) * sizeof(int64_t));
    for (int64_t s = 0; s < seq_len; ++s) {
      mask_ptr[b * seq_len + s] = 1;
    }
  }
  return {std::move(ids), std::move(mask)};
}

size_t computeArenaBlockSize(const pyreth::InferenceSession& session, int64_t max_batch_size,
                             int64_t seq_len) {
  size_t output_bytes = 0;
  for (const auto& out_info : session.getOutputs()) {
    size_t elems = 1;
    for (size_t axis = 0; axis < out_info.shape.size(); ++axis) {
      int64_t dim = out_info.shape[axis];
      if (axis == 0) {
        elems *= static_cast<size_t>(max_batch_size);
      } else if (dim > 0) {
        elems *= static_cast<size_t>(dim);
      } else {
        elems *= static_cast<size_t>(seq_len);
      }
    }
    output_bytes += elems * pyreth::dataTypeSize(out_info.dtype) + 64;
  }
  size_t input_bytes = 2 * static_cast<size_t>(max_batch_size * seq_len) * sizeof(int64_t) + 128;
  size_t required = std::max(input_bytes, output_bytes) * 2;
  constexpr size_t kMinBlock = 1024 * 1024;
  size_t raw = std::max(kMinBlock, required);
  return ((raw + 65535) / 65536) * 65536;
}

std::vector<BenchEntry> runSyncBenchmark(pyreth::InferenceSession& session,
                                         const std::vector<std::vector<int64_t>>& prompts,
                                         const BenchConfig& cfg, bool use_arena,
                                         size_t arena_block_size) {
  std::vector<BenchEntry> results;
  std::unique_ptr<pyreth::ArenaAllocator> arena;
  if (use_arena) {
    arena = std::make_unique<pyreth::ArenaAllocator>(arena_block_size);
  }
  const std::string mode = use_arena ? "sync_arena" : "sync_heap";
  const int64_t seq_len = static_cast<int64_t>(prompts[0].size());

  for (int64_t b : cfg.batch_sizes) {
    auto inputs = buildTokenBatchTensors(prompts, b);

    for (int w = 0; w < cfg.warmup; ++w) {
      {
        auto res = arena ? session.run(inputs, *arena) : session.run(inputs);
        if (!res.isOk()) {
          throw std::runtime_error(errMsg("Warmup inference failed: ", res.error()));
        }
      }
      if (arena) {
        arena->reset();
      }
    }

    std::vector<double> latencies_ms;
    latencies_ms.reserve(static_cast<size_t>(cfg.iterations));
    auto wall_start = Clock::now();
    for (int it = 0; it < cfg.iterations; ++it) {
      auto t0 = Clock::now();
      {
        auto res = arena ? session.run(inputs, *arena) : session.run(inputs);
        if (!res.isOk()) {
          throw std::runtime_error(errMsg("Inference failed: ", res.error()));
        }
      }
      if (arena) {
        arena->reset();
      }
      auto t1 = Clock::now();
      latencies_ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    double total_wall_s = std::chrono::duration<double>(Clock::now() - wall_start).count();
    int64_t total_samples = static_cast<int64_t>(cfg.iterations) * b;
    int64_t total_tokens = total_samples * seq_len;
    results.push_back(summarizeLatencies(cfg.task, mode, b, latencies_ms, total_wall_s,
                                         cfg.iterations, total_samples, total_tokens,
                                         static_cast<double>(b)));
  }
  return results;
}

std::vector<BenchEntry> runAsyncBenchmark(pyreth::InferenceSession& session,
                                          const std::vector<std::vector<int64_t>>& prompts,
                                          const BenchConfig& cfg, size_t arena_block_size) {
  std::vector<BenchEntry> results;
  pyreth::MemoryPool mem_pool(static_cast<size_t>(std::max(8, cfg.num_workers * 2)),
                              arena_block_size);
  pyreth::ThreadPoolConfig pool_cfg;
  pool_cfg.num_threads = static_cast<size_t>(cfg.num_workers);
  pool_cfg.queue_capacity = 1024;
  pool_cfg.reserve_threads_for_ort = 1;
  pyreth::ThreadPool pool(pool_cfg);

  const int64_t seq_len = static_cast<int64_t>(prompts[0].size());

  for (int64_t b : cfg.batch_sizes) {
    auto inputs = buildTokenBatchTensors(prompts, b);

    {
      std::vector<pyreth::TaskHandle<pyreth::Result<std::vector<pyreth::Tensor>>>> warm;
      warm.reserve(static_cast<size_t>(cfg.warmup));
      for (int w = 0; w < cfg.warmup; ++w) {
        auto h = session.runAsync(pool, inputs, mem_pool);
        if (!h.isOk()) {
          throw std::runtime_error(errMsg("Async warmup submit failed: ", h.error()));
        }
        warm.push_back(std::move(h.value()));
      }
      for (auto& h : warm) {
        auto r = h.get();
        if (!r.isOk()) {
          throw std::runtime_error(errMsg("Async warmup exec failed: ", r.error()));
        }
      }
    }

    std::vector<Clock::time_point> submit_times(static_cast<size_t>(cfg.iterations));
    std::vector<pyreth::TaskHandle<pyreth::Result<std::vector<pyreth::Tensor>>>> handles;
    handles.reserve(static_cast<size_t>(cfg.iterations));
    std::vector<double> latencies_ms(static_cast<size_t>(cfg.iterations), 0.0);

    auto wall_start = Clock::now();
    for (int i = 0; i < cfg.iterations; ++i) {
      submit_times[static_cast<size_t>(i)] = Clock::now();
      auto h = session.runAsync(pool, inputs, mem_pool);
      if (!h.isOk()) {
        throw std::runtime_error(errMsg("Async submit failed: ", h.error()));
      }
      handles.push_back(std::move(h.value()));
    }
    for (int i = 0; i < cfg.iterations; ++i) {
      auto r = handles[static_cast<size_t>(i)].get();
      auto done = Clock::now();
      if (!r.isOk()) {
        throw std::runtime_error(errMsg("Async exec failed: ", r.error()));
      }
      latencies_ms[static_cast<size_t>(i)] =
          std::chrono::duration<double, std::milli>(done - submit_times[static_cast<size_t>(i)])
              .count();
    }
    double total_wall_s = std::chrono::duration<double>(Clock::now() - wall_start).count();
    int64_t total_samples = static_cast<int64_t>(cfg.iterations) * b;
    int64_t total_tokens = total_samples * seq_len;
    results.push_back(summarizeLatencies(cfg.task, "async_thread_pool", b, latencies_ms,
                                         total_wall_s, cfg.iterations, total_samples, total_tokens,
                                         static_cast<double>(b)));
  }
  return results;
}

std::vector<BenchEntry> runDynamicBatcherBenchmark(pyreth::InferenceSession& session,
                                                   const std::vector<std::vector<int64_t>>& prompts,
                                                   const BenchConfig& cfg,
                                                   size_t arena_block_size) {
  std::vector<BenchEntry> results;
  auto single_inputs = buildTokenBatchTensors(prompts, 1);
  const int64_t seq_len = static_cast<int64_t>(prompts[0].size());
  const int requests_per_thread = std::max(1, cfg.dynamic_requests / cfg.client_threads);
  const int effective_total = requests_per_thread * cfg.client_threads;
  constexpr int kPipelineDepth = 8;

  for (int64_t max_b : cfg.batch_sizes) {
    pyreth::DynamicBatcherConfig bcfg;
    bcfg.max_batch_size = static_cast<size_t>(max_b);
    bcfg.max_batch_delay_ms = 1;
    bcfg.max_batch_delay_us = 500;
    bcfg.max_queue_capacity = 1024;
    bcfg.num_workers = static_cast<size_t>(cfg.num_workers);
    bcfg.arena_block_size = arena_block_size;

    auto batcher_res = pyreth::DynamicBatcher::create(session, bcfg);
    if (!batcher_res.isOk()) {
      throw std::runtime_error(errMsg("DynamicBatcher create failed: ", batcher_res.error()));
    }
    auto batcher = std::move(batcher_res.value());

    int warm_n = std::min(8, effective_total);
    for (int w = 0; w < warm_n; ++w) {
      auto h = batcher.submit(single_inputs);
      if (!h.isOk()) {
        throw std::runtime_error(errMsg("DynamicBatcher warmup failed: ", h.error()));
      }
      auto r = h.value().get();
      if (!r.isOk()) {
        throw std::runtime_error(errMsg("DynamicBatcher warmup exec failed: ", r.error()));
      }
    }
    batcher.resetMetrics();

    std::vector<double> latencies_ms(static_cast<size_t>(effective_total), 0.0);
    std::vector<std::thread> threads;
    threads.reserve(static_cast<size_t>(cfg.client_threads));

    auto wall_start = Clock::now();
    for (int tid = 0; tid < cfg.client_threads; ++tid) {
      threads.emplace_back([&, tid]() {
        int base_idx = tid * requests_per_thread;
        int offset = 0;
        while (offset < requests_per_thread) {
          int window = std::min(kPipelineDepth, requests_per_thread - offset);
          std::vector<Clock::time_point> sub_times(static_cast<size_t>(window));
          std::vector<pyreth::TaskHandle<pyreth::Result<std::vector<pyreth::Tensor>>>> futs;
          futs.reserve(static_cast<size_t>(window));
          for (int w = 0; w < window; ++w) {
            sub_times[static_cast<size_t>(w)] = Clock::now();
            auto h = batcher.submit(single_inputs);
            if (!h.isOk()) {
              throw std::runtime_error(errMsg("DynamicBatcher submit failed: ", h.error()));
            }
            futs.push_back(std::move(h.value()));
          }
          for (int w = 0; w < window; ++w) {
            auto r = futs[static_cast<size_t>(w)].get();
            auto done = Clock::now();
            if (!r.isOk()) {
              throw std::runtime_error(errMsg("DynamicBatcher exec failed: ", r.error()));
            }
            latencies_ms[static_cast<size_t>(base_idx + offset + w)] =
                std::chrono::duration<double, std::milli>(done - sub_times[static_cast<size_t>(w)])
                    .count();
          }
          offset += window;
        }
      });
    }
    for (auto& t : threads) {
      t.join();
    }
    double total_wall_s = std::chrono::duration<double>(Clock::now() - wall_start).count();
    auto m = batcher.metrics();
    int64_t total_tokens = static_cast<int64_t>(effective_total) * seq_len;
    results.push_back(summarizeLatencies(cfg.task, "dynamic_batcher", max_b, latencies_ms,
                                         total_wall_s, effective_total, effective_total,
                                         total_tokens, m.averageBatchSize()));
  }
  return results;
}

std::vector<BenchEntry> runGreedyDecodeBenchmark(pyreth::InferenceSession& session,
                                                 const std::vector<std::vector<int64_t>>& prompts,
                                                 const BenchConfig& cfg) {
  std::vector<BenchEntry> results;
  const int64_t prompt_len = static_cast<int64_t>(prompts[0].size());

  auto run_one_decode = [&](int64_t batch_size) {
    std::vector<std::vector<int64_t>> sequences(static_cast<size_t>(batch_size));
    for (int64_t b = 0; b < batch_size; ++b) {
      sequences[static_cast<size_t>(b)] = prompts[static_cast<size_t>(b) % prompts.size()];
      sequences[static_cast<size_t>(b)].reserve(
          static_cast<size_t>(prompt_len + cfg.max_new_tokens));
    }

    for (int step = 0; step < cfg.max_new_tokens; ++step) {
      const int64_t cur_len = static_cast<int64_t>(sequences[0].size());
      auto ids = makeInt64Tensor(batch_size, cur_len);
      auto mask = makeInt64Tensor(batch_size, cur_len);
      auto* ids_ptr = ids.data<int64_t>();
      auto* mask_ptr = mask.data<int64_t>();
      for (int64_t b = 0; b < batch_size; ++b) {
        std::memcpy(ids_ptr + b * cur_len, sequences[static_cast<size_t>(b)].data(),
                    static_cast<size_t>(cur_len) * sizeof(int64_t));
        for (int64_t s = 0; s < cur_len; ++s) {
          mask_ptr[b * cur_len + s] = 1;
        }
      }
      std::vector<pyreth::Tensor> inputs;
      inputs.push_back(std::move(ids));
      inputs.push_back(std::move(mask));

      auto res = session.run(inputs);
      if (!res.isOk()) {
        throw std::runtime_error(errMsg("Decode step failed: ", res.error()));
      }
      const auto& logits = res.value()[0];
      const auto& shape = logits.shape();
      const int64_t vocab_size = shape[shape.rank() - 1];
      const auto* data = logits.data<float>();

      for (int64_t b = 0; b < batch_size; ++b) {
        const float* last_logits = data + ((b * cur_len + (cur_len - 1)) * vocab_size);
        int64_t best_id = 0;
        float best_val = -std::numeric_limits<float>::infinity();
        for (int64_t v = 0; v < vocab_size; ++v) {
          if (last_logits[v] > best_val) {
            best_val = last_logits[v];
            best_id = v;
          }
        }
        sequences[static_cast<size_t>(b)].push_back(best_id);
      }
    }
  };

  for (int64_t b : cfg.batch_sizes) {
    for (int w = 0; w < cfg.warmup; ++w) {
      run_one_decode(b);
    }

    std::vector<double> latencies_ms;
    latencies_ms.reserve(static_cast<size_t>(cfg.iterations));
    auto wall_start = Clock::now();
    for (int it = 0; it < cfg.iterations; ++it) {
      auto t0 = Clock::now();
      run_one_decode(b);
      auto t1 = Clock::now();
      latencies_ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    double total_wall_s = std::chrono::duration<double>(Clock::now() - wall_start).count();
    int64_t total_samples = static_cast<int64_t>(cfg.iterations) * b;
    int64_t total_generated_tokens = total_samples * cfg.max_new_tokens;
    results.push_back(summarizeLatencies(cfg.task, "greedy_decode", b, latencies_ms, total_wall_s,
                                         cfg.iterations, total_samples, total_generated_tokens,
                                         static_cast<double>(b)));
  }
  return results;
}

std::string escapeJson(std::string_view s) {
  std::ostringstream oss;
  for (char c : s) {
    switch (c) {
      case '"':
        oss << "\\\"";
        break;
      case '\\':
        oss << "\\\\";
        break;
      case '\n':
        oss << "\\n";
        break;
      default:
        oss << c;
        break;
    }
  }
  return oss.str();
}

std::string formatReportJson(const BenchConfig& cfg, const std::vector<BenchEntry>& entries,
                             size_t arena_block_size) {
  std::ostringstream oss;
  oss << std::fixed << std::setprecision(4);
  oss << "{\n";
  oss << "  \"engine\": \"pyreth_cpp\",\n";
  oss << "  \"task\": \"" << escapeJson(cfg.task) << "\",\n";
  oss << "  \"model_path\": \"" << escapeJson(cfg.model_path) << "\",\n";
  oss << "  \"environment\": {\n";
  oss << "    \"onnxruntime_version\": \"" << escapeJson(pyreth::Backend::getRuntimeVersion())
      << "\",\n";
  oss << "    \"intra_op_threads\": " << cfg.intra_op_threads << ",\n";
  oss << "    \"num_workers\": " << cfg.num_workers << ",\n";
  oss << "    \"arena_block_size_bytes\": " << arena_block_size << "\n";
  oss << "  },\n";
  oss << "  \"entries\": [\n";
  for (size_t i = 0; i < entries.size(); ++i) {
    const auto& e = entries[i];
    oss << "    {\n";
    oss << "      \"engine\": \"" << escapeJson(e.engine) << "\",\n";
    oss << "      \"task\": \"" << escapeJson(e.task) << "\",\n";
    oss << "      \"mode\": \"" << escapeJson(e.mode) << "\",\n";
    oss << "      \"batch_size\": " << e.batch_size << ",\n";
    oss << "      \"p50_ms\": " << e.p50_ms << ",\n";
    oss << "      \"p90_ms\": " << e.p90_ms << ",\n";
    oss << "      \"p95_ms\": " << e.p95_ms << ",\n";
    oss << "      \"p99_ms\": " << e.p99_ms << ",\n";
    oss << "      \"mean_ms\": " << e.mean_ms << ",\n";
    oss << "      \"requests_per_sec\": " << e.requests_per_sec << ",\n";
    oss << "      \"samples_per_sec\": " << e.samples_per_sec << ",\n";
    oss << "      \"tokens_per_sec\": " << e.tokens_per_sec << ",\n";
    oss << "      \"avg_coalesced_batch\": " << e.avg_coalesced_batch << "\n";
    oss << "    }" << (i + 1 < entries.size() ? "," : "") << "\n";
  }
  oss << "  ]\n";
  oss << "}\n";
  return oss.str();
}

bool parseArgs(int argc, char** argv, BenchConfig& cfg) {
  for (int i = 1; i < argc; ++i) {
    std::string_view arg(argv[i]);
    auto nextVal = [&](std::string_view flag) -> std::string {
      if (i + 1 >= argc) {
        throw std::runtime_error(std::string("Missing value for ") + std::string(flag));
      }
      return std::string(argv[++i]);
    };

    if (arg == "--model") {
      cfg.model_path = nextVal(arg);
    } else if (arg == "--task") {
      cfg.task = nextVal(arg);
    } else if (arg == "--inputs-file") {
      cfg.inputs_file = nextVal(arg);
    } else if (arg == "--json-out") {
      cfg.json_out = nextVal(arg);
    } else if (arg == "--batch-sizes") {
      cfg.batch_sizes.clear();
      for (const auto& s : splitCsv(nextVal(arg))) {
        cfg.batch_sizes.push_back(std::stoll(s));
      }
    } else if (arg == "--modes") {
      cfg.modes = splitCsv(nextVal(arg));
    } else if (arg == "--warmup") {
      cfg.warmup = std::stoi(nextVal(arg));
    } else if (arg == "--iterations") {
      cfg.iterations = std::stoi(nextVal(arg));
    } else if (arg == "--dynamic-requests") {
      cfg.dynamic_requests = std::stoi(nextVal(arg));
    } else if (arg == "--client-threads") {
      cfg.client_threads = std::stoi(nextVal(arg));
    } else if (arg == "--num-workers") {
      cfg.num_workers = std::stoi(nextVal(arg));
    } else if (arg == "--intra-op-threads") {
      cfg.intra_op_threads = std::stoi(nextVal(arg));
    } else if (arg == "--max-new-tokens") {
      cfg.max_new_tokens = std::stoi(nextVal(arg));
    } else if (arg == "--seq-len") {
      cfg.seq_len = std::stoll(nextVal(arg));
    } else if (arg == "-h" || arg == "--help") {
      std::cout << "Usage: pyreth_vllm_comparison --model <path.onnx> [options]\n";
      return false;
    } else {
      throw std::runtime_error(std::string("Unknown flag: ") + std::string(arg));
    }
  }
  if (cfg.model_path.empty()) {
    throw std::runtime_error("Missing required --model <path.onnx> flag");
  }
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    BenchConfig cfg;
    if (!parseArgs(argc, argv, cfg)) {
      return 0;
    }

    pyreth::SessionConfig scfg;
    scfg.intra_op_num_threads = cfg.intra_op_threads;
    scfg.inter_op_num_threads = 1;
    scfg.graph_optimization_level = pyreth::OptimizationLevel::All;
    scfg.execution_mode = pyreth::SessionExecutionMode::Sequential;
    scfg.providers = {pyreth::ExecutionProvider::CPU};

    auto session_res = pyreth::InferenceSession::create(cfg.model_path, scfg);
    if (!session_res.isOk()) {
      std::cerr << "Failed to load model: " << session_res.error().message() << "\n";
      return 1;
    }
    auto session = std::move(session_res.value());

    int64_t max_batch = 1;
    for (int64_t b : cfg.batch_sizes) {
      max_batch = std::max(max_batch, b);
    }
    auto prompts = loadTokenPrompts(cfg.inputs_file, cfg.seq_len, max_batch);
    const int64_t resolved_seq = static_cast<int64_t>(prompts[0].size());
    const size_t arena_block_size = computeArenaBlockSize(session, max_batch, resolved_seq);

    std::vector<BenchEntry> all_entries;
    if (cfg.task == "llm_decode") {
      auto entries = runGreedyDecodeBenchmark(session, prompts, cfg);
      all_entries.insert(all_entries.end(), entries.begin(), entries.end());
    } else {
      for (const auto& mode : cfg.modes) {
        if (mode == "sync_heap") {
          auto entries = runSyncBenchmark(session, prompts, cfg, false, arena_block_size);
          all_entries.insert(all_entries.end(), entries.begin(), entries.end());
        } else if (mode == "sync_arena") {
          auto entries = runSyncBenchmark(session, prompts, cfg, true, arena_block_size);
          all_entries.insert(all_entries.end(), entries.begin(), entries.end());
        } else if (mode == "async_thread_pool") {
          auto entries = runAsyncBenchmark(session, prompts, cfg, arena_block_size);
          all_entries.insert(all_entries.end(), entries.begin(), entries.end());
        } else if (mode == "dynamic_batcher") {
          auto entries = runDynamicBatcherBenchmark(session, prompts, cfg, arena_block_size);
          all_entries.insert(all_entries.end(), entries.begin(), entries.end());
        }
      }
    }

    std::string report_json = formatReportJson(cfg, all_entries, arena_block_size);
    if (!cfg.json_out.empty()) {
      std::ofstream out(cfg.json_out);
      if (!out) {
        std::cerr << "Failed to write JSON output to " << cfg.json_out << "\n";
        return 1;
      }
      out << report_json;
    } else {
      std::cout << report_json;
    }
    return 0;
  } catch (const std::exception& ex) {
    std::cerr << "Error: " << ex.what() << "\n";
    return 1;
  }
}
