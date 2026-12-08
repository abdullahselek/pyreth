#include <benchmark/benchmark.h>

#include <cstdint>
#include <cstring>
#include <memory>
#include <pyreth/dynamic_batcher.hpp>
#include <pyreth/inference_session.hpp>
#include <pyreth/memory_pool.hpp>
#include <pyreth/server/binary_protocol.hpp>
#include <pyreth/server/protocol.hpp>
#include <pyreth/tensor.hpp>
#include <span>
#include <string>
#include <vector>

namespace pyreth::benchmarks {
namespace {

// ===========================================================================
// Dynamic-Batch MLP ONNX Protobuf Builder (Y = Relu(X @ W + B))
// ===========================================================================

void appendVarint(std::vector<uint8_t>& buf, uint64_t val) {
  while (val >= 0x80) {
    buf.push_back(static_cast<uint8_t>((val & 0x7F) | 0x80));
    val >>= 7;
  }
  buf.push_back(static_cast<uint8_t>(val));
}

void appendTag(std::vector<uint8_t>& buf, uint32_t field_num, uint32_t wire_type) {
  appendVarint(buf, (static_cast<uint64_t>(field_num) << 3) | wire_type);
}

void appendString(std::vector<uint8_t>& buf, uint32_t field_num, std::string_view s) {
  appendTag(buf, field_num, 2);
  appendVarint(buf, s.size());
  buf.insert(buf.end(), s.begin(), s.end());
}

void appendBytes(std::vector<uint8_t>& buf, uint32_t field_num, const std::vector<uint8_t>& sub) {
  appendTag(buf, field_num, 2);
  appendVarint(buf, sub.size());
  buf.insert(buf.end(), sub.begin(), sub.end());
}

void appendInt64(std::vector<uint8_t>& buf, uint32_t field_num, int64_t val) {
  appendTag(buf, field_num, 0);
  appendVarint(buf, static_cast<uint64_t>(val));
}

std::vector<uint8_t> encodeTensorShapeDim(int64_t dim_val, std::string_view dim_param = "") {
  std::vector<uint8_t> d;
  if (!dim_param.empty()) {
    appendString(d, 2, dim_param);
  } else {
    appendInt64(d, 1, dim_val);
  }
  return d;
}

std::vector<uint8_t> encodeValueInfo(std::string_view name, int32_t elem_type,
                                     const std::vector<std::vector<uint8_t>>& dims) {
  std::vector<uint8_t> shape_proto;
  for (const auto& dim : dims) {
    appendBytes(shape_proto, 1, dim);
  }
  std::vector<uint8_t> tensor_type;
  appendInt64(tensor_type, 1, elem_type);
  appendBytes(tensor_type, 2, shape_proto);

  std::vector<uint8_t> type_proto;
  appendBytes(type_proto, 1, tensor_type);

  std::vector<uint8_t> vi;
  appendString(vi, 1, name);
  appendBytes(vi, 2, type_proto);
  return vi;
}

std::vector<uint8_t> encodeFloatInitializer(std::string_view name, const std::vector<int64_t>& dims,
                                            const std::vector<float>& values) {
  std::vector<uint8_t> tp;
  for (int64_t d : dims) {
    appendInt64(tp, 1, d);
  }
  appendInt64(tp, 2, 1);  // FLOAT = 1
  appendString(tp, 8, name);

  std::vector<uint8_t> raw(values.size() * sizeof(float));
  std::memcpy(raw.data(), values.data(), raw.size());
  appendBytes(tp, 9, raw);
  return tp;
}

std::vector<uint8_t> encodeNode(std::string_view op_type, const std::vector<std::string_view>& ins,
                                const std::vector<std::string_view>& outs, std::string_view name) {
  std::vector<uint8_t> node;
  for (auto in : ins) {
    appendString(node, 1, in);
  }
  for (auto out : outs) {
    appendString(node, 2, out);
  }
  appendString(node, 3, name);
  appendString(node, 4, op_type);
  return node;
}

std::vector<uint8_t> buildServerMlpModel(int64_t in_features = 16, int64_t out_features = 8) {
  std::vector<uint8_t> graph;
  appendString(graph, 2, "server_bench_mlp_graph");

  std::vector<float> w_vals(static_cast<size_t>(in_features * out_features), 0.125f);
  std::vector<float> b_vals(static_cast<size_t>(out_features), 0.25f);

  appendBytes(graph, 5, encodeFloatInitializer("W", {in_features, out_features}, w_vals));
  appendBytes(graph, 5, encodeFloatInitializer("B", {out_features}, b_vals));

  appendBytes(graph, 1, encodeNode("MatMul", {"x", "W"}, {"xw"}, "matmul_node"));
  appendBytes(graph, 1, encodeNode("Add", {"xw", "B"}, {"xwb"}, "add_node"));
  appendBytes(graph, 1, encodeNode("Relu", {"xwb"}, {"y"}, "relu_node"));

  appendBytes(graph, 11,
              encodeValueInfo(
                  "x", 1, {encodeTensorShapeDim(-1, "batch"), encodeTensorShapeDim(in_features)}));
  appendBytes(graph, 12,
              encodeValueInfo(
                  "y", 1, {encodeTensorShapeDim(-1, "batch"), encodeTensorShapeDim(out_features)}));

  std::vector<uint8_t> opset;
  appendString(opset, 1, "");
  appendInt64(opset, 2, 17);

  std::vector<uint8_t> model;
  appendInt64(model, 1, 9);
  appendString(model, 2, "pyreth_server_bench");
  appendBytes(model, 7, graph);
  appendBytes(model, 8, opset);
  return model;
}

std::string buildKServeJsonPayload(int64_t batch_size, int64_t features) {
  std::string json = R"({"inputs":[{"name":"x","shape":[)";
  json += std::to_string(batch_size);
  json += ",";
  json += std::to_string(features);
  json += R"(],"datatype":"FP32","data":[)";
  const int64_t total = batch_size * features;
  for (int64_t i = 0; i < total; ++i) {
    if (i > 0) {
      json.push_back(',');
    }
    json += "0.5";
  }
  json += "]}]}";
  return json;
}

// ===========================================================================
// 5. Server Protocol + InferenceSession End-to-End Pipelines
// ===========================================================================

void BM_Server_KServeJson_Heap_Inference(benchmark::State& state) {
  const int64_t batch_size = state.range(0);
  auto session = InferenceSession::create(buildServerMlpModel(16, 8)).value();
  const std::string payload = buildKServeJsonPayload(batch_size, 16);
  const std::vector<std::string> output_names = {"y"};

  for (auto _ : state) {
    auto req = server::parseKServeRequest(payload).value();
    auto inputs = req.extractTensors();
    auto outputs = session.run(inputs).value();
    auto resp = server::serializeKServeResponse("mlp", output_names, outputs, "1").value();
    benchmark::DoNotOptimize(resp.data());
  }
  state.SetItemsProcessed(state.iterations() * batch_size);
}
BENCHMARK(BM_Server_KServeJson_Heap_Inference)->Arg(1)->Arg(8)->Arg(32)->Arg(64);

void BM_Server_KServeJson_Arena_Inference(benchmark::State& state) {
  const int64_t batch_size = state.range(0);
  auto session = InferenceSession::create(buildServerMlpModel(16, 8)).value();
  const std::string payload = buildKServeJsonPayload(batch_size, 16);
  const std::vector<std::string> output_names = {"y"};
  MemoryPool pool(2, 256 * 1024);

  for (auto _ : state) {
    auto lease = pool.acquire();
    auto req = server::parseKServeRequest(payload, lease.get()).value();
    auto inputs = req.extractTensors();
    auto outputs = session.run(inputs, lease.get()).value();
    auto resp = server::serializeKServeResponse("mlp", output_names, outputs, "1").value();
    benchmark::DoNotOptimize(resp.data());
  }
  state.SetItemsProcessed(state.iterations() * batch_size);
}
BENCHMARK(BM_Server_KServeJson_Arena_Inference)->Arg(1)->Arg(8)->Arg(32)->Arg(64);

void BM_Server_BinaryPYRT_ZeroCopy_Inference(benchmark::State& state) {
  const int64_t batch_size = state.range(0);
  auto session = InferenceSession::create(buildServerMlpModel(16, 8)).value();
  auto x = Tensor::create(Shape{batch_size, 16}, DataType::Float32).value();
  x.fill<float>(0.5f);
  const std::vector<uint8_t> wire_bytes = server::serializeBinaryTensor(x).value();
  ArenaAllocator arena(256 * 1024);

  for (auto _ : state) {
    {
      auto in_tensor = server::deserializeBinaryTensor(wire_bytes).value();
      Tensor inputs[] = {in_tensor};
      auto outputs = session.run(std::span<const Tensor>(inputs, 1), arena).value();
      auto out_bytes = server::serializeBinaryTensor(outputs[0]).value();
      benchmark::DoNotOptimize(out_bytes.data());
    }
    arena.reset();
  }
  state.SetItemsProcessed(state.iterations() * batch_size);
}
BENCHMARK(BM_Server_BinaryPYRT_ZeroCopy_Inference)->Arg(1)->Arg(8)->Arg(32)->Arg(64);

// ===========================================================================
// 6. Multi-Threaded Server Binary PYRT + DynamicBatcher Pipeline
// ===========================================================================

struct SharedBatcherState {
  std::unique_ptr<InferenceSession> session;
  std::unique_ptr<DynamicBatcher> batcher;
  std::vector<uint8_t> wire_bytes;
};

SharedBatcherState& getSharedBatcherState() {
  static SharedBatcherState state = []() {
    SharedBatcherState s;
    s.session = std::make_unique<InferenceSession>(
        InferenceSession::create(buildServerMlpModel(16, 8)).value());
    DynamicBatcherConfig cfg;
    cfg.setMaxBatchSize(16).setMaxBatchDelayUs(250).setNumWorkers(4);
    s.batcher = std::make_unique<DynamicBatcher>(*s.session, cfg);
    auto x = Tensor::create(Shape{1, 16}, DataType::Float32).value();
    x.fill<float>(0.5f);
    s.wire_bytes = server::serializeBinaryTensor(x).value();
    return s;
  }();
  return state;
}

void BM_Server_DynamicBatcher_BinaryPYRT_Pipeline(benchmark::State& state) {
  auto& shared = getSharedBatcherState();
  for (auto _ : state) {
    auto in_tensor = server::deserializeBinaryTensor(shared.wire_bytes).value();
    Tensor inputs[] = {in_tensor};
    auto handle = shared.batcher->submit(std::span<const Tensor>(inputs, 1)).value();
    auto outputs = handle.get().value();
    auto out_bytes = server::serializeBinaryTensor(outputs[0]).value();
    benchmark::DoNotOptimize(out_bytes.data());
  }
  state.SetItemsProcessed(state.iterations());
}
BENCHMARK(BM_Server_DynamicBatcher_BinaryPYRT_Pipeline)->Threads(1)->Threads(4)->Threads(8);

}  // namespace
}  // namespace pyreth::benchmarks
