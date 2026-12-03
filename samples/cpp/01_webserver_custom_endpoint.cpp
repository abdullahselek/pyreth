#include <json/json.h>

#include <iostream>
#include <memory>
#include <pyreth/dynamic_batcher.hpp>
#include <pyreth/inference_session.hpp>
#include <pyreth/server/http_server.hpp>
#include <sstream>
#include <string>
#include <vector>

int main(int argc, char** argv) {
  if (argc < 2) {
    std::cerr << "Usage: " << (argc > 0 ? argv[0] : "sample") << " <path/to/model.onnx>\n";
    return 1;
  }

  auto session_res = pyreth::InferenceSession::create(argv[1]);
  if (!session_res.isOk()) {
    std::cerr << "Failed to load model: " << session_res.error().message() << "\n";
    return 1;
  }
  auto session = std::make_shared<pyreth::InferenceSession>(std::move(session_res.value()));

  pyreth::DynamicBatcherConfig batch_cfg;
  batch_cfg.max_batch_size = 16;
  batch_cfg.max_batch_delay_ms = 5;
  auto batcher_res = pyreth::DynamicBatcher::create(*session, batch_cfg);
  if (!batcher_res.isOk()) {
    std::cerr << "Failed to create DynamicBatcher: " << batcher_res.error().message() << "\n";
    return 1;
  }
  auto batcher = std::make_shared<pyreth::DynamicBatcher>(std::move(batcher_res.value()));

  pyreth::server::ServerConfig srv_cfg;
  srv_cfg.host = "0.0.0.0";
  srv_cfg.port = 8080;
  srv_cfg.io_threads = 4;

  pyreth::server::HttpServer server(srv_cfg);
  (void)server.registerModel("classifier", session);
  (void)server.registerBatcher("classifier", batcher);

  server.route("/api/v1/sentiment")
      .method(pyreth::server::HttpMethod::Post)
      .model("classifier")
      .mode(pyreth::server::ExecutionMode::DynamicBatching)
      .preprocess([](const pyreth::server::CustomHttpRequest& req,
                     pyreth::ArenaAllocator& arena) -> pyreth::Result<std::vector<pyreth::Tensor>> {
        Json::Value root;
        Json::CharReaderBuilder reader;
        std::string errs;
        std::istringstream stream(req.body());
        if (!Json::parseFromStream(reader, stream, &root, &errs) || !root.isMember("score")) {
          return pyreth::Result<std::vector<pyreth::Tensor>>::failure(
              pyreth::StatusCode::INVALID_ARGUMENT, "Missing required 'score' field");
        }

        float score = root["score"].asFloat();
        void* mem = arena.allocate(4 * sizeof(float), alignof(float));
        float* ptr = static_cast<float*>(mem);
        ptr[0] = score;
        ptr[1] = score;
        ptr[2] = score;
        ptr[3] = score;

        auto t_res =
            pyreth::Tensor::fromBuffer(mem, pyreth::Shape({1, 4}), pyreth::DataType::Float32);
        if (!t_res.isOk()) {
          return pyreth::Result<std::vector<pyreth::Tensor>>::failure(t_res.error());
        }
        std::vector<pyreth::Tensor> inputs;
        inputs.push_back(std::move(t_res.value()));
        return pyreth::Result<std::vector<pyreth::Tensor>>::success(std::move(inputs));
      })
      .postprocess([](const std::vector<pyreth::Tensor>& outputs,
                      const pyreth::server::CustomHttpRequest& /*req*/)
                       -> pyreth::Result<pyreth::server::CustomHttpResponse> {
        const float* out = static_cast<const float*>(outputs[0].data());
        Json::Value res;
        res["label"] = out[0] > 0.5f ? "positive" : "negative";
        res["confidence"] = out[0];
        Json::StreamWriterBuilder writer;
        writer["indentation"] = "";
        return pyreth::Result<pyreth::server::CustomHttpResponse>::success(
            pyreth::server::CustomHttpResponse::json(Json::writeString(writer, res), 200));
      });

  auto start_res = server.start();
  if (!start_res.isOk()) {
    std::cerr << "Server failed: " << start_res.error().message() << "\n";
    return 1;
  }
  return 0;
}
