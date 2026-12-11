#include <onnxruntime_cxx_api.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <vector>

namespace {

constexpr int64_t kObsDim = 57;
constexpr int64_t kActDim = 16;

void RunPolicySmoke(const char* label, const char* onnx_path) {
    Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "S10PolicyRunner");
    Ort::SessionOptions session_options;
    session_options.SetIntraOpNumThreads(1);
    session_options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_EXTENDED);

    Ort::Session session(env, onnx_path, session_options);

    Ort::AllocatorWithDefaultOptions allocator;
    if (session.GetInputCount() != 1 || session.GetOutputCount() != 1) {
        throw std::runtime_error("Unexpected ONNX input/output count");
    }

    auto in_name = session.GetInputNameAllocated(0, allocator);
    auto out_name = session.GetOutputNameAllocated(0, allocator);
    const char* input_names[1] = {"obs"};
    const char* output_names[1] = {"actions"};

    if (std::string(in_name.get()) != "obs" || std::string(out_name.get()) != "actions") {
        throw std::runtime_error("Tensor names do not match S10PolicyRunner contract (obs / actions)");
    }

    const std::array<int64_t, 2> input_shape{1, kObsDim};
    Ort::MemoryInfo memory_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);

    // Deterministic fixed probe: obs[i] = 0.01f * (i - 28)
    std::vector<float> obs_fixed(kObsDim);
    for (int i = 0; i < kObsDim; ++i) {
        obs_fixed[i] = 0.01f * static_cast<float>(i - 28);
    }

    auto run_once = [&](std::vector<float>& obs_vec) {
        Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
            memory_info, obs_vec.data(), obs_vec.size(), input_shape.data(), input_shape.size());
        auto outputs = session.Run(Ort::RunOptions{nullptr}, input_names, &input_tensor, 1, output_names, 1);
        const auto info = outputs[0].GetTensorTypeAndShapeInfo();
        const auto out_shape = info.GetShape();
        if (out_shape.size() != 2 || out_shape[0] != 1 || out_shape[1] != kActDim) {
            throw std::runtime_error("Unexpected ONNX output shape");
        }
        const float* ptr = outputs[0].GetTensorData<float>();
        std::vector<float> act(ptr, ptr + kActDim);
        for (float v : act) {
            if (!std::isfinite(v)) {
                throw std::runtime_error("Non-finite action value produced");
            }
        }
        return act;
    };

    // Warmup + fixed probe check
    const std::vector<float> fixed_act = run_once(obs_fixed);

    // 200 deterministic inference latency runs matching S10 50 Hz loop
    std::vector<double> lat_us;
    lat_us.reserve(200);
    std::vector<float> obs_buf(kObsDim);
    for (int step = 0; step < 200; ++step) {
        for (int i = 0; i < kObsDim; ++i) {
            obs_buf[i] = std::sin(0.17f * static_cast<float>(step + 1) + 0.11f * static_cast<float>(i));
        }
        const auto t0 = std::chrono::steady_clock::now();
        (void)run_once(obs_buf);
        const auto t1 = std::chrono::steady_clock::now();
        lat_us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
    }

    const double avg_us = std::accumulate(lat_us.begin(), lat_us.end(), 0.0) / static_cast<double>(lat_us.size());
    const double max_us = *std::max_element(lat_us.begin(), lat_us.end());

    std::cout << label << " | avg_us=" << std::fixed << std::setprecision(2) << avg_us
              << " max_us=" << max_us << " | fixed_act=[";
    for (int i = 0; i < kActDim; ++i) {
        std::cout << std::setprecision(7) << fixed_act[i] << (i + 1 < kActDim ? ", " : "");
    }
    std::cout << "]\n";
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 3) {
        std::cerr << "Usage: " << argv[0] << " <official.onnx> <ours.onnx>\n";
        return 2;
    }
    try {
        RunPolicySmoke("official", argv[1]);
        RunPolicySmoke("ours_s10", argv[2]);
    } catch (const std::exception& ex) {
        std::cerr << "C++ ORT smoke test failed: " << ex.what() << "\n";
        return 1;
    }
    return 0;
}
