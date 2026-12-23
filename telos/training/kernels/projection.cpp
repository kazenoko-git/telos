// Native first-order VJP with one reusable vocabulary-band scratch buffer.
#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include "mlx/array.h"
#include "mlx/backend/metal/device.h"
#include "mlx/ops.h"
#include "mlx/primitives.h"

#include <functional>
#include <limits>
#include <stdexcept>

namespace mx = mlx::core;
namespace nb = nanobind;

struct Parameters {
  int rows;
  int vocabulary;
  int width;
  int band;
  int start;
};

class ProjectionVJP : public mx::Primitive {
 public:
  ProjectionVJP(mx::Stream stream, std::string source, int start, int band_size)
      : Primitive(stream), source_(std::move(source)), start_(start), band_size_(band_size) {}

  const char* name() const override { return "TelosProjectionVJP"; }

  void eval_cpu(const std::vector<mx::array>&,
                std::vector<mx::array>&) override {
    throw std::runtime_error("Telos native projection requires Metal");
  }

  void eval_gpu(const std::vector<mx::array>& inputs,
                std::vector<mx::array>& outputs) override {
    auto& device = mx::metal::device(stream().device);
    auto& encoder = mx::metal::get_command_encoder(stream());
    const int rows = inputs[0].shape(0);
    const int width = inputs[0].shape(1);
    const int vocabulary = inputs[1].shape(0);
    const int band_size = std::min(band_size_, vocabulary);

    if (start_ == 0) {
      for (auto& output : outputs) {
        output.set_data(mx::allocator::malloc(output.nbytes()));
      }
    } else {
      // The three private state arrays have a single consumer. Reuse them
      // across bands while retaining graph edges for the MLX scheduler.
      for (size_t index = 0; index < outputs.size(); ++index) {
        outputs[index].copy_shared_buffer(inputs[7 + index]);
      }
    }
    auto& scratch = outputs[2];
    for (int start = start_; start < std::min(vocabulary, start_ + 2 * band_size); start += band_size) {
      const int count = std::min(band_size, vocabulary - start);
      Parameters parameters{rows, vocabulary, width, count, start};
      const auto shader = specialize(rows, vocabulary, width, count);
      const auto key = "telos_projection_" +
          std::to_string(std::hash<std::string>{}(shader));
      auto library = device.get_library(key, [&] { return shader; });

      encoder.set_compute_pipeline_state(device.get_kernel("gradient", library));
      encoder.set_output_array(scratch, 0);
      for (int index = 2; index < 6; ++index) {
        encoder.set_input_array(inputs[index], index - 1);
      }
      encoder.set_bytes(parameters, 5);
      encoder.set_input_array(inputs[6], 6);
      encoder.dispatch_threads(MTL::Size(size_t(rows) * count, 1, 1),
                               MTL::Size(256, 1, 1));
      encoder.barrier();

      encoder.set_compute_pipeline_state(device.get_kernel("hidden_grad", library));
      encoder.set_input_array(scratch, 0);
      encoder.set_input_array(inputs[1], 1);
      encoder.set_output_array(outputs[0], 2);
      encoder.set_bytes(parameters, 3);
      encoder.dispatch_threadgroups(
          MTL::Size((rows + 63) / 64, (width + 127) / 128, 1),
          MTL::Size(128, 1, 1));

      encoder.set_compute_pipeline_state(device.get_kernel("weight_grad", library));
      encoder.set_input_array(scratch, 0);
      encoder.set_input_array(inputs[0], 1);
      encoder.set_output_array(outputs[1], 2);
      encoder.set_bytes(parameters, 3);
      encoder.dispatch_threadgroups(
          MTL::Size((count + 63) / 64, (width + 127) / 128, 1),
          MTL::Size(128, 1, 1));
      // Both consumers must finish before the next band overwrites scratch.
      encoder.barrier();
    }

  }

 private:
  std::string source_;
  int start_;
  int band_size_;

  std::string specialize(int rows, int vocabulary, int width, int band) const {
    return "#define TELOS_ROWS " + std::to_string(rows) +
        "\n#define TELOS_VOCABULARY " + std::to_string(vocabulary) +
        "\n#define TELOS_WIDTH " + std::to_string(width) +
        "\n#define TELOS_BAND " + std::to_string(band) + "\n" + source_;
  }
};

NB_MODULE(_telos_projection_native, module) {
  module.attr("mlx_version") = TELOS_MLX_VERSION;
  module.def("array_shape", [](const mx::array& value) {
    return std::vector<int>(value.shape().begin(), value.shape().end());
  });
  module.def("backward", [](std::vector<mx::array> inputs, std::string source, int band_size) {
    if (band_size < 1 || band_size > 16384 || inputs.size() != 7 || inputs[0].ndim() != 2 ||
        inputs[1].ndim() != 2 || inputs[0].shape(1) != inputs[1].shape(1)) {
      throw std::invalid_argument("Invalid native projection inputs");
    }
    const int rows = inputs[0].shape(0);
    const int vocabulary = inputs[1].shape(0);
    if (rows < 1 || vocabulary < 1 || inputs[0].shape(1) < 1 ||
        rows > std::numeric_limits<int>::max() / std::min(band_size, vocabulary)) {
      throw std::invalid_argument("Unsupported native projection dimensions");
    }
    const std::vector<mx::Dtype> types{
        mx::bfloat16, mx::bfloat16, mx::int32, mx::float32,
        mx::float32, mx::float32, mx::bfloat16};
    const std::vector<mx::Shape> shapes{
        inputs[0].shape(), inputs[1].shape(), {rows}, {rows},
        {rows}, {rows}, {rows, vocabulary}};
    for (size_t index = 0; index < inputs.size(); ++index) {
      if (inputs[index].dtype() != types[index] ||
          inputs[index].shape() != shapes[index] ||
          !inputs[index].flags().row_contiguous) {
        throw std::invalid_argument("Native projection requires contiguous inputs with matching shapes and dtypes");
      }
    }
    const auto stream = mx::default_stream(mx::Device::gpu);
    const int band = std::min(band_size, vocabulary);
    std::vector<mx::array> state;
    for (int start = 0; start < vocabulary; start += 2 * band) {
      auto active_inputs = inputs;
      active_inputs.insert(active_inputs.end(), state.begin(), state.end());
      state = mx::array::make_arrays(
          {inputs[0].shape(), inputs[1].shape(), mx::Shape{rows, band}},
          {mx::float32, mx::bfloat16, mx::bfloat16},
          std::make_shared<ProjectionVJP>(stream, source, start, band), active_inputs);
    }
    return std::vector<mx::array>{state[0], state[1]};
  });
}
