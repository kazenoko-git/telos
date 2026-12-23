#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;
using T = bfloat;

constant constexpr int Rows = TELOS_ROWS;
constant constexpr int Vocabulary = TELOS_VOCABULARY;
constant constexpr int Width = TELOS_WIDTH;
constant constexpr int Band = TELOS_BAND;
constant constexpr int InnerRows = Rows % 16 == 0 ? Rows : dynamic_length_v<int>;
constant constexpr int InnerBand = Band % 16 == 0 ? Band : dynamic_length_v<int>;

struct Parameters {
    int rows, vocabulary, width, band, start;
};

kernel void gradient(
    device T* scratch [[buffer(0)]],
    device const int* targets [[buffer(1)]],
    device const float* selected [[buffer(2)]],
    device const float* loss [[buffer(3)]],
    device const float* cotangent [[buffer(4)]],
    constant Parameters& parameters [[buffer(5)]],
    device const T* logits [[buffer(6)]],
    uint index [[thread_position_in_grid]]
) {
    if (index >= uint(Rows * Band)) return;
    uint row = index / Band;
    uint vocabulary_index = index % Band + parameters.start;
    float ce = loss[row];
    // Preserve a confident target's small derivative before rounding to BF16.
    float target_gradient = ce < 1e-3f ? -ce * (1.0f - 0.5f * ce) : exp(-ce) - 1.0f;
    float probability = exp((float(logits[row * Vocabulary + vocabulary_index]) - selected[row]) - ce);
    float value = vocabulary_index == uint(targets[row]) ? target_gradient : probability;
    scratch[index] = T(value * cotangent[row]);
}

kernel void hidden_grad(
    device const T* scratch [[buffer(0)]],
    device const T* weight [[buffer(1)]],
    device float* output [[buffer(2)]],
    constant Parameters& parameters [[buffer(3)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]]
) {
    int row = group.x * 64 + (simd / 2) * 32;
    int column = group.y * 128 + (simd % 2) * 64;
    if (row >= Rows || column >= Width) return;
    // MPP expects an unqualified tensor element type. These operands are read-only.
    auto gradient = tensor(
        const_cast<device T*>(scratch) + row * Band,
        dextents<int, 2>{Band, min(32, Rows - row)}, array<int, 2>{1, Band});
    auto weights = tensor(
        const_cast<device T*>(weight) + parameters.start * Width + column,
        dextents<int, 2>{min(64, Width - column), Band}, array<int, 2>{1, Width});
    auto destination = tensor(
        output + row * Width + column,
        dextents<int, 2>{min(64, Width - column), min(32, Rows - row)},
        array<int, 2>{1, Width});

    constexpr auto descriptor = matmul2d_descriptor(
        32, 64, InnerBand, false, false, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descriptor, execution_simdgroup> operation;
    auto result = operation.get_destination_cooperative_tensor<
        decltype(gradient), decltype(weights), float>();
    if (parameters.start == 0) {
        for (uint index = 0; index < result.get_capacity(); ++index) result[index] = 0.0f;
    } else {
        result.load(destination);
    }
    operation.run(gradient, weights, result);
    result.store(destination);
}

kernel void weight_grad(
    device const T* scratch [[buffer(0)]],
    device const T* hidden [[buffer(1)]],
    device T* output [[buffer(2)]],
    constant Parameters& parameters [[buffer(3)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]]
) {
    int row = group.x * 64 + (simd / 2) * 32;
    int column = group.y * 128 + (simd % 2) * 64;
    if (row >= Band || column >= Width) return;
    auto gradient = tensor(
        const_cast<device T*>(scratch) + row,
        dextents<int, 2>{min(32, Band - row), Rows}, array<int, 2>{1, Band});
    auto inputs = tensor(
        const_cast<device T*>(hidden) + column,
        dextents<int, 2>{min(64, Width - column), Rows}, array<int, 2>{1, Width});
    auto destination = tensor(
        output + (parameters.start + row) * Width + column,
        dextents<int, 2>{min(64, Width - column), min(32, Band - row)},
        array<int, 2>{1, Width});

    constexpr auto descriptor = matmul2d_descriptor(32, 64, InnerRows, true, false);
    matmul2d<descriptor, execution_simdgroup> operation;
    auto result = operation.get_destination_cooperative_tensor<
        decltype(gradient), decltype(inputs), T>();
    operation.run(gradient, inputs, result);
    result.store(destination);
}
