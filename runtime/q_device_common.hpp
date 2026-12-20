#pragma once

#include "runtime/device_buffer.hpp"
#include "runtime/weight_layout.hpp"

#include <cstdint>
#include <string>

namespace faf {

template <int Bits>
struct QDeviceViewT {
    const uint8_t *q = nullptr;
    const uint16_t *scale = nullptr;
    const uint16_t *minv = nullptr;
    int64_t N = 0, K = 0, G = 0;
    WeightLayout layout = WeightLayout::RowMajor;
};

template <int Bits>
struct QChunkMajorViewT {
    const uint8_t *q = nullptr;
    const uint16_t *scale = nullptr;
    const uint16_t *minv = nullptr;
    int64_t N = 0, K = 0, G = 0;
};

template <typename Weight, typename View, void (*CheckFn)(const Weight &, const char *)>
struct QDeviceT {
    DeviceBuffer<uint8_t> q;
    DeviceBuffer<uint16_t> scale, minv;
    int64_t N = 0, K = 0, G = 0;

    static QDeviceT upload(const Weight &w, const std::string &name) {
        CheckFn(w, name.c_str());
        QDeviceT d;
        d.q = DeviceBuffer<uint8_t>::from_host(w.q, name + ".q");
        d.scale = DeviceBuffer<uint16_t>::from_host(w.scale, name + ".scale");
        d.minv = DeviceBuffer<uint16_t>::from_host(w.minv, name + ".min");
        d.N = w.N, d.K = w.K, d.G = w.G;
        return d;
    }
    View view() const { return {q.get(), scale.get(), minv.get(), N, K, G}; }
};

}  // namespace faf
