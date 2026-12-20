#pragma once

// Q5 weight resident on the device (formats/q5.hpp layout: per row the low then the high code plane), plus the
// non-owning view the kernels take.

#include "formats/q5.hpp"
#include "runtime/q_device_common.hpp"

namespace faf {

using Q5Layout = WeightLayout;
using Q5DeviceView = QDeviceViewT<5>;
using Q5Device = QDeviceT<Q5Weight, Q5DeviceView, check_q5>;

}  // namespace faf
