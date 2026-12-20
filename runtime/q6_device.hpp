#pragma once

// Q6 weight resident on the device (formats/q6.hpp layout: per row the low then the high code plane), plus the
// non-owning view the kernels take.

#include "formats/q6.hpp"
#include "runtime/q_device_common.hpp"

namespace faf {

using Q6DeviceView = QDeviceViewT<6>;
using Q6Device = QDeviceT<Q6Weight, Q6DeviceView, check_q6>;

}  // namespace faf
