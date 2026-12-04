#include "common/check.hpp"
#include "serve/engine.hpp"

#include <cmath>
#include <cstdio>

namespace {

using namespace strix;

void test_heat_cap_and_bonus_scale() {
    // 1. Heat cap is 8.0.
    STRIX_CHECK(kSlotLruHeatCap == 8.0, "expected kSlotLruHeatCap == 8.0");

    // 2. bonus_scale = 0.2 (disk-backed mode) reduces both size_bonus and heat_bonus to 20%.
    const double eff_full = slot_evict_effective_idle(100.0, 131072, 8.0, nullptr, 1.0);
    const double eff_disk = slot_evict_effective_idle(100.0, 131072, 8.0, nullptr, 0.2);
    const double bonus_full = 100.0 - eff_full;
    const double bonus_disk = 100.0 - eff_disk;
    STRIX_CHECK(std::abs(bonus_disk - 0.2 * bonus_full) < 1e-9, "bonus_scale=0.2 must scale total bonus by 0.2");

    // 3. After stop/cancelled, heat is reset to 0: a finished 125k slot (heat=0) is much easier to evict
    //    than an active/tool_calls 84k slot (heat=8.0) at equal idle time.
    const double finished_subagent = slot_evict_effective_idle(30.0, 125000, 0.0, nullptr, 1.0);
    const double active_main = slot_evict_effective_idle(30.0, 84000, kSlotLruHeatCap, nullptr, 1.0);
    STRIX_CHECK(finished_subagent > active_main,
                "finished subagent (heat=0) must have higher eff_idle than hot active main agent");
    std::printf("  [PASS] test_heat_cap_and_bonus_scale\n");
}

}  // namespace

int main() {
    std::printf("Running slot LRU tests...\n");
    test_heat_cap_and_bonus_scale();
    std::printf("All slot LRU tests passed!\n");
    return 0;
}
