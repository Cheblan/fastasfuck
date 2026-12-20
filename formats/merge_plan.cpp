#include "formats/merge_plan.hpp"

#include "common/check.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>

namespace faf {

std::vector<MergeGroup> merge_plan(Arch arch, const std::string &p, LayerKind kind) {
    FAF_CHECK(!p.empty() && p.back() == '.', "merge_plan: layer prefix '", p, "' must end with '.'");
    FAF_CHECK(arch == Arch::Qwen4Exp || arch == Arch::Qwen4Moe, "merge_plan: unknown arch ", (int)arch);
    FAF_CHECK(kind == LayerKind::LinearAttention || kind == LayerKind::FullAttention, "merge_plan: unknown layer kind ",
                (int)kind);
    std::vector<MergeGroup> g;
    const std::string w = ".weight";
    if (kind == LayerKind::LinearAttention) {
        // GDN input projections all read the normed hidden state.
        const std::string a = p + "linear_attn.";
        g.push_back({a + "in_proj", {a + "in_proj_qkv" + w, a + "in_proj_z" + w, a + "in_proj_b" + w, a + "in_proj_a" + w}});
    } else {
        const std::string a = p + "self_attn.";
        MergeGroup qkv{a + "qkv", {a + "q_proj" + w, a + "k_proj" + w, a + "v_proj" + w}};
        // qwen4_exp / qwen4_moe QSA indexer projects the same hidden state as q/k/v.
        if (arch == Arch::Qwen4Exp || arch == Arch::Qwen4Moe) qkv.parts.push_back(a + "indexer.index_qk_proj" + w);
        g.push_back(qkv);
    }
    const std::string m = p + "mlp.";
    // Shared expert = expert #E of the stacked routed experts: its gate + up rows
    // match an expert's [gate | up] gate_up_proj layout; its combine coefficient
    // is sigmoid(shared_expert_gate . x).
    const std::string s = m + "shared_expert.";
    g.push_back({m + "experts_gate_up", {m + "experts.gate_up_proj", s + "gate_proj" + w, s + "up_proj" + w}});
    g.push_back({m + "experts_down", {m + "experts.down_proj", s + "down_proj" + w}});
    // Router logits (512) + the shared expert's gate logit: both read the MoE input, both are
    // stored FP32, and moe_router reads them from one [T, 513] output.
    g.push_back({m + "router", {m + "gate" + w, m + "shared_expert_gate" + w}});
    return g;
}

namespace {

const TensorInfo &need(const TensorLookup &lookup, const MergeGroup &g, const std::string &name) {
    const TensorInfo *t = lookup(name);
    FAF_CHECK(t != nullptr, "merge group '", g.name, "': tensor '", name, "' not found in the checkpoint");
    return *t;
}

}  // namespace

MergedLayout resolve_merge(const MergeGroup &g, const TensorLookup &lookup) {
    FAF_CHECK(lookup != nullptr, "resolve_merge('", g.name, "'): null lookup");
    FAF_CHECK(g.parts.size() >= 2, "merge group '", g.name, "' has ", g.parts.size(), " parts, expected >= 2");
    MergedLayout m;
    m.group = g;
    for (const std::string &name : g.parts) {
        const TensorInfo &t = need(lookup, g, name);
        FAF_CHECK(t.dtype == Dtype::BF16, "merge group '", g.name, "': '", name, "' is ", dtype_name(t.dtype),
                    ", expected BF16");
        FAF_CHECK(t.shape.size() == 2 || t.shape.size() == 3, "merge group '", g.name, "': '", name, "' has shape ",
                    list_str(t.shape), ", expected [N, K] or [E, N, K]");
        for (int64_t d : t.shape)
            FAF_CHECK(d >= 1, "merge group '", g.name, "': '", name, "' has shape ", list_str(t.shape));
        const int64_t K = t.shape.back();
        const int64_t rows = t.shape.size() == 3 ? t.shape[0] * t.shape[1] : t.shape[0];
        FAF_CHECK(m.K == 0 || K == m.K, "merge group '", g.name, "': '", name, "' has K = ", K, " (shape ",
                    list_str(t.shape), "), but '", g.parts[0], "' has K = ", m.K, "; all parts must share K");
        m.K = K;
        m.offset.push_back(m.rows);
        m.part_rows.push_back(rows);
        m.rows += rows;
    }
    // Experts: the per-expert row count comes from the 3D part.
    for (const std::string &name : g.parts) {
        const TensorInfo &t = need(lookup, g, name);
        if (t.shape.size() == 3) {
            FAF_CHECK(m.experts == 0, "merge group '", g.name, "': more than one 3D (expert) part");
            m.group.expert_rows = t.shape[1];
            FAF_CHECK(m.rows % t.shape[1] == 0, "merge group '", g.name, "': ", m.rows,
                        " merged rows don't split into whole experts of ", t.shape[1], " rows ('", name, "' is ",
                        list_str(t.shape), ")");
            m.experts = m.rows / t.shape[1];
        }
    }
    return m;
}

}  // namespace faf
