// SPDX-License-Identifier: Apache-2.0
//
// NVBit basic-block and CFG-edge coverage instrumentation tool for kernelfuzz.
//
// Built in two passes from this single source file by build.sh:
//   1. Device patch TU (-DNVBITCOV_INJECT_TU -Xptxas -astoolspatch --keep-device-functions):
//      compiles nvbitcov_record_bb with the NVBit tool-patch ABI.
//   2. Host tool TU (-dc -Xptxas -cloning=no):
//      implements NVBit callbacks, instruments basic-block entries via
//      nvbit_get_CFG, and writes NVBITCOV 1 reports atomically to NVBITCOV_OUT.
//
// Third-party notices:
//   - Links externally against NVBit (libnvbit.a / nvbit.h / nvbit_tool.h,
//     BSD-3-Clause headers) located via NVBIT_PATH; never vendored.
//   - Edge index hash matches x/isa/sass.EdgeIndex (cuFuzz, Apache-2.0).

#include <stdint.h>

static constexpr uint32_t NVBITCOV_MAP_SIZE = 65536u;
static constexpr uint32_t NVBITCOV_PREV_SLOTS = 8192u;
static constexpr uint32_t NVBITCOV_MAX_BBS = 65536u;

#ifdef NVBITCOV_INJECT_TU

static constexpr uint32_t NVBITCOV_HALF_MAP = NVBITCOV_MAP_SIZE >> 1;

extern "C" __device__ __noinline__ void nvbitcov_record_bb(
    uint32_t global_bb_id,
    int32_t block_id,
    uint64_t bb_counts_addr,
    uint64_t edge_counts_addr,
    uint64_t prev_locs_addr) {
    if (bb_counts_addr == 0ull || edge_counts_addr == 0ull || prev_locs_addr == 0ull) {
        return;
    }

    const unsigned int active = __activemask();
    unsigned int lane = 0;
    asm volatile("mov.u32 %0, %%laneid;" : "=r"(lane));
    const unsigned int leader =
        static_cast<unsigned int>(__ffs(static_cast<int>(active)) - 1);
    if (lane != leader) {
        return;
    }

    if (global_bb_id < NVBITCOV_MAX_BBS) {
        auto* bb_counts = reinterpret_cast<unsigned long long*>(bb_counts_addr);
        atomicAdd(&bb_counts[global_bb_id], 1ull);
    }

    const uint32_t tid = threadIdx.x +
        blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z);
    const uint32_t bid = blockIdx.x +
        gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z);
    const uint32_t threads_per_block = blockDim.x * blockDim.y * blockDim.z;
    const uint32_t warps_per_block = (threads_per_block + 31u) >> 5;
    const uint32_t warp_uid = bid * warps_per_block + (tid >> 5);
    const uint32_t prev_slot = warp_uid & (NVBITCOV_PREV_SLOTS - 1u);

    auto* prev_locs = reinterpret_cast<unsigned long long*>(prev_locs_addr);
    const uint64_t next_loc =
        static_cast<uint64_t>(static_cast<int64_t>(block_id >> 1));
    const uint64_t prev_loc = static_cast<uint64_t>(
        atomicExch(&prev_locs[prev_slot],
                   static_cast<unsigned long long>(next_loc)));

    const uint64_t xored =
        prev_loc ^ static_cast<uint64_t>(static_cast<int64_t>(block_id));
    const uint32_t edge_idx =
        NVBITCOV_HALF_MAP + static_cast<uint32_t>(xored % NVBITCOV_HALF_MAP);
    auto* edge_counts = reinterpret_cast<uint32_t*>(edge_counts_addr);
    atomicAdd(&edge_counts[edge_idx], 1u);
}

#else  // Host NVBit tool TU

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include <unistd.h>

#include "nvbit_tool.h"
#include "nvbit.h"

namespace {

static thread_local bool g_in_tool = false;

struct ReentrancyGuard {
    bool entered;
    ReentrancyGuard() : entered(!g_in_tool) {
        if (entered) {
            g_in_tool = true;
        }
    }
    ~ReentrancyGuard() {
        if (entered) {
            g_in_tool = false;
        }
    }
};

struct BlockMeta {
    uint32_t bb_index = 0;
    uint32_t global_bb_id = 0;
    uint32_t offset = 0;
    int32_t block_id = 0;
    uint32_t instr_count = 0;
    uint64_t hits = 0;
};

struct KernelMeta {
    std::string name;
    uint64_t launches = 0;
    bool degenerate = false;
    std::vector<BlockMeta> blocks;
};

struct CtxState {
    CUdeviceptr d_bb_counts = 0;
    CUdeviceptr d_edge_counts = 0;
    CUdeviceptr d_prev_locs = 0;
    bool dev_ready = false;

    uint32_t next_bb_id = 0;
    std::unordered_set<CUfunction> instrumented;
    std::unordered_map<CUfunction, size_t> func_to_kernel;
    std::vector<KernelMeta> kernels;
    std::vector<uint32_t> edge_counts;

    CtxState() : edge_counts(NVBITCOV_MAP_SIZE, 0u) {}
};

std::mutex g_mu;
std::unordered_map<CUcontext, CtxState*> g_ctxs;
std::unordered_map<std::string, KernelMeta> g_merged_kernels;
std::vector<std::string> g_merged_order;
std::vector<uint32_t> g_merged_edges(NVBITCOV_MAP_SIZE, 0u);

std::string g_out_path;
std::string g_kernel_filter;
bool g_flush_per_launch = false;
bool g_quiet = false;
bool g_trace_context = false;

void trace_context(const char* event, CUcontext ctx) {
    if (g_trace_context) {
        std::fprintf(stderr, "nvbit callback=%s context=%p\n", event, static_cast<void*>(ctx));
    }
}

// Deterministic positive int32 block ID matching Go nvbitcov.BlockID.
int32_t compute_block_id(const std::string& name, uint32_t bb_index) {
    uint32_t h = 2166136261u;
    for (unsigned char c : name) {
        h ^= static_cast<uint32_t>(c);
        h *= 16777619u;
    }
    h ^= bb_index;
    h *= 16777619u;
    int32_t id = static_cast<int32_t>(h & 0x7fffffffu);
    return id == 0 ? 1 : id;
}

std::string sanitize_name(const char* raw) {
    if (!raw || raw[0] == '\0') {
        return "unknown";
    }
    std::string out(raw);
    for (char& c : out) {
        if (c == '\n' || c == '\r') {
            c = ' ';
        }
    }
    return out;
}

bool matches_filter(const std::string& name) {
    if (g_kernel_filter.empty()) {
        return true;
    }
    return name.find(g_kernel_filter) != std::string::npos;
}

bool ensure_device_buffers(CtxState* cs) {
    if (cs->dev_ready) {
        return true;
    }
    const size_t bb_bytes = static_cast<size_t>(NVBITCOV_MAX_BBS) * sizeof(uint64_t);
    const size_t edge_bytes = static_cast<size_t>(NVBITCOV_MAP_SIZE) * sizeof(uint32_t);
    const size_t prev_bytes = static_cast<size_t>(NVBITCOV_PREV_SLOTS) * sizeof(uint64_t);

    if (cuMemAlloc_v2(&cs->d_bb_counts, bb_bytes) != CUDA_SUCCESS) {
        return false;
    }
    if (cuMemAlloc_v2(&cs->d_edge_counts, edge_bytes) != CUDA_SUCCESS) {
        cuMemFree_v2(cs->d_bb_counts);
        cs->d_bb_counts = 0;
        return false;
    }
    if (cuMemAlloc_v2(&cs->d_prev_locs, prev_bytes) != CUDA_SUCCESS) {
        cuMemFree_v2(cs->d_bb_counts);
        cuMemFree_v2(cs->d_edge_counts);
        cs->d_bb_counts = 0;
        cs->d_edge_counts = 0;
        return false;
    }
    cuMemsetD8_v2(cs->d_bb_counts, 0, bb_bytes);
    cuMemsetD8_v2(cs->d_edge_counts, 0, edge_bytes);
    cuMemsetD8_v2(cs->d_prev_locs, 0, prev_bytes);
    cs->dev_ready = true;
    return true;
}

void merge_ctx_into_global_locked(const CtxState* cs) {
    for (const auto& km : cs->kernels) {
        auto it = g_merged_kernels.find(km.name);
        if (it == g_merged_kernels.end()) {
            g_merged_order.push_back(km.name);
            g_merged_kernels[km.name] = km;
        } else {
            KernelMeta& dst = it->second;
            dst.launches += km.launches;
            dst.degenerate = dst.degenerate || km.degenerate;
            if (km.blocks.size() > dst.blocks.size()) {
                dst.blocks.resize(km.blocks.size());
            }
            for (size_t i = 0; i < km.blocks.size(); ++i) {
                if (dst.blocks[i].block_id == 0) {
                    dst.blocks[i] = km.blocks[i];
                } else {
                    dst.blocks[i].hits += km.blocks[i].hits;
                }
            }
        }
    }
    for (size_t i = 0; i < NVBITCOV_MAP_SIZE; ++i) {
        if (cs->edge_counts[i] == 0u) {
            continue;
        }
        uint64_t sum = static_cast<uint64_t>(g_merged_edges[i]) + cs->edge_counts[i];
        g_merged_edges[i] = sum > 0xffffffffull ? 0xffffffffu : static_cast<uint32_t>(sum);
    }
}

void harvest_ctx_device_locked(CtxState* cs) {
    if (!cs || !cs->dev_ready || cs->next_bb_id == 0) {
        return;
    }
    std::vector<uint64_t> h_bbs(cs->next_bb_id, 0ull);
    const size_t bb_bytes = static_cast<size_t>(cs->next_bb_id) * sizeof(uint64_t);
    if (cuMemcpyDtoH_v2(h_bbs.data(), cs->d_bb_counts, bb_bytes) == CUDA_SUCCESS) {
        for (auto& km : cs->kernels) {
            for (auto& bm : km.blocks) {
                if (bm.global_bb_id < cs->next_bb_id) {
                    bm.hits = h_bbs[bm.global_bb_id];
                }
            }
        }
    }
    const size_t edge_bytes = static_cast<size_t>(NVBITCOV_MAP_SIZE) * sizeof(uint32_t);
    cuMemcpyDtoH_v2(cs->edge_counts.data(), cs->d_edge_counts, edge_bytes);
}

void flush_report_locked() {
    // Combine finalized contexts with any still-live contexts into a snapshot.
    std::unordered_map<std::string, KernelMeta> snap_kernels = g_merged_kernels;
    std::vector<std::string> snap_order = g_merged_order;
    std::vector<uint32_t> snap_edges = g_merged_edges;

    for (const auto& kv : g_ctxs) {
        const CtxState* cs = kv.second;
        for (const auto& km : cs->kernels) {
            auto it = snap_kernels.find(km.name);
            if (it == snap_kernels.end()) {
                snap_order.push_back(km.name);
                snap_kernels[km.name] = km;
            } else {
                KernelMeta& dst = it->second;
                dst.launches += km.launches;
                dst.degenerate = dst.degenerate || km.degenerate;
                if (km.blocks.size() > dst.blocks.size()) {
                    dst.blocks.resize(km.blocks.size());
                }
                for (size_t i = 0; i < km.blocks.size(); ++i) {
                    if (dst.blocks[i].block_id == 0) {
                        dst.blocks[i] = km.blocks[i];
                    } else {
                        dst.blocks[i].hits += km.blocks[i].hits;
                    }
                }
            }
        }
        for (size_t i = 0; i < NVBITCOV_MAP_SIZE; ++i) {
            if (cs->edge_counts[i] == 0u) {
                continue;
            }
            uint64_t sum = static_cast<uint64_t>(snap_edges[i]) + cs->edge_counts[i];
            snap_edges[i] = sum > 0xffffffffull ? 0xffffffffu : static_cast<uint32_t>(sum);
        }
    }

    if (g_out_path.empty()) {
        if (!g_quiet) {
            size_t total_bbs = 0;
            size_t cov_bbs = 0;
            size_t cov_edges = 0;
            for (const auto& name : snap_order) {
                const auto& km = snap_kernels[name];
                total_bbs += km.blocks.size();
                for (const auto& bm : km.blocks) {
                    if (bm.hits > 0) cov_bbs++;
                }
            }
            for (uint32_t c : snap_edges) {
                if (c > 0) cov_edges++;
            }
            std::fprintf(stderr, "nvbitcov: kernels=%zu bbs=%zu/%zu edges=%zu\n",
                         snap_order.size(), cov_bbs, total_bbs, cov_edges);
        }
        return;
    }

    const std::string tmp_path = g_out_path + ".tmp." + std::to_string(static_cast<long>(getpid()));
    FILE* f = std::fopen(tmp_path.c_str(), "w");
    if (!f) {
        std::fprintf(stderr, "nvbitcov: open %s failed\n", tmp_path.c_str());
        return;
    }
    std::fprintf(f, "NVBITCOV 1\n");
    for (size_t kid = 0; kid < snap_order.size(); ++kid) {
        const auto& km = snap_kernels[snap_order[kid]];
        std::fprintf(f, "KERNEL %zu %llu %d %zu %s\n",
                     kid,
                     static_cast<unsigned long long>(km.launches),
                     km.degenerate ? 1 : 0,
                     km.blocks.size(),
                     km.name.c_str());
        for (const auto& bm : km.blocks) {
            std::fprintf(f, "BB %zu %u 0x%x %d %u %llu\n",
                         kid,
                         bm.bb_index,
                         bm.offset,
                         bm.block_id,
                         bm.instr_count,
                         static_cast<unsigned long long>(bm.hits));
        }
    }
    for (size_t i = 0; i < NVBITCOV_MAP_SIZE; ++i) {
        if (snap_edges[i] > 0u) {
            std::fprintf(f, "EDGE %zu %u\n", i, snap_edges[i]);
        }
    }
    std::fprintf(f, "END\n");
    std::fclose(f);
    std::rename(tmp_path.c_str(), g_out_path.c_str());
}

void instrument_one_func_locked(CUcontext ctx, CtxState* cs, CUfunction func) {
    if (cs->instrumented.count(func)) {
        return;
    }
    cs->instrumented.insert(func);

    const std::string name = sanitize_name(nvbit_get_func_name(ctx, func, true));
    if (name == "load_module_nvbit_kernel" || !matches_filter(name)) {
        return;
    }

    const CFG_t& cfg = nvbit_get_CFG(ctx, func);
    KernelMeta km;
    km.name = name;
    km.degenerate = cfg.is_degenerate;
    km.blocks.reserve(cfg.bbs.size());

    for (size_t bi = 0; bi < cfg.bbs.size(); ++bi) {
        basic_block_t* bb = cfg.bbs[bi];
        BlockMeta bm;
        bm.bb_index = static_cast<uint32_t>(bi);
        bm.block_id = compute_block_id(name, bm.bb_index);
        if (bb && !bb->instrs.empty()) {
            Instr* first = bb->instrs.front();
            bm.offset = first->getOffset();
            bm.instr_count = static_cast<uint32_t>(bb->instrs.size());
            if (cs->next_bb_id < NVBITCOV_MAX_BBS) {
                bm.global_bb_id = cs->next_bb_id++;
                nvbit_insert_call(first, "nvbitcov_record_bb", IPOINT_BEFORE);
                nvbit_add_call_arg_const_val32(first, bm.global_bb_id);
                nvbit_add_call_arg_const_val32(first, static_cast<uint32_t>(bm.block_id));
                nvbit_add_call_arg_const_val64(first, static_cast<uint64_t>(cs->d_bb_counts));
                nvbit_add_call_arg_const_val64(first, static_cast<uint64_t>(cs->d_edge_counts));
                nvbit_add_call_arg_const_val64(first, static_cast<uint64_t>(cs->d_prev_locs));
            } else {
                bm.global_bb_id = NVBITCOV_MAX_BBS;
            }
        } else {
            bm.global_bb_id = NVBITCOV_MAX_BBS;
        }
        km.blocks.push_back(bm);
    }

    cs->func_to_kernel[func] = cs->kernels.size();
    cs->kernels.push_back(std::move(km));
}

void instrument_if_needed_locked(CUcontext ctx, CtxState* cs, CUfunction func) {
    if (cs->instrumented.count(func)) {
        return;
    }
    if (!ensure_device_buffers(cs)) {
        return;
    }
    std::vector<CUfunction> related = nvbit_get_related_functions(ctx, func);
    related.push_back(func);
    for (CUfunction f : related) {
        instrument_one_func_locked(ctx, cs, f);
    }
    nvbit_enable_instrumented(ctx, func, true);
}

bool extract_launch(nvbit_api_cuda_t cbid, void* params, CUfunction* out_func, CUstream* out_stream) {
    if (!params) {
        return false;
    }
    switch (cbid) {
    case API_CUDA_cuLaunchKernel:
    case API_CUDA_cuLaunchKernel_ptsz: {
        auto* p = static_cast<cuLaunchKernel_params*>(params);
        *out_func = p->f;
        *out_stream = p->hStream;
        return true;
    }
    case API_CUDA_cuLaunchKernelEx:
    case API_CUDA_cuLaunchKernelEx_ptsz: {
        auto* p = static_cast<cuLaunchKernelEx_params*>(params);
        *out_func = p->f;
        *out_stream = p->config ? p->config->hStream : nullptr;
        return true;
    }
    default:
        return false;
    }
}

}  // namespace

void nvbit_at_init() {
    std::lock_guard<std::mutex> lk(g_mu);
    if (const char* p = std::getenv("NVBITCOV_OUT")) {
        g_out_path = p;
    }
    if (const char* f = std::getenv("NVBITCOV_KERNEL_FILTER")) {
        g_kernel_filter = f;
    }
    if (const char* fl = std::getenv("NVBITCOV_FLUSH_PER_LAUNCH")) {
        g_flush_per_launch = (std::strcmp(fl, "1") == 0);
    }
    if (const char* t = std::getenv("NVBITCOV_TRACE_CONTEXT")) {
        g_trace_context = (std::strcmp(t, "1") == 0);
    }
    if (g_trace_context) {
        std::fprintf(stderr, "nvbit stage=initialized\n");
    }
    if (const char* q = std::getenv("NVBITCOV_QUIET")) {
        g_quiet = (std::strcmp(q, "1") == 0);
    }
}

void nvbit_at_ctx_init(CUcontext ctx) {
    // Never allocate CUDA memory here (deadlocks in NVBit 1.8).
    std::lock_guard<std::mutex> lk(g_mu);
    trace_context("context-init", ctx);
    if (!g_ctxs.count(ctx)) {
        g_ctxs[ctx] = new CtxState();
    }
}

void nvbit_tool_init(CUcontext ctx) {
    ReentrancyGuard guard;
    if (!guard.entered) {
        return;
    }
    std::lock_guard<std::mutex> lk(g_mu);
    auto it = g_ctxs.find(ctx);
    if (it == g_ctxs.end()) {
        g_ctxs[ctx] = new CtxState();
        it = g_ctxs.find(ctx);
    }
    trace_context("tool-init", ctx);
    ensure_device_buffers(it->second);
    trace_context("tool-init-return", ctx);
}

void nvbit_at_cuda_event(CUcontext ctx, int is_exit, nvbit_api_cuda_t cbid,
                         const char* event_name, void* params,
                         CUresult* pStatus) {
    (void)event_name;
    (void)pStatus;
    ReentrancyGuard guard;
    if (!guard.entered) {
        return;
    }
    CUfunction func = nullptr;
    CUstream stream = nullptr;
    if (!extract_launch(cbid, params, &func, &stream) || !func) {
        return;
    }

    std::lock_guard<std::mutex> lk(g_mu);
    auto it = g_ctxs.find(ctx);
    if (it == g_ctxs.end()) {
        g_ctxs[ctx] = new CtxState();
        it = g_ctxs.find(ctx);
    }
    CtxState* cs = it->second;

    if (!is_exit) {
        instrument_if_needed_locked(ctx, cs, func);
        if (cs->dev_ready) {
            // Reset per-warp previous locations before each launch so edges do
            // not bleed across independent kernel invocations.
            const size_t prev_bytes =
                static_cast<size_t>(NVBITCOV_PREV_SLOTS) * sizeof(uint64_t);
            cuMemsetD8Async(cs->d_prev_locs, 0, prev_bytes, stream);
        }
        auto kit = cs->func_to_kernel.find(func);
        if (kit != cs->func_to_kernel.end()) {
            trace_context("fixture-launch-enter", ctx);
            cs->kernels[kit->second].launches++;
        }
    } else if (cs->dev_ready) {
        if (stream) {
            cuStreamSynchronize(stream);
        } else {
            cuCtxSynchronize();
        }
        harvest_ctx_device_locked(cs);
        if (g_flush_per_launch) {
            flush_report_locked();
        }
    }
}

void nvbit_at_ctx_term(CUcontext ctx) {
    ReentrancyGuard guard;
    if (!guard.entered) {
        return;
    }
    std::lock_guard<std::mutex> lk(g_mu);
    auto it = g_ctxs.find(ctx);
    if (it == g_ctxs.end()) {
        return;
    }
    CtxState* cs = it->second;
    if (cs->dev_ready) {
        cuCtxSynchronize();
        harvest_ctx_device_locked(cs);
    }
    merge_ctx_into_global_locked(cs);
    if (cs->d_bb_counts) cuMemFree_v2(cs->d_bb_counts);
    if (cs->d_edge_counts) cuMemFree_v2(cs->d_edge_counts);
    if (cs->d_prev_locs) cuMemFree_v2(cs->d_prev_locs);
    delete cs;
    g_ctxs.erase(it);
    flush_report_locked();
}

void nvbit_at_term() {
    std::lock_guard<std::mutex> lk(g_mu);
    flush_report_locked();
}

#endif  // NVBITCOV_INJECT_TU
