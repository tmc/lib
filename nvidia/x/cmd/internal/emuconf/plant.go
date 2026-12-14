package emuconf

import (
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"github.com/tmc/lib/nvidia/x/nn/hostemu"
)

// PlantSpec describes one planted emulator bug applied strictly to a scratch
// copy of an emulator header. Owned headers in the repository are never edited.
type PlantSpec struct {
	ID                   string
	RowIDs               []string
	Runtime              string // RuntimeHostemuThreads, RuntimeHostemuFibers, RuntimeDetsched, or "cudahostemu" (both)
	Header               string // "cudahostemu.h" or "detsched.h"
	Desc                 string
	CheckContainmentDrop bool // true only when a dominant baseline outcome vanishing is a genuine catch (never for fence-drop plants)
	Patches              []HeaderPatch
}

// HeaderPatch is an exact single-site text replacement in a scratch header copy.
type HeaderPatch struct {
	Target      string
	Replacement string
}

// HeaderSHA256 returns the hex SHA-256 of a hostemu embedded header.
func HeaderSHA256(name string) (string, error) {
	b, err := hostemu.Source(name)
	if err != nil {
		return "", err
	}
	sum := sha256.Sum256(b)
	return hex.EncodeToString(sum[:]), nil
}

// FileSHA256 returns the hex SHA-256 of an on-disk file.
func FileSHA256(path string) (string, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return "", err
	}
	sum := sha256.Sum256(b)
	return hex.EncodeToString(sum[:]), nil
}

// DetschedPath locates detsched.h without requiring edits or cross-lane
// branching. It checks $EMUCONF_DETSCHED_H first, then well-known paths in the
// current tree. Returns ("", false) when detsched.h is not present.
func DetschedPath() (string, bool) {
	if p := os.Getenv("EMUCONF_DETSCHED_H"); p != "" {
		if st, err := os.Stat(p); err == nil && !st.IsDir() {
			return p, true
		}
		return "", false
	}
	candidates := []string{
		"../../../nn/hostemu/detsched.h",
		"../../../nn/hostemu/detsched/detsched.h",
	}
	for _, c := range candidates {
		if abs, err := filepath.Abs(c); err == nil {
			if st, err := os.Stat(abs); err == nil && !st.IsDir() {
				return abs, true
			}
		}
	}
	return "", false
}

// DetschedFlavor inspects detsched.h text to identify its symbol prefix:
// "eg_ds" (in-process handoff draft) or "eg_det" (kernelfuzz 3E4A7636 design).
func DetschedFlavor(headerBytes []byte) string {
	s := string(headerBytes)
	if strings.Contains(s, "eg_det_run") || strings.Contains(s, "eg_det_launch") {
		return "eg_det"
	}
	if strings.Contains(s, "eg_ds_run_launch") {
		return "eg_ds"
	}
	return "unknown"
}

// HazardHeaderPath locates hazard.h in the repository without editing it.
func HazardHeaderPath() (string, bool) {
	if p := os.Getenv("EMUCONF_HAZARD_H"); p != "" {
		if st, err := os.Stat(p); err == nil && !st.IsDir() {
			return p, true
		}
		return "", false
	}
	if abs, err := filepath.Abs("../../../nn/hostemu/hazard.h"); err == nil {
		if st, err := os.Stat(abs); err == nil && !st.IsDir() {
			return abs, true
		}
	}
	return "", false
}

// WritePatchedHeaders writes all required headers into scratch dir, applying
// plant (if non-nil) ONLY to the scratch copy. It returns an error if any
// patch target does not match exactly once, preventing silent no-op plants.
func WritePatchedHeaders(dir, detschedPath string, plant *PlantSpec) error {
	if err := hostemu.WriteHeaders(dir); err != nil {
		return fmt.Errorf("write hostemu headers: %w", err)
	}
	if hp, ok := HazardHeaderPath(); ok {
		b, err := os.ReadFile(hp)
		if err != nil {
			return fmt.Errorf("read hazard.h: %w", err)
		}
		if err := os.WriteFile(filepath.Join(dir, "hazard.h"), b, 0o644); err != nil {
			return fmt.Errorf("write scratch hazard.h: %w", err)
		}
	}
	if detschedPath != "" {
		b, err := os.ReadFile(detschedPath)
		if err != nil {
			return fmt.Errorf("read detsched.h: %w", err)
		}
		if err := os.WriteFile(filepath.Join(dir, "detsched.h"), b, 0o644); err != nil {
			return fmt.Errorf("write scratch detsched.h: %w", err)
		}
	}
	if plant == nil {
		return nil
	}
	targetFile := filepath.Join(dir, plant.Header)
	raw, err := os.ReadFile(targetFile)
	if err != nil {
		return fmt.Errorf("plant %s: read %s: %w", plant.ID, plant.Header, err)
	}
	s := string(raw)
	for i, p := range plant.Patches {
		n := strings.Count(s, p.Target)
		if n != 1 {
			return fmt.Errorf("plant %s patch %d in %s: matched %d times, want 1", plant.ID, i, plant.Header, n)
		}
		s = strings.Replace(s, p.Target, p.Replacement, 1)
	}
	if s == string(raw) {
		return fmt.Errorf("plant %s: patch produced no change in %s", plant.ID, plant.Header)
	}
	return os.WriteFile(targetFile, []byte(s), 0o644)
}

// LookupPlant finds a PlantSpec by ID.
func LookupPlant(id string) (*PlantSpec, bool) {
	for i := range PlantCatalog {
		if PlantCatalog[i].ID == id {
			return &PlantCatalog[i], true
		}
	}
	return nil, false
}

// A pragma can't disable contraction on a host that already rounds twice.
// Probe the compiler's plain expression once, then use the opposite policy
// for the whole corpus. The volatile input keeps the probe out of the
// constant folder. The rounded product cancels exactly, while FMA gives 2^-24.
const flipContraction = `
#define EMUCONF_FLIP_CONTRACTION 1
inline float eg_plant_plain_mad(float a, float b, float c) {
    static const bool contracts = [] {
        volatile float x = 0x1.001p0f;
        return x * x - 0x1.002p0f != 0;
    }();
    if (!contracts) return std::fma(a, b, c);
    volatile float product = a * b;
    return product + c;
}
`

// PlantCatalog defines the planted emulator bugs for detection-power checks.
// It includes all six bugs named in the brief (wrong cvt rounding, min/max NaN
// propagation, dropped __threadfence, reordered barrier release, lost atomic,
// wrong shfl lane) plus per-row plants for the remaining rows.
var PlantCatalog = []PlantSpec{
	// --- Family 1 plants (cudahostemu.h) ---
	{
		ID:      "P-FMA-UNFUSE",
		RowIDs:  []string{"F1-FP-FMA"},
		Runtime: "cudahostemu",
		Header:  "cudahostemu.h",
		Desc:    "replace fmaf with unfused volatile multiply-then-add",
		Patches: []HeaderPatch{{
			Target: "#include <math.h>\n",
			Replacement: "#include <math.h>\n" +
				"inline float eg_plant_unfused_fmaf(float a, float b, float c) { volatile float p = a * b; return p + c; }\n" +
				"#define fmaf(a, b, c) eg_plant_unfused_fmaf((a), (b), (c))\n",
		}},
	},
	{
		ID:      "P-FP-RN-BIAS",
		RowIDs:  []string{"F1-FP-RN"},
		Runtime: "cudahostemu",
		Header:  "cudahostemu.h",
		Desc:    "perturb __fadd_rn and __fmul_rn finite result by 1 ULP",
		Patches: []HeaderPatch{
			{
				Target:      "inline float __fmul_rn(float a, float b) { return a * b; }",
				Replacement: "inline float __fmul_rn(float a, float b) { float r = a * b; uint32_t u = __float_as_uint(r); return ((u & 0x7f800000u) == 0x7f800000u || (u & 0x7fffffffu) == 0u) ? r : __uint_as_float(u ^ 1u); }",
			},
			{
				Target:      "inline float __fadd_rn(float a, float b) { return a + b; }",
				Replacement: "inline float __fadd_rn(float a, float b) { float r = a + b; uint32_t u = __float_as_uint(r); return ((u & 0x7f800000u) == 0x7f800000u || (u & 0x7fffffffu) == 0u) ? r : __uint_as_float(u ^ 1u); }",
			},
		},
	},
	{
		ID:      "P-FP-PLAIN-CONTRACT",
		RowIDs:  []string{"F1-FP-PLAIN"},
		Runtime: "cudahostemu",
		Header:  "cudahostemu.h",
		Desc:    "reverse the host's contraction policy for plain a*b+c",
		Patches: []HeaderPatch{{
			Target:      "#include <math.h>\n",
			Replacement: "#include <math.h>\n" + flipContraction,
		}},
	},
	{
		ID:      "P-CVT-BF16-RZ",
		RowIDs:  []string{"F1-CVT-BF16", "F3-CVT-PACK"},
		Runtime: "cudahostemu",
		Header:  "cudahostemu.h",
		Desc:    "wrong rounding mode (truncate RZ instead of RN-even) in f32->bf16",
		Patches: []HeaderPatch{
			{
				Target:      "    if ((u & 0x7fffffffu) > 0x7f800000u) return 0x7fc0 | ((u >> 16) & 0x8000);\n    u += 0x7fffu + ((u >> 16) & 1u);",
				Replacement: "    if ((u & 0x7fffffffu) > 0x7f800000u) return 0x7fc0 | ((u >> 16) & 0x8000);\n    // planted: RZ truncation",
			},
			{
				Target:      "    if ((u & 0x7fffffffu) > 0x7f800000u) return {0x7fc0};\n    u += 0x7fffu + ((u >> 16) & 1u);",
				Replacement: "    if ((u & 0x7fffffffu) > 0x7f800000u) return {0x7fc0};\n    // planted: RZ truncation",
			},
		},
	},
	{
		ID:      "P-CVT-F16-RZ",
		RowIDs:  []string{"F1-CVT-F16"},
		Runtime: "cudahostemu",
		Header:  "cudahostemu.h",
		Desc:    "wrong rounding mode (truncate RZ instead of RN-even) in eg_emu_f32_to_f16",
		Patches: []HeaderPatch{{
			Target:      "    if (rem > 0x1000u || (rem == 0x1000u && (r & 1u))) ++r;",
			Replacement: "    (void)rem; // planted: RZ truncation",
		}},
	},
	{
		ID:      "P-CVT-E4M3-RZ",
		RowIDs:  []string{"F1-CVT-E4M3"},
		Runtime: "cudahostemu",
		Header:  "cudahostemu.h",
		Desc:    "wrong rounding mode (truncate RZ instead of RN-even) in eg_emu_f32_to_e4m3",
		Patches: []HeaderPatch{{
			Target:      "    if (rem > 0x80000u || (rem == 0x80000u && (m & 1u))) {\n        if (++m == 8) { m = 0; ++e; }\n    }",
			Replacement: "    (void)rem; // planted: RZ truncation",
		}},
	},
	{
		ID:      "P-CVT-FP4-LUT",
		RowIDs:  []string{"F1-CVT-FP4"},
		Runtime: "cudahostemu",
		Header:  "cudahostemu.h",
		Desc:    "corrupt e2m1 decode table entry 3 (1.5f -> 1.25f)",
		Patches: []HeaderPatch{{
			Target:      "    static constexpr float grid[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};",
			Replacement: "    static constexpr float grid[8] = {0.0f, 0.5f, 1.0f, 1.25f, 2.0f, 3.0f, 4.0f, 6.0f};",
		}},
	},
	{
		ID:      "P-CVT-INT-RZ",
		RowIDs:  []string{"F1-CVT-INT"},
		Runtime: "cudahostemu",
		Header:  "cudahostemu.h",
		Desc:    "wrong rounding mode (truncate RZ instead of RN) in __float2int_rn",
		Patches: []HeaderPatch{{
			Target:      "inline int __float2int_rn(float x) { return (int)std::nearbyint(x); }",
			Replacement: "inline int __float2int_rn(float x) { return (int)x; }",
		}},
	},
	{
		ID:      "P-MINMAX-NAN",
		RowIDs:  []string{"F1-MINMAX", "F1-MINMAX-UNQUAL"},
		Runtime: "cudahostemu",
		Header:  "cudahostemu.h",
		Desc:    "propagate NaN from first operand in fminf/fmaxf and invert NaN behavior in unqualified float min/max",
		Patches: []HeaderPatch{{
			Target: "using std::min; using std::max;",
			Replacement: "using std::min; using std::max;\n" +
				"inline float eg_plant_fminf(float a, float b) { return std::isnan(a) ? a : std::fmin(a, b); }\n" +
				"inline float eg_plant_fmaxf(float a, float b) { return std::isnan(a) ? a : std::fmax(a, b); }\n" +
				"inline float min(float a, float b) { return std::fmin(a, b); }\n" +
				"inline float max(float a, float b) { return std::fmax(a, b); }\n" +
				"#define fminf(a, b) eg_plant_fminf((a), (b))\n" +
				"#define fmaxf(a, b) eg_plant_fmaxf((a), (b))",
		}},
	},
	{
		ID:      "P-INT-PERM",
		RowIDs:  []string{"F1-INT"},
		Runtime: "cudahostemu",
		Header:  "cudahostemu.h",
		Desc:    "shift byte index by +1 in __byte_perm and toggle bit 0 of __popc",
		Patches: []HeaderPatch{
			{
				Target:      "inline int __popc(unsigned v) { return __builtin_popcount(v); }",
				Replacement: "inline int __popc(unsigned v) { return __builtin_popcount(v) ^ (v == 0xffffffffu ? 1 : 0); }",
			},
			{
				Target:      "    for (int i = 0; i < 4; ++i) r |= (uint32_t)bytes[(s >> (4 * i)) & 7u] << (8 * i);",
				Replacement: "    for (int i = 0; i < 4; ++i) r |= (uint32_t)bytes[((s >> (4 * i)) + 1u) & 7u] << (8 * i);",
			},
		},
	},
	{
		ID:      "P-SHFL-LANE",
		RowIDs:  []string{"F1-SHFL", "F3-WARPCOLL"},
		Runtime: "cudahostemu",
		Header:  "cudahostemu.h",
		Desc:    "wrong shuffle source lane ((src+1)&31) in both fiber and thread paths",
		Patches: []HeaderPatch{
			{
				Target:      "        uint64_t got = w->val[slot][src & 31];",
				Replacement: "        uint64_t got = w->val[slot][(src + 1) & 31];",
			},
			{
				Target:      "    uint64_t got = w->div_val[src & 31];",
				Replacement: "    uint64_t got = w->div_val[(src + 1) & 31];",
			},
		},
	},
	{
		ID:      "P-VOTE-MASK",
		RowIDs:  []string{"F1-VOTE", "F3-WARPCOLL"},
		Runtime: "cudahostemu",
		Header:  "cudahostemu.h",
		Desc:    "drop lane 31 from __ballot_sync mask in both fiber and thread paths",
		Patches: []HeaderPatch{
			{
				Target:      "        for (uint32_t m = eff; m; m &= m - 1) {\n            int i = __builtin_ctz(m);\n            r |= (unsigned)(w->val[slot][i] & 1) << i;\n        }",
				Replacement: "        for (uint32_t m = eff & 0x7fffffffu; m; m &= m - 1) {\n            int i = __builtin_ctz(m);\n            r |= (unsigned)(w->val[slot][i] & 1) << i;\n        }",
			},
			{
				Target:      "    for (uint32_t m = eff; m; m &= m - 1) {\n        int i = __builtin_ctz(m);\n        r |= (unsigned)(w->div_val[i] & 1) << i;\n    }",
				Replacement: "    for (uint32_t m = eff & 0x7fffffffu; m; m &= m - 1) {\n        int i = __builtin_ctz(m);\n        r |= (unsigned)(w->div_val[i] & 1) << i;\n    }",
			},
		},
	},
	{
		ID:      "P-ATOMIC-LOST",
		RowIDs:  []string{"F1-ATOMICS", "L20", "L21", "L22", "F3-ATOMIC"},
		Runtime: "cudahostemu",
		Header:  "cudahostemu.h",
		Desc:    "drop mutex and split read-modify-write in atomicAdd so concurrent updates are lost",
		Patches: []HeaderPatch{{
			Target: "template <typename T> T atomicAdd(T* p, T v) {\n" +
				"    eg_emu_sched_point();\n" +
				"    std::lock_guard<std::mutex> lock(eg_emu_atomic_mu);\n" +
				"    if constexpr (std::is_integral_v<T>) {\n" +
				"        return std::atomic_ref<T>(*p).fetch_add(v, std::memory_order_acq_rel);\n" +
				"    } else {\n" +
				"        T old = *p;\n" +
				"        *p = old + v;\n" +
				"        return old;\n" +
				"    }\n" +
				"}",
			Replacement: `#define EMUCONF_SPLIT_ATOMIC_ADD 1
template <typename T> T atomicAdd(T* p, T v, std::barrier<>* loaded = nullptr) {
    eg_emu_sched_point();
    std::atomic_ref<T> a(*p);
    T old = a.load(std::memory_order_relaxed);
    if (loaded) {
        loaded->arrive_and_wait();
    } else {
        std::this_thread::yield();
        std::this_thread::sleep_for(std::chrono::microseconds(20));
    }
    a.store(old + v, std::memory_order_relaxed);
    return old;
}`,
		}},
	},
	{
		ID:      "P-FASTMATH-ULP",
		RowIDs:  []string{"F1-FASTMATH", "F3-ROPE", "F3-NORM-FP32"},
		Runtime: "cudahostemu",
		Header:  "cudahostemu.h",
		Desc:    "inject gross error into __expf, rsqrtf, and sincosf",
		Patches: []HeaderPatch{
			{
				Target:      "inline float __expf(float x) { return std::exp(x); }",
				Replacement: "inline float __expf(float x) { return std::exp(x) * 1.001f; }",
			},
			{
				Target:      "inline float rsqrtf(float x) { return 1.0f / std::sqrt(x); }",
				Replacement: "inline float rsqrtf(float x) { return (1.0f / std::sqrt(x)) * 1.001f; }",
			},
			{
				Target:      "inline void sincosf(float x, float* s, float* c) { *s = std::sin(x); *c = std::cos(x); }",
				Replacement: "inline void sincosf(float x, float* s, float* c) { *s = std::sin(x) + 0.01f; *c = std::cos(x); }",
			},
		},
	},
	{
		ID:      "P-FENCE-DROP-HOSTEMU",
		RowIDs:  []string{"L04", "L11", "L15"},
		Runtime: "cudahostemu",
		Header:  "cudahostemu.h",
		Desc:    "drop __threadfence() (replace seq_cst fence with no-op)",
		Patches: []HeaderPatch{{
			Target:      "inline void __threadfence() { std::atomic_thread_fence(std::memory_order_seq_cst); }",
			Replacement: "inline void __threadfence() { /* planted: dropped fence */ }",
		}},
	},
	{
		ID:      "P-BARRIER-REORDER-HOSTEMU",
		RowIDs:  []string{"L24", "F3-DYNREV", "F3-STENCIL"},
		Runtime: "cudahostemu",
		Header:  "cudahostemu.h",
		Desc:    "release __syncthreads() immediately without waiting for peer threads",
		Patches: []HeaderPatch{{
			Target:      "inline void __syncthreads() {\n    eg_emu_sched_point();",
			Replacement: "inline void __syncthreads() {\n    eg_emu_sched_point();\n    if (threadIdx.x == 0) std::this_thread::sleep_for(std::chrono::microseconds(2000));\n    return; // planted: premature barrier release",
		}},
	},
	{
		ID:                   "P-SMEM-PER-WARP-HOSTEMU",
		RowIDs:               []string{"L25"},
		Runtime:              "cudahostemu",
		Header:               "cudahostemu.h",
		Desc:                 "isolate keyed __shared__ storage per warp instead of per CTA so cross-warp smem writes are invisible",
		CheckContainmentDrop: true,
		Patches: []HeaderPatch{{
			Target: "template <class A> A* eg_emu_keyed_shared(const char* key, unsigned char fill = 0) {\n" +
				"    return (A*)eg_emu_cur_block->get(key, sizeof(A), fill);\n" +
				"}",
			Replacement: "template <class A> A* eg_emu_keyed_shared(const char* key, unsigned char fill = 0) {\n" +
				"    return (A*)eg_emu_cur_block->get(std::string(key) + \":w\" + std::to_string(threadIdx.x / 32), sizeof(A), fill); // planted: per-warp smem\n" +
				"}",
		}},
	},
	{
		ID:                   "P-SERIAL-BLOCKS-HOSTEMU",
		RowIDs:               []string{"L01", "L02", "L05"},
		Runtime:              "cudahostemu",
		Header:               "cudahostemu.h",
		Desc:                 "disable EG_EMU_CONCURRENT in eg_emu_run so blocks execute serially in grid order instead of concurrently",
		CheckContainmentDrop: true,
		Patches: []HeaderPatch{{
			Target:      "    if (EG_EMU_CONCURRENT && cluster == 1) {",
			Replacement: "    if (false && EG_EMU_CONCURRENT && cluster == 1) { // planted: serialize blocks",
		}},
	},

	// --- detsched.h plants (eg_det scope-aware runtime from kernelfuzz) ---
	{
		ID:      "P-FENCE-DROP-DETSCHED",
		RowIDs:  []string{"L04", "L11", "L13", "L15"},
		Runtime: RuntimeDetsched,
		Header:  "detsched.h",
		Desc:    "drop eg_det_fence_impl acquire/release VC propagation in detsched.h",
		Patches: []HeaderPatch{{
			Target: "void eg_det_fence_impl(int mem_order, int scope, uint32_t site) {\n" +
				"    eg_det_runtime* rt = eg_det_rt;\n" +
				"    if (!rt || rt->cur_fiber < 0) return;\n" +
				"    eg_det_sched_point_impl(site);\n" +
				"    if (rt->abort_wave) return;\n" +
				"    if (!eg_det_scope_is_cta_or_wider(scope)) return;\n" +
				"\n" +
				"    eg_det_fiber* f = rt->fibers[static_cast<size_t>(rt->cur_fiber)].get();\n" +
				"    const bool is_gpu = eg_det_scope_is_gpu_or_wider(scope);\n" +
				"\n" +
				"    // Acquire fence promotes pending relaxed-read release clocks at matching scope.\n" +
				"    if (eg_det_is_acquire(mem_order)) {\n" +
				"        if (f->has_pending_acq_cta) {\n" +
				"            eg_det_vc_join(f->vc, f->pending_acq_vc_cta);\n" +
				"        }\n" +
				"        if (is_gpu && f->has_pending_acq_gpu) {\n" +
				"            eg_det_vc_join(f->vc, f->pending_acq_vc_gpu);\n" +
				"        }\n" +
				"        f->vc[static_cast<size_t>(f->id)]++;\n" +
				"    }\n" +
				"\n" +
				"    // Release fence snapshots this fiber's VC for subsequent relaxed atomic writes/RMWs.\n" +
				"    if (eg_det_is_release(mem_order)) {\n" +
				"        f->pending_rel_vc_cta = f->vc;\n" +
				"        f->has_pending_rel_cta = true;\n" +
				"        if (is_gpu) {\n" +
				"            f->pending_rel_vc_gpu = f->vc;\n" +
				"            f->has_pending_rel_gpu = true;\n" +
				"        }\n" +
				"        f->vc[static_cast<size_t>(f->id)]++;\n" +
				"    }\n" +
				"}",
			Replacement: "void eg_det_fence_impl(int mem_order, int scope, uint32_t site) {\n" +
				"    (void)mem_order; (void)scope;\n" +
				"    eg_det_sched_point_impl(site); // planted: dropped fence VC update\n" +
				"}",
		}},
	},
	{
		ID:      "P-BARRIER-REORDER-DETSCHED",
		RowIDs:  []string{"L23", "L24", "F3-DYNREV", "F3-NORM-INT", "F3-STENCIL"},
		Runtime: RuntimeDetsched,
		Header:  "detsched.h",
		Desc:    "release __syncthreads() and grid.sync() early without waiting for all fibers",
		Patches: []HeaderPatch{
			{
				Target:      "    if (blk.sync_arrived >= blk.live_threads) {",
				Replacement: "    if (blk.sync_arrived >= 1) { // planted: premature CTA barrier release",
			},
			{
				Target:      "    rt->grid_sync_waiters.push_back(f->id);",
				Replacement: "    rt->grid_sync_waiters.push_back(f->id);\n    if (rt->grid_sync_arrived >= 1) { eg_det_release_barrier(rt, rt->grid_sync_waiters, f->id); rt->grid_sync_arrived = 0; return; } // planted: premature grid barrier release",
			},
		},
	},
	{
		ID:      "P-VC-SCOPE-BLIND-DETSCHED",
		RowIDs:  []string{"L02", "L03", "L07"},
		Runtime: RuntimeDetsched,
		Header:  "detsched.h",
		Desc:    "ignore CTA vs GPU scope boundaries in detsched VC tracker so .cta acts GPU-wide",
		Patches: []HeaderPatch{
			{
				Target: "inline bool eg_det_scope_is_gpu_or_wider(int scope) {\n" +
					"    return scope == cuda::thread_scope_device ||\n" +
					"           scope == cuda::thread_scope_system;\n" +
					"}",
				Replacement: "inline bool eg_det_scope_is_gpu_or_wider(int scope) {\n" +
					"    return scope == cuda::thread_scope_block ||\n" +
					"           scope == cuda::thread_scope_device ||\n" +
					"           scope == cuda::thread_scope_system; // planted: scope-blind .cta\n" +
					"}",
			},
			{
				Target: "        case cuda::thread_scope_block:\n" +
					"            return origin_block == target_block;",
				Replacement: "        case cuda::thread_scope_block:\n" +
					"            return true; // planted: scope-blind .cta",
			},
		},
	},
	{
		ID:      "P-WEAK-CG-AS-ATOMIC-DETSCHED",
		RowIDs:  []string{"L05"},
		Runtime: RuntimeDetsched,
		Header:  "detsched.h",
		Desc:    "misclassify weak __ldcg/__stcg as relaxed.gpu atomics in detsched.h",
		Patches: []HeaderPatch{
			{
				Target:      "template <typename T> inline T __ldcg(const T* p, const char* f = __builtin_FILE(), unsigned l = __builtin_LINE()) { return eg_det_load(p, f, l); }",
				Replacement: "template <typename T> inline T __ldcg(const T* p, const char* f = __builtin_FILE(), unsigned l = __builtin_LINE()) { return cuda::atomic_ref<T, cuda::thread_scope_device>(*const_cast<T*>(p)).load(cuda::memory_order_relaxed, f, l); }",
			},
			{
				Target:      "template <typename T> inline void __stcg(T* p, T v, const char* f = __builtin_FILE(), unsigned l = __builtin_LINE()) { eg_det_store(p, v, f, l); }",
				Replacement: "template <typename T> inline void __stcg(T* p, T v, const char* f = __builtin_FILE(), unsigned l = __builtin_LINE()) { cuda::atomic_ref<T, cuda::thread_scope_device>(*p).store(v, cuda::memory_order_relaxed, f, l); }",
			},
		},
	},
	{
		ID:      "P-ACQREL-DROP-DETSCHED",
		RowIDs:  []string{"L06", "L08"},
		Runtime: RuntimeDetsched,
		Header:  "detsched.h",
		Desc:    "drop release vector-clock edges in eg_det_is_release (detsched.h)",
		Patches: []HeaderPatch{{
			Target: "inline bool eg_det_is_release(int mem_order) {\n" +
				"    return mem_order == cuda::memory_order_release ||\n" +
				"           mem_order == cuda::memory_order_acq_rel ||\n" +
				"           mem_order == cuda::memory_order_seq_cst;\n" +
				"}",
			Replacement: "inline bool eg_det_is_release(int mem_order) {\n" +
				"    (void)mem_order;\n" +
				"    return false; // planted: dropped release edges\n" +
				"}",
		}},
	},
	{
		ID:      "P-VC-RACE-SUPPRESS-DETSCHED",
		RowIDs:  []string{"L01", "L21", "L22", "L25"},
		Runtime: RuntimeDetsched,
		Header:  "detsched.h",
		Desc:    "suppress global and shared data-race hazard recording in eg_det_record_hazard",
		Patches: []HeaderPatch{{
			Target: "    uint64_t key = eg_det_mix64(kind, site_a);",
			Replacement: "    if (kind == EG_DET_HAZARD_GLOBAL_RACE || kind == EG_DET_HAZARD_SHARED_RACE) return; // planted: suppressed race detector\n" +
				"    uint64_t key = eg_det_mix64(kind, site_a);",
		}},
	},
	{
		ID:      "P-MORALLY-STRONG-DROP-DETSCHED",
		RowIDs:  []string{"L09", "L10", "L12", "L14"},
		Runtime: RuntimeDetsched,
		Header:  "detsched.h",
		Desc:    "drop PTX morally-strong classification in eg_det_morally_strong so race-free relaxed.gpu atomics falsely flag data races",
		Patches: []HeaderPatch{{
			Target: "inline bool eg_det_morally_strong(bool atomic_a, int scope_a, int block_a, int fiber_a,\n" +
				"                                  uintptr_t base_a, size_t size_a,\n" +
				"                                  bool atomic_b, int scope_b, int block_b, int fiber_b,\n" +
				"                                  uintptr_t base_b, size_t size_b) {\n" +
				"    if (!atomic_a || !atomic_b) return false;\n" +
				"    if (base_a != base_b || size_a != size_b) return false;\n" +
				"    return eg_det_scope_covers(scope_a, block_a, fiber_a, block_b, fiber_b) &&\n" +
				"           eg_det_scope_covers(scope_b, block_b, fiber_b, block_a, fiber_a);\n" +
				"}",
			Replacement: "inline bool eg_det_morally_strong(bool atomic_a, int scope_a, int block_a, int fiber_a,\n" +
				"                                  uintptr_t base_a, size_t size_a,\n" +
				"                                  bool atomic_b, int scope_b, int block_b, int fiber_b,\n" +
				"                                  uintptr_t base_b, size_t size_b) {\n" +
				"    (void)atomic_a; (void)scope_a; (void)block_a; (void)fiber_a; (void)base_a; (void)size_a;\n" +
				"    (void)atomic_b; (void)scope_b; (void)block_b; (void)fiber_b; (void)base_b; (void)size_b;\n" +
				"    return false; // planted: drop morally-strong atomic exemption\n" +
				"}",
		}},
	},
	// --- hazard.h plants (cudahostemu-hazard sanitizer) ---
	{
		ID:      "P-HAZARD-BARRIER-EPOCH",
		RowIDs:  []string{"L24"},
		Runtime: RuntimeHostemuHazard,
		Header:  "hazard.h",
		Desc:    "drop the happens-before join at __syncthreads() in hazard.h",
		Patches: []HeaderPatch{{
			Target: "        if (hb) {\n" +
				"            hb->check_wgmma_uniformity(\"__syncthreads\");\n" +
				"            eg_emu_hb_join_all(eg_emu_cur_hc, hb->sync_parts);\n" +
				"        }",
			Replacement: "        if (hb) {\n" +
				"            hb->check_wgmma_uniformity(\"__syncthreads\");\n" +
				"            hb->sync_parts.clear(); // planted: dropped join\n" +
				"        }",
		}},
	},
	{
		ID:      "P-HAZARD-SMEM-SUPPRESS",
		RowIDs:  []string{"L25"},
		Runtime: RuntimeHostemuHazard,
		Header:  "hazard.h",
		Desc:    "suppress shared_memory_race recording in hazard.h eg_emu_record_hazard",
		Patches: []HeaderPatch{{
			Target: "inline void eg_emu_record_hazard(const char* kind, int cta, int thread, int peer_tid, int offset, const std::string& detail,\n" +
				"                                 const std::string& tags = \"\") {\n" +
				"    std::lock_guard<std::mutex> lock(eg_emu_hazard_mu);",
			Replacement: "inline void eg_emu_record_hazard(const char* kind, int cta, int thread, int peer_tid, int offset, const std::string& detail,\n" +
				"                                 const std::string& tags = \"\") {\n" +
				"    if (std::strcmp(kind, \"shared_memory_race\") == 0) return; // planted: suppressed smem race\n" +
				"    std::lock_guard<std::mutex> lock(eg_emu_hazard_mu);",
		}},
	},
	{
		ID:      "P-ATOMIC-LOST-DETSCHED",
		RowIDs:  []string{"F1-ATOMICS", "L20", "F3-ATOMIC", "F3-NORM-INT"},
		Runtime: RuntimeDetsched,
		Header:  "detsched.h",
		Desc:    "yield between load and store in eg_det_atomic_rmw and atomic_ref::fetch_add so updates are lost",
		Patches: []HeaderPatch{
			{
				Target:      "    T old = *p;\n    T next = fn(old);\n    *p = next;",
				Replacement: "    T old = *p;\n    eg_det_sched_point_impl(site); // planted: split atomic RMW\n    T next = fn(old);\n    *p = next;",
			},
			{
				Target:      "        T old = *ptr_;\n        T next = old + v;\n        *ptr_ = next;",
				Replacement: "        T old = *ptr_;\n        eg_det_sched_point_impl(site); // planted: split atomic_ref fetch_add RMW\n        T next = old + v;\n        *ptr_ = next;",
			},
		},
	},
	{
		ID:      "P-COH-READ-DETSCHED",
		RowIDs:  []string{"L16", "L17", "L18"},
		Runtime: RuntimeDetsched,
		Header:  "detsched.h",
		Desc:    "inject alternating stale coherence read (val -> val-1) in detsched.h atomic_ref::load",
		Patches: []HeaderPatch{{
			Target: "        eg_det_track_access_impl(ptr_, sizeof(T), true, false, true,\n" +
				"                                 static_cast<int>(order), static_cast<int>(Scope), site);\n" +
				"        T val = *ptr_;\n" +
				"        eg_det_watch_observe_impl(ptr_, sizeof(T), true, false, site);\n" +
				"        return val;",
			Replacement: "        eg_det_track_access_impl(ptr_, sizeof(T), true, false, true,\n" +
				"                                 static_cast<int>(order), static_cast<int>(Scope), site);\n" +
				"        T val = *ptr_;\n" +
				"        eg_det_watch_observe_impl(ptr_, sizeof(T), true, false, site);\n" +
				"        if constexpr (std::is_integral_v<T>) { static int stale_n = 0; if (val > static_cast<T>(0) && ((++stale_n) & 1)) return static_cast<T>(val - 1); } // planted: stale coherence read\n" +
				"        return val;",
		}},
	},
	{
		ID:      "P-COH-WRITE-DETSCHED",
		RowIDs:  []string{"L19"},
		Runtime: RuntimeDetsched,
		Header:  "detsched.h",
		Desc:    "drop CoWW overwrite (store 2 over 1) in detsched.h atomic_ref::store",
		Patches: []HeaderPatch{{
			Target: "        eg_det_track_access_impl(ptr_, sizeof(T), false, true, true,\n" +
				"                                 static_cast<int>(order), static_cast<int>(Scope), site);\n" +
				"        const bool changed = (std::memcmp(ptr_, &v, sizeof(T)) != 0);\n" +
				"        *ptr_ = v;",
			Replacement: "        eg_det_track_access_impl(ptr_, sizeof(T), false, true, true,\n" +
				"                                 static_cast<int>(order), static_cast<int>(Scope), site);\n" +
				"        if constexpr (std::is_integral_v<T>) { if (v == static_cast<T>(2) && *ptr_ == static_cast<T>(1)) return; } // planted: dropped CoWW overwrite\n" +
				"        const bool changed = (std::memcmp(ptr_, &v, sizeof(T)) != 0);\n" +
				"        *ptr_ = v;",
		}},
	},
	{
		ID:      "P-FMA-UNFUSE-DETSCHED",
		RowIDs:  []string{"F1-FP-FMA"},
		Runtime: RuntimeDetsched,
		Header:  "detsched.h",
		Desc:    "replace fmaf with unfused volatile multiply-then-add in detsched.h",
		Patches: []HeaderPatch{{
			Target: "#include <cmath>\n",
			Replacement: "#include <cmath>\n" +
				"inline float eg_plant_unfused_fmaf(float a, float b, float c) { volatile float p = a * b; return p + c; }\n" +
				"#define fmaf(a, b, c) eg_plant_unfused_fmaf((a), (b), (c))\n",
		}},
	},
	{
		ID:      "P-FP-RN-BIAS-DETSCHED",
		RowIDs:  []string{"F1-FP-RN"},
		Runtime: RuntimeDetsched,
		Header:  "detsched.h",
		Desc:    "perturb __fmul_rn and __fadd_rn finite result by 1 ULP in detsched.h",
		Patches: []HeaderPatch{
			{
				Target:      "inline float __fmul_rn(float a, float b) { return a * b; }",
				Replacement: "inline float __fmul_rn(float a, float b) { float r = a * b; uint32_t u = __float_as_uint(r); return ((u & 0x7f800000u) == 0x7f800000u || (u & 0x7fffffffu) == 0u) ? r : __uint_as_float(u ^ 1u); }",
			},
			{
				Target:      "inline float __fadd_rn(float a, float b) { return a + b; }",
				Replacement: "inline float __fadd_rn(float a, float b) { float r = a + b; uint32_t u = __float_as_uint(r); return ((u & 0x7f800000u) == 0x7f800000u || (u & 0x7fffffffu) == 0u) ? r : __uint_as_float(u ^ 1u); }",
			},
		},
	},
	{
		ID:      "P-FP-PLAIN-CONTRACT-DETSCHED",
		RowIDs:  []string{"F1-FP-PLAIN"},
		Runtime: RuntimeDetsched,
		Header:  "detsched.h",
		Desc:    "reverse the host's contraction policy for plain a*b+c in detsched.h",
		Patches: []HeaderPatch{{
			Target:      "#include <cmath>\n",
			Replacement: "#include <cmath>\n" + flipContraction,
		}},
	},
	{
		ID:      "P-CVT-INT-RZ-DETSCHED",
		RowIDs:  []string{"F1-CVT-INT"},
		Runtime: RuntimeDetsched,
		Header:  "detsched.h",
		Desc:    "wrong rounding mode (truncate RZ instead of RN) in detsched.h __float2int_rn",
		Patches: []HeaderPatch{{
			Target:      "inline int __float2int_rn(float x) { return static_cast<int>(std::nearbyint(x)); }",
			Replacement: "inline int __float2int_rn(float x) { return static_cast<int>(x); }",
		}},
	},
	{
		ID:      "P-MINMAX-NAN-DETSCHED",
		RowIDs:  []string{"F1-MINMAX", "F1-MINMAX-UNQUAL"},
		Runtime: RuntimeDetsched,
		Header:  "detsched.h",
		Desc:    "propagate NaN from first operand in fminf/fmaxf and alter unqualified float min/max in detsched.h",
		Patches: []HeaderPatch{{
			Target: "using std::max;\nusing std::min;",
			Replacement: "using std::max;\nusing std::min;\n" +
				"inline float eg_plant_fminf(float a, float b) { return std::isnan(a) ? a : std::fmin(a, b); }\n" +
				"inline float eg_plant_fmaxf(float a, float b) { return std::isnan(a) ? a : std::fmax(a, b); }\n" +
				"inline float min(float a, float b) { return std::fmin(a, b); }\n" +
				"inline float max(float a, float b) { return std::fmax(a, b); }\n" +
				"#define fminf(a, b) eg_plant_fminf((a), (b))\n" +
				"#define fmaxf(a, b) eg_plant_fmaxf((a), (b))",
		}},
	},
	{
		ID:      "P-INT-POPC-DETSCHED",
		RowIDs:  []string{"F1-INT"},
		Runtime: RuntimeDetsched,
		Header:  "detsched.h",
		Desc:    "corrupt __popc(0xffffffffu) in detsched.h",
		Patches: []HeaderPatch{{
			Target:      "inline int __popc(unsigned v) { return __builtin_popcount(v); }",
			Replacement: "inline int __popc(unsigned v) { return __builtin_popcount(v) ^ (v == 0xffffffffu ? 1 : 0); }",
		}},
	},
	{
		ID:      "P-FASTMATH-ULP-DETSCHED",
		RowIDs:  []string{"F1-FASTMATH", "F3-NORM-FP32", "F3-ROPE"},
		Runtime: RuntimeDetsched,
		Header:  "detsched.h",
		Desc:    "inject gross error into __expf, rsqrtf, and sinf in detsched.h",
		Patches: []HeaderPatch{
			{
				Target:      "inline float __expf(float x) { return std::exp(x); }",
				Replacement: "inline float __expf(float x) { return std::exp(x) * 1.001f; }\ninline float eg_plant_sinf(float x) { return std::sin(x) + 0.01f; }\n#define sinf(x) eg_plant_sinf((x))",
			},
			{
				Target:      "inline float rsqrtf(float x) { return 1.0f / std::sqrt(x); }",
				Replacement: "inline float rsqrtf(float x) { return (1.0f / std::sqrt(x)) * 1.001f; }",
			},
		},
	},
}
