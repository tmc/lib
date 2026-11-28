package tcgen05

import (
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/isa/ptx"
	"github.com/tmc/lib/nvidia/x/nn/hostemu"
)

const clcSkewedNativeEnv = "TCGEN05_CLC_SKEWED_NATIVE"

type clcSkewedNativeGateClosedError struct{}

func (clcSkewedNativeGateClosedError) Error() string {
	return "tcgen05: skewed MoE CLC native gate is closed: TCGEN05_CLC_SKEWED_NATIVE=1 unset"
}

func (clcSkewedNativeGateClosedError) Unwrap() error {
	return cuda.ErrHardwarePending
}

var errCLCSkewedNativeGateClosed error = clcSkewedNativeGateClosedError{}

func checkCLCSkewedNativeGate(getenv func(string) string) error {
	if getenv(clcSkewedNativeEnv) != "1" {
		return errCLCSkewedNativeGateClosed
	}
	lockHeld := strings.TrimSpace(getenv("GPU_LOCK_HELD"))
	if lockHeld == "" || lockHeld == "0" {
		return fmt.Errorf("tcgen05: %s=1 requires GPU_LOCK_HELD=1 (or gpu-lock holder pid)", clcSkewedNativeEnv)
	}
	return nil
}

func requireCLCSkewedNative(t *testing.T) {
	t.Helper()
	err := checkCLCSkewedNativeGate(os.Getenv)
	if errors.Is(err, cuda.ErrHardwarePending) {
		t.Skip("native qualification pending: set TCGEN05_CLC_SKEWED_NATIVE=1 to run skewed grouped-MoE CLC A/B")
	}
	if err != nil {
		t.Fatal(err)
	}
}

type skewedMoEConfig struct {
	NumTiles   int
	NumExperts int
	ZipfS      float64
	BaseIters  uint32
	MaxRatio   uint32
}

type skewedMoETable struct {
	Config      skewedMoEConfig
	TileExpert  []uint32
	TileWork    []uint32
	ExpertTiles []int
	ExpertWork  []uint64
	TotalWork   uint64
}

// buildSkewedMoETable constructs a deterministic grouped-MoE tile-work table
// across NumExperts experts with heavy Zipf skew matching C32 routing where a
// handful of hot experts dominate both tile count and per-tile K-work (up to
// MaxRatio x heavier than cold experts).
func buildSkewedMoETable(cfg skewedMoEConfig) skewedMoETable {
	weights := make([]float64, cfg.NumExperts)
	var sumW float64
	for r := 0; r < cfg.NumExperts; r++ {
		w := 1.0 / math.Pow(float64(r+1), cfg.ZipfS)
		weights[r] = w
		sumW += w
	}

	// Assign at least 1 tile per expert, then distribute remaining tiles by
	// largest-remainder (Hamilton) method according to Zipf weights.
	rankTiles := make([]int, cfg.NumExperts)
	rem := cfg.NumTiles - cfg.NumExperts
	type fracItem struct {
		rank int
		frac float64
	}
	fracs := make([]fracItem, cfg.NumExperts)
	assigned := 0
	for r := 0; r < cfg.NumExperts; r++ {
		rankTiles[r] = 1
		exact := float64(rem) * weights[r] / sumW
		whole := int(math.Floor(exact))
		rankTiles[r] += whole
		assigned += whole
		fracs[r] = fracItem{rank: r, frac: exact - float64(whole)}
	}
	slices.SortFunc(fracs, func(a, b fracItem) int {
		if a.frac > b.frac {
			return -1
		}
		if a.frac < b.frac {
			return 1
		}
		return a.rank - b.rank
	})
	for i := 0; i < rem-assigned; i++ {
		rankTiles[fracs[i].rank]++
	}

	// Map popularity rank r -> physical expert ID with a coprime stride so hot
	// experts land across wave boundaries in grouped-MoE expert-ID order.
	expertTiles := make([]int, cfg.NumExperts)
	expertIters := make([]uint32, cfg.NumExperts)
	wMax, wMin := weights[0], weights[cfg.NumExperts-1]
	for r := 0; r < cfg.NumExperts; r++ {
		eid := (r*17 + 5) % cfg.NumExperts
		expertTiles[eid] = rankTiles[r]
		norm := (weights[r] - wMin) / (wMax - wMin)
		// Concentrate 8x-16x heavy tiles in the hottest experts while keeping
		// the cold bulk near 1x BaseIters so max/median exceeds 8x.
		mult := 1.0 + float64(cfg.MaxRatio-1)*math.Pow(norm, 2.0)
		iters := uint32(math.Round(float64(cfg.BaseIters) * mult))
		if iters < cfg.BaseIters {
			iters = cfg.BaseIters
		}
		expertIters[eid] = iters
	}

	tileExpert := make([]uint32, 0, cfg.NumTiles)
	tileWork := make([]uint32, 0, cfg.NumTiles)
	expertWork := make([]uint64, cfg.NumExperts)
	var totalWork uint64
	for eid := 0; eid < cfg.NumExperts; eid++ {
		for k := 0; k < expertTiles[eid]; k++ {
			tileExpert = append(tileExpert, uint32(eid))
			tileWork = append(tileWork, expertIters[eid])
			expertWork[eid] += uint64(expertIters[eid])
			totalWork += uint64(expertIters[eid])
		}
	}

	return skewedMoETable{
		Config:      cfg,
		TileExpert:  tileExpert,
		TileWork:    tileWork,
		ExpertTiles: expertTiles,
		ExpertWork:  expertWork,
		TotalWork:   totalWork,
	}
}

func (tab skewedMoETable) summary() (minW, medW, p99W, maxW uint32, top4Share float64) {
	sortedW := slices.Clone(tab.TileWork)
	slices.Sort(sortedW)
	n := len(sortedW)
	minW = sortedW[0]
	medW = sortedW[n/2]
	p99Idx := (n*99 - 1) / 100
	if p99Idx < 0 {
		p99Idx = 0
	}
	p99W = sortedW[p99Idx]
	maxW = sortedW[n-1]

	sortedE := slices.Clone(tab.ExpertWork)
	slices.SortFunc(sortedE, func(a, b uint64) int {
		if a > b {
			return -1
		}
		if a < b {
			return 1
		}
		return 0
	})
	var top4 uint64
	for i := 0; i < min(4, len(sortedE)); i++ {
		top4 += sortedE[i]
	}
	top4Share = float64(top4) / float64(tab.TotalWork)
	return minW, medW, p99W, maxW, top4Share
}

// skewedMoETileReference computes the exact integer reduction output for tile t
// matching the device kernel's per-lane dot-product accumulation.
func skewedMoETileReference(tile, expert, iters uint32, threads int) uint32 {
	var total uint32
	for lane := uint32(0); lane < uint32(threads); lane++ {
		var acc uint32
		for k := uint32(0); k < iters; k++ {
			a := (k ^ (lane*13 + tile + expert*7)) & 255
			b := ((k >> 3) + tile*17 + expert*31 + lane) & 255
			acc += a * b
		}
		total += acc
	}
	return total
}

func u32SliceToBytes(s []uint32) []byte {
	b := make([]byte, len(s)*4)
	for i, v := range s {
		binary.LittleEndian.PutUint32(b[i*4:], v)
	}
	return b
}

func bytesToU32Slice(b []byte) []uint32 {
	s := make([]uint32, len(b)/4)
	for i := range s {
		s[i] = binary.LittleEndian.Uint32(b[i*4:])
	}
	return s
}

const clcSkewedHostEmuKernel = `
__global__ void clc_skewed_moe_hostemu(
    int total_tiles,
    const uint32_t* __restrict__ tile_expert,
    const uint32_t* __restrict__ tile_work,
    uint32_t* __restrict__ out,
    uint32_t* __restrict__ visits) {
    constexpr int THREADS = 32;
    __shared__ uint4 clc_response;
    __shared__ uint64_t clc_mbar;
    __shared__ int clc_next_tile;
    __shared__ uint32_t lane_sum[THREADS];

    const int lane = (int)threadIdx.x;
    if (lane == 0) {
        eg_clc_mbar_init(&clc_mbar, 1);
    }
    __syncthreads();

    uint32_t clc_phase = 0;
    for (int tile = (int)blockIdx.x; tile < total_tiles; ) {
        if (lane == 0) {
            eg_clc_try_cancel_async(&clc_response, &clc_mbar);
        }

        const uint32_t expert = tile_expert[tile];
        const uint32_t iters = tile_work[tile];
        uint32_t acc = 0;
        for (uint32_t k = 0; k < iters; ++k) {
            const uint32_t a = (k ^ ((uint32_t)lane * 13u + (uint32_t)tile + expert * 7u)) & 255u;
            const uint32_t b = ((k >> 3) + (uint32_t)tile * 17u + expert * 31u + (uint32_t)lane) & 255u;
            acc += a * b;
        }
        lane_sum[lane] = acc;
        __syncthreads();
        for (int stride = THREADS / 2; stride > 0; stride /= 2) {
            if (lane < stride) {
                lane_sum[lane] += lane_sum[lane + stride];
            }
            __syncthreads();
        }

        if (lane == 0) {
            out[tile] = lane_sum[0];
            visits[tile] += 1u;
#ifdef EG_EMU
            eg_emu_clc_record_tile(tile);
#endif
            eg_clc_wait(&clc_mbar, clc_phase);
            clc_phase ^= 1u;
            if (eg_clc_query_is_canceled(clc_response)) {
                clc_next_tile = (int)eg_clc_query_first_ctaid_x(clc_response);
            } else {
                clc_next_tile = total_tiles;
            }
        }
        __syncthreads();
        tile = clc_next_tile;
        __syncthreads();
    }
}
`

// clcSkewedMoEPTX is the sm_103a PTX representation of the CLC work-stealing
// loop structure used for host-side PTX parsing, opcode, and architecture
// validation.
const clcSkewedMoEPTX = `.version 8.8
.target sm_103a
.address_size 64

.visible .entry clc_skewed_moe_tile(
    .param .u32 p_total_tiles
)
{
    .shared .align 16 .b8 clc_response[16];
    .shared .align 8 .b64 clc_mbar;
    .shared .align 4 .b32 clc_next_tile;
    .reg .pred %p<4>;
    .reg .b32 %r<10>;
    .reg .b64 %rd<4>;
    .reg .b128 %rq<2>;

    ld.param.u32 %r0, [p_total_tiles];
    mov.u32 %r1, %tid.x;
    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, 0;
    mov.u32 %r4, clc_response;
    mov.u32 %r5, clc_mbar;
    setp.eq.u32 %p0, %r1, 0;
    @!%p0 bra L_INIT_DONE;
    mbarrier.init.shared::cta.b64 [%r5], 1;
    fence.proxy.async.shared::cta;
L_INIT_DONE:
    bar.sync 0;

L_TILE_LOOP:
    setp.ge.u32 %p1, %r2, %r0;
    @%p1 bra L_EXIT;
    @!%p0 bra L_SKIP_CANCEL;
    mbarrier.arrive.expect_tx.shared::cta.b64 %rd0, [%r5], 16;
    clusterlaunchcontrol.try_cancel.async.shared::cta.mbarrier::complete_tx::bytes.b128 [%r4], [%r5];
L_SKIP_CANCEL:
    bar.sync 0;
    @!%p0 bra L_WAIT_DONE;
L_MBAR_WAIT:
    mbarrier.try_wait.parity.shared::cta.b64 %p2, [%r5], %r3;
    @!%p2 bra L_MBAR_WAIT;
    fence.proxy.async.shared::cta;
    ld.shared.u64 %rd1, [%r4];
    ld.shared.u64 %rd2, [%r4+8];
    mov.b128 %rq0, {%rd1, %rd2};
    clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 %p3, %rq0;
    mov.u32 %r6, %r0;
    @%p3 clusterlaunchcontrol.query_cancel.get_first_ctaid::x.b32.b128 %r6, %rq0;
    fence.proxy.async.shared::cta;
    st.shared.u32 [clc_next_tile], %r6;
    xor.b32 %r3, %r3, 1;
L_WAIT_DONE:
    bar.sync 0;
    ld.shared.u32 %r2, [clc_next_tile];
    bar.sync 0;
    bra L_TILE_LOOP;

L_EXIT:
    ret;
}
`

func TestCLCSkewedMoEHostEmu(t *testing.T) {
	t.Run("closed_gate", func(t *testing.T) {
		if err := checkCLCSkewedNativeGate(func(string) string { return "" }); !errors.Is(err, cuda.ErrHardwarePending) {
			t.Fatalf("closed gate = %v, want ErrHardwarePending", err)
		}
		noLock := func(k string) string {
			if k == clcSkewedNativeEnv {
				return "1"
			}
			return ""
		}
		if err := checkCLCSkewedNativeGate(noLock); err == nil || errors.Is(err, cuda.ErrHardwarePending) {
			t.Fatalf("open gate without GPU_LOCK_HELD = %v, want non-pending error", err)
		}
		for _, lockVal := range []string{"1", "42424"} {
			withLock := func(k string) string {
				switch k {
				case clcSkewedNativeEnv:
					return "1"
				case "GPU_LOCK_HELD":
					return lockVal
				default:
					return ""
				}
			}
			if err := checkCLCSkewedNativeGate(withLock); err != nil {
				t.Fatalf("open gate with GPU_LOCK_HELD=%q: %v", lockVal, err)
			}
		}
	})

	hostCfg := skewedMoEConfig{
		NumTiles:   384, // 304+ tiles matching GB300 resident-grid scale
		NumExperts: 64,
		ZipfS:      1.25,
		BaseIters:  16,
		MaxRatio:   16,
	}
	tab := buildSkewedMoETable(hostCfg)

	t.Run("zipf_table", func(t *testing.T) {
		if len(tab.TileWork) != hostCfg.NumTiles || len(tab.TileExpert) != hostCfg.NumTiles {
			t.Fatalf("table length = (%d, %d), want %d", len(tab.TileWork), len(tab.TileExpert), hostCfg.NumTiles)
		}
		for eid, n := range tab.ExpertTiles {
			if n < 1 {
				t.Fatalf("expert %d got %d tiles, want >= 1", eid, n)
			}
		}
		minW, medW, p99W, maxW, top4Share := tab.summary()
		ratio := float64(maxW) / float64(medW)
		t.Logf("skewed MoE table: tiles=%d experts=%d zipf_s=%.2f work(min=%d med=%d p99=%d max=%d) max/med=%.1fx top4_share=%.1f%%",
			hostCfg.NumTiles, hostCfg.NumExperts, hostCfg.ZipfS, minW, medW, p99W, maxW, ratio, top4Share*100)
		if ratio < 8.0 {
			t.Fatalf("skewed MoE max/median ratio = %.2fx, want >= 8.0x", ratio)
		}
		if top4Share < 0.35 {
			t.Fatalf("top-4 experts share = %.2f%%, want >= 35%%", top4Share*100)
		}
	})

	t.Run("hostemu_exact_once", func(t *testing.T) {
		src := Prelude + "\n" + CLCHelpers() + "\n" + clcSkewedHostEmuKernel
		outBytes := hostemu.Poison(hostCfg.NumTiles * 4)
		visitBytes := make([]byte, hostCfg.NumTiles*4)

		err := hostemu.RunWithCLC(
			context.Background(),
			src,
			8, // active resident CTAs stealing the remaining 376 tiles
			hostCfg.NumTiles,
			hostemu.Dim3{X: 32},
			0,
			hostemu.IntArg(hostCfg.NumTiles),
			hostemu.BufferArg("tile_expert", "uint32_t", u32SliceToBytes(tab.TileExpert)),
			hostemu.BufferArg("tile_work", "uint32_t", u32SliceToBytes(tab.TileWork)),
			hostemu.BufferArg("out", "uint32_t", outBytes),
			hostemu.BufferArg("visits", "uint32_t", visitBytes),
		)
		if errors.Is(err, hostemu.ErrNoCompiler) {
			t.Skip(err)
		}
		if err != nil {
			t.Fatalf("hostemu.RunWithCLC: %v", err)
		}

		gotOut := bytesToU32Slice(outBytes)
		gotVisits := bytesToU32Slice(visitBytes)
		for tile := 0; tile < hostCfg.NumTiles; tile++ {
			if gotVisits[tile] != 1 {
				t.Fatalf("tile %d visits = %d, want 1 (exact-once)", tile, gotVisits[tile])
			}
			want := skewedMoETileReference(uint32(tile), tab.TileExpert[tile], tab.TileWork[tile], 32)
			if gotOut[tile] != want {
				t.Fatalf("tile %d (expert=%d iters=%d): got 0x%08x, want 0x%08x",
					tile, tab.TileExpert[tile], tab.TileWork[tile], gotOut[tile], want)
			}
		}
		t.Logf("hostemu exact-once and output parity PASS across %d skewed MoE tiles (%d experts)",
			hostCfg.NumTiles, hostCfg.NumExperts)
	})

	t.Run("ptx_structure", func(t *testing.T) {
		mod, err := ptx.ParseString(clcSkewedMoEPTX)
		if err != nil {
			t.Fatalf("ptx.ParseString: %v", err)
		}
		if err := mod.AuditArchitecture("clc_skewed_moe_tile"); err != nil {
			t.Fatalf("AuditArchitecture: %v", err)
		}
		require := []string{
			"mbarrier.init.shared::cta.b64",
			"fence.proxy.async.shared::cta",
			"mbarrier.arrive.expect_tx.shared::cta.b64",
			"clusterlaunchcontrol.try_cancel.async.shared::cta.mbarrier::complete_tx::bytes.b128",
			"mbarrier.try_wait.parity.shared::cta.b64",
			"clusterlaunchcontrol.query_cancel.is_canceled.pred.b128",
			"clusterlaunchcontrol.query_cancel.get_first_ctaid::x.b32.b128",
			"bar.sync",
		}
		if err := mod.AssertOpcodes("clc_skewed_moe_tile", require, nil); err != nil {
			t.Fatalf("AssertOpcodes: %v", err)
		}

		// Verify the native CUDA harness source embeds the same CLC PTX and
		// double-barrier next-tile broadcast protocol.
		cu := renderCLCSkewedNativeCUDA(tab)
		for _, want := range []string{
			"clusterlaunchcontrol.try_cancel.async.shared::cta.mbarrier::complete_tx::bytes.b128",
			"clusterlaunchcontrol.query_cancel.is_canceled.pred.b128",
			"clusterlaunchcontrol.query_cancel.get_first_ctaid::x.b32.b128",
			"fence.proxy.async.shared::cta;",
			"prop.major != 10 || prop.minor != 3",
			"clc_skewed_moe_tile<Static><<<static_ctas",
			"tile += gridDim.x",
			"{Static, CLC, Plain, Plain, CLC, Static}",
			"CLC skewed MoE ABBA exact-once and output parity PASS",
		} {
			if !strings.Contains(cu, want) {
				t.Errorf("native CUDA harness missing %q", want)
			}
		}
	})
}

func clcSkewedRun(t *testing.T, name string, args ...string) string {
	t.Helper()
	path, err := exec.LookPath(name)
	if err != nil {
		t.Fatalf("skewed CLC native tool %s: %v", name, err)
	}
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Minute)
	defer cancel()
	out, err := exec.CommandContext(ctx, path, args...).CombinedOutput()
	if err != nil {
		t.Fatalf("%s %v: %v\n%s", name, args, err, out)
	}
	return string(out)
}

func formatU32Array(vals []uint32) string {
	var b strings.Builder
	for i, v := range vals {
		if i > 0 {
			if i%16 == 0 {
				b.WriteString(",\n    ")
			} else {
				b.WriteString(", ")
			}
		}
		fmt.Fprintf(&b, "%du", v)
	}
	return b.String()
}

func renderCLCSkewedNativeCUDA(tab skewedMoETable) string {
	return fmt.Sprintf(clcSkewedNativeCUDATemplate,
		tab.Config.NumTiles,
		tab.Config.NumExperts,
		tab.Config.ZipfS,
		formatU32Array(tab.TileExpert),
		formatU32Array(tab.TileWork),
	)
}

func TestCLCSkewedMoEABNative(t *testing.T) {
	requireCLCSkewedNative(t)

	for _, tool := range []string{"nvcc", "ptxas", "nvdisasm"} {
		t.Logf("%s version:\n%s", tool, clcSkewedRun(t, tool, "--version"))
	}
	t.Logf("driver/GPU: %s", strings.TrimSpace(clcSkewedRun(t, "nvidia-smi", "--query-gpu=name,compute_cap,driver_version", "--format=csv,noheader")))

	nativeCfg := skewedMoEConfig{
		NumTiles:   1024,
		NumExperts: 64,
		ZipfS:      1.25,
		BaseIters:  4096,
		MaxRatio:   16,
	}
	tab := buildSkewedMoETable(nativeCfg)
	minW, medW, p99W, maxW, top4Share := tab.summary()
	t.Logf("workload: skewed grouped-MoE tiles=%d experts=%d zipf_s=%.2f tile_work(min=%d med=%d p99=%d max=%d) max/med=%.1fx top4_share=%.1f%%",
		nativeCfg.NumTiles, nativeCfg.NumExperts, nativeCfg.ZipfS, minW, medW, p99W, maxW, float64(maxW)/float64(medW), top4Share*100)

	dir := t.TempDir()

	srcPath := filepath.Join(dir, "clc_skewed_moe_ab.cu")
	cubinPath := filepath.Join(dir, "clc_skewed_moe_ab.cubin")
	binPath := filepath.Join(dir, "clc_skewed_moe_ab")
	if err := os.WriteFile(srcPath, []byte(renderCLCSkewedNativeCUDA(tab)), 0o600); err != nil {
		t.Fatalf("write %s: %v", srcPath, err)
	}

	clcSkewedRun(t, "nvcc", "-std=c++17", "-arch=sm_103a", "-O3", "--cubin", srcPath, "-o", cubinPath)
	sass := clcSkewedRun(t, "nvdisasm", cubinPath)
	selfcast := strings.Count(sass, "UGETNEXTWORKID.SELFCAST")
	if selfcast == 0 {
		t.Fatal("nvdisasm did not report UGETNEXTWORKID.SELFCAST in sm_103a cubin")
	}
	t.Logf("SASS UGETNEXTWORKID.SELFCAST count=%d", selfcast)

	clcSkewedRun(t, "nvcc", "-std=c++17", "-arch=sm_103a", "-O3", srcPath, "-o", binPath)
	out := clcSkewedRun(t, binPath)
	t.Logf("ABBA skewed grouped-MoE A/B results:\n%s", out)
	if !strings.Contains(out, "CLC skewed MoE ABBA exact-once and output parity PASS") {
		t.Fatal("native skewed MoE ABBA harness omitted its coverage/parity verdict")
	}

	t.Logf("cudaprof wave-tail capture command:\n  cudaprof capture --inject \"$CUDAPROF_INJECT\" -o ~/tmp/clc-skewed-moe-wave-tail.pprof -- %s", binPath)

	if path := os.Getenv("CUDAPROF_OUT"); path != "" {
		agent := os.Getenv("CUDAPROF_INJECT")
		if agent == "" {
			t.Fatal("set CUDAPROF_INJECT to the CUPTI agent when CUDAPROF_OUT is set")
		}
		trace := clcSkewedRun(t, "cudaprof", "capture", "--inject", agent, "-o", path, "--", binPath)
		t.Logf("cudaprof capture %s:\n%s", path, trace)
	}
}

const clcSkewedNativeCUDATemplate = `// Standalone sm_103a CUDA ABBA harness for skewed grouped-MoE CLC work-stealing.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include <set>
#include <utility>
#include <vector>

constexpr int kTiles = %d;
constexpr int kExperts = %d;
constexpr double kZipfS = %.2f;
constexpr int kThreads = 128;
constexpr int kSharedBytes = 96 * 1024;
constexpr int kWarmupBlocks = 1;
constexpr int kTimedBlocks = 5; // 5 blocks with two timed runs per arm

static const uint32_t kHostTileExpert[kTiles] = {
    %s
};

static const uint32_t kHostTileWork[kTiles] = {
    %s
};

static void check_cuda(cudaError_t result, const char* op) {
    if (result != cudaSuccess) {
        std::fprintf(stderr, "%%s: %%s\n", op, cudaGetErrorString(result));
        std::exit(1);
    }
}
#define CUDA(expr) check_cuda((expr), #expr)

struct CTAStats {
    unsigned long long start;
    unsigned long long finish;
    unsigned sm;
    unsigned done;
    unsigned work_iters;
};

__device__ unsigned long long global_time() {
    unsigned long long t;
    asm volatile("mov.u64 %%0, %%%%globaltimer;" : "=l"(t));
    return t;
}

__device__ void cancel_next(uint4* response, unsigned long long* bar) {
    const auto dst = (unsigned)__cvta_generic_to_shared(response);
    const auto mbar = (unsigned)__cvta_generic_to_shared(bar);
    asm volatile(
        "mbarrier.arrive.expect_tx.shared::cta.b64 _, [%%1], 16;\n\t"
        "clusterlaunchcontrol.try_cancel.async.shared::cta.mbarrier::complete_tx::bytes.b128 [%%0], [%%1];"
        :: "r"(dst), "r"(mbar) : "memory");
}

__device__ int canceled_tile(const uint4* result, unsigned long long* bar, unsigned phase) {
    const unsigned mbar = (unsigned)__cvta_generic_to_shared(bar);
    unsigned ready;
    do {
        asm volatile(
            "{ .reg .pred p;\n\t"
            "mbarrier.try_wait.parity.shared::cta.b64 p, [%%1], %%2;\n\t"
            "selp.u32 %%0, 1, 0, p; }"
            : "=r"(ready) : "r"(mbar), "r"(phase) : "memory");
    } while (!ready);
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    uint4 r = *result;
    unsigned long long lo = ((unsigned long long)r.y << 32) | r.x;
    unsigned long long hi = ((unsigned long long)r.w << 32) | r.z;
    int tile;
    asm volatile(
        "{ .reg .pred p; .reg .b128 r;\n\t"
        "mov.b128 r, {%%1, %%2};\n\t"
        "clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 p, r;\n\t"
        "mov.s32 %%0, -1;\n\t"
        "@p clusterlaunchcontrol.query_cancel.get_first_ctaid::x.b32.b128 %%0, r; }"
        : "=r"(tile) : "l"(lo), "l"(hi));
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    return tile;
}

enum Arm { Plain, Static, CLC, NumArms };

template <Arm Schedule>
__global__ __launch_bounds__(kThreads, 1) void clc_skewed_moe_tile(
    const uint32_t* __restrict__ tile_expert,
    const uint32_t* __restrict__ tile_work,
    uint32_t* __restrict__ out,
    uint32_t* __restrict__ visits,
    CTAStats* __restrict__ stats) {
    __shared__ uint4 response;
    __shared__ unsigned long long bar;
    __shared__ int next;
    __shared__ uint32_t sum[kThreads];

    extern __shared__ uint32_t staged[];
    const int lane = threadIdx.x;
    int tile = blockIdx.x;
    unsigned phase = 0, sm = 0, done = 0, total_iters = 0;
    unsigned long long start = 0;
    if (lane == 0) {
        start = global_time();
        asm volatile("mov.u32 %%0, %%%%smid;" : "=r"(sm));
        if constexpr (Schedule == CLC) {
            unsigned ptr = (unsigned)__cvta_generic_to_shared(&bar);
            asm volatile("mbarrier.init.shared::cta.b64 [%%0], 1;" :: "r"(ptr) : "memory");
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        }
    }

    // Charge every physical CTA for staging a panel once. Volatile shared
    // accesses retain the setup in all three arms, including the reference.
    volatile uint32_t* panel = staged;
    for (int i = lane; i < 1024; i += kThreads) {
        panel[i] = (uint32_t)i * 13u;
    }
    __syncthreads();
    const uint32_t lane_seed = panel[lane];

    for (;;) {
        if (Schedule == CLC && lane == 0) {
            cancel_next(&response, &bar);
        }

        const uint32_t expert = tile_expert[tile];
        const uint32_t iters = tile_work[tile];
        uint32_t value = 0;
        for (uint32_t k = 0; k < iters; ++k) {
            uint32_t a = (k ^ (lane_seed + (uint32_t)tile + expert * 7u)) & 255u;
            uint32_t b = ((k >> 3) + (uint32_t)tile * 17u + expert * 31u + (uint32_t)lane) & 255u;
            value += a * b;
        }
        sum[lane] = value;
        __syncthreads();
        for (int stride = kThreads / 2; stride > 0; stride /= 2) {
            if (lane < stride) {
                sum[lane] += sum[lane + stride];
            }
            __syncthreads();
        }
        if (lane == 0) {
            atomicAdd(visits + tile, 1u);
            out[tile] = sum[0];
            ++done;
            total_iters += iters;
            if constexpr (Schedule == CLC) {
                next = canceled_tile(&response, &bar, phase);
            }
        }
        if constexpr (Schedule == Plain) {
            break;
        } else if constexpr (Schedule == Static) {
            tile += gridDim.x;
            if (tile >= kTiles) break;
            __syncthreads();
        } else {
            __syncthreads();
            tile = next;
            __syncthreads();
            if (tile < 0) break;
            if (tile >= kTiles) asm volatile("trap;");
            phase ^= 1u;
        }
    }

    if (lane == 0) {
        stats[blockIdx.x] = {start, global_time(), sm, done, total_iters};
    }
}

struct DistStats {
    double min_v, med_v, p99_v, max_v;
};

static DistStats summarize_dist(std::vector<double> v) {
    if (v.empty()) return {0, 0, 0, 0};
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    const size_t p99 = (n * 99 > 0) ? (n * 99 - 1) / 100 : 0;
    return {v.front(), v[n / 2], v[p99], v.back()};
}

static double median_val(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return (n %% 2 == 1) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

struct RunResult {
    std::vector<uint32_t> output;
    int missing, duplicate, active, sm_count, peak, stolen;
    double kernel_us, tail_us, tail_ratio;
    DistStats cta_tiles, cta_us, cta_work;
};

static RunResult run_arm(Arm arm, int static_ctas, const uint32_t* d_expert, const uint32_t* d_work,
                         uint32_t* d_out, uint32_t* d_visits, CTAStats* d_stats,
                         cudaEvent_t begin, cudaEvent_t end) {
    CUDA(cudaMemset(d_out, 0, kTiles * sizeof(*d_out)));
    CUDA(cudaMemset(d_visits, 0, kTiles * sizeof(*d_visits)));
    CUDA(cudaMemset(d_stats, 0, kTiles * sizeof(*d_stats)));

    CUDA(cudaEventRecord(begin));
    switch (arm) {
    case CLC:
        clc_skewed_moe_tile<CLC><<<kTiles, kThreads, kSharedBytes>>>(d_expert, d_work, d_out, d_visits, d_stats);
        break;
    case Static:
        clc_skewed_moe_tile<Static><<<static_ctas, kThreads, kSharedBytes>>>(d_expert, d_work, d_out, d_visits, d_stats);
        break;
    case Plain:
        clc_skewed_moe_tile<Plain><<<kTiles, kThreads, kSharedBytes>>>(d_expert, d_work, d_out, d_visits, d_stats);
        break;
    default:
        std::abort();
    }
    CUDA(cudaGetLastError());
    CUDA(cudaEventRecord(end));
    CUDA(cudaEventSynchronize(end));

    float ms = 0.0f;
    CUDA(cudaEventElapsedTime(&ms, begin, end));

    RunResult r{};
    r.kernel_us = (double)ms * 1000.0;
    r.output.resize(kTiles);
    std::vector<uint32_t> counts(kTiles);
    std::vector<CTAStats> physical(kTiles);
    CUDA(cudaMemcpy(r.output.data(), d_out, kTiles * sizeof(*d_out), cudaMemcpyDeviceToHost));
    CUDA(cudaMemcpy(counts.data(), d_visits, kTiles * sizeof(*d_visits), cudaMemcpyDeviceToHost));
    CUDA(cudaMemcpy(physical.data(), d_stats, kTiles * sizeof(*d_stats), cudaMemcpyDeviceToHost));

    for (uint32_t n : counts) {
        r.missing += (n == 0);
        r.duplicate += (n > 1);
    }

    unsigned long long first_finish = ~0ull, last_finish = 0;
    std::set<unsigned> sms;
    std::vector<std::pair<unsigned long long, int>> events;
    std::vector<double> cta_tiles, cta_us, cta_work;
    for (const CTAStats& c : physical) {
        if (!c.done) continue;
        if (c.start >= c.finish) {
            std::fprintf(stderr, "invalid CTA timestamps: start=%%llu finish=%%llu\n", c.start, c.finish);
            std::exit(1);
        }
        ++r.active;
        if (arm == CLC) r.stolen += (int)c.done - 1;
        sms.insert(c.sm);
        first_finish = std::min(first_finish, c.finish);
        last_finish = std::max(last_finish, c.finish);
        events.emplace_back(c.start, 1);
        events.emplace_back(c.finish, -1);
        cta_tiles.push_back((double)c.done);
        cta_us.push_back((double)(c.finish - c.start) / 1000.0);
        cta_work.push_back((double)c.work_iters);
    }
    std::sort(events.begin(), events.end());
    int live = 0;
    for (const auto& ev : events) {
        live += ev.second;
        r.peak = std::max(r.peak, live);
    }
    r.sm_count = (int)sms.size();
    if (r.active > 0) {
        r.tail_us = (double)(last_finish - first_finish) / 1000.0;
        r.tail_ratio = (r.kernel_us > 0.0) ? (r.tail_us / r.kernel_us) : 0.0;
    }
    r.cta_tiles = summarize_dist(std::move(cta_tiles));
    r.cta_us = summarize_dist(std::move(cta_us));
    r.cta_work = summarize_dist(std::move(cta_work));
    return r;
}

int main() {
    CUDA(cudaSetDevice(0));
    cudaDeviceProp prop{};
    CUDA(cudaGetDeviceProperties(&prop, 0));
    int driver = 0, runtime = 0;
    CUDA(cudaDriverGetVersion(&driver));
    CUDA(cudaRuntimeGetVersion(&runtime));
    std::printf("gpu=%%s sm=%%d.%%d sms=%%d driver_api=%%d runtime=%%d tiles=%%d experts=%%d zipf_s=%%.2f\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount, driver, runtime,
                kTiles, kExperts, kZipfS);
    if (prop.major != 10 || prop.minor != 3) {
        std::fprintf(stderr, "CLC skewed MoE gate requires SM 10.3 (sm_103a)\n");
        return 1;
    }

    CUDA(cudaFuncSetAttribute(clc_skewed_moe_tile<CLC>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSharedBytes));
    CUDA(cudaFuncSetAttribute(clc_skewed_moe_tile<Static>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSharedBytes));
    CUDA(cudaFuncSetAttribute(clc_skewed_moe_tile<Plain>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSharedBytes));
    int clc_resident = 0, static_resident = 0;
    CUDA(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&clc_resident, clc_skewed_moe_tile<CLC>, kThreads, kSharedBytes));
    CUDA(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&static_resident, clc_skewed_moe_tile<Static>, kThreads, kSharedBytes));
    const int static_ctas = prop.multiProcessorCount * clc_resident;
    if (clc_resident == 0 || static_resident < clc_resident || static_ctas >= kTiles) {
        std::fprintf(stderr, "invalid persistent launch: clc=%%d static=%%d ctas=%%d tiles=%%d\n",
                     clc_resident, static_resident, static_ctas, kTiles);
        return 1;
    }

    uint32_t *d_expert = nullptr, *d_work = nullptr, *d_out = nullptr, *d_visits = nullptr;
    CTAStats* d_stats = nullptr;
    CUDA(cudaMalloc(&d_expert, kTiles * sizeof(*d_expert)));
    CUDA(cudaMalloc(&d_work, kTiles * sizeof(*d_work)));
    CUDA(cudaMalloc(&d_out, kTiles * sizeof(*d_out)));
    CUDA(cudaMalloc(&d_visits, kTiles * sizeof(*d_visits)));
    CUDA(cudaMalloc(&d_stats, kTiles * sizeof(*d_stats)));
    CUDA(cudaMemcpy(d_expert, kHostTileExpert, kTiles * sizeof(*d_expert), cudaMemcpyHostToDevice));
    CUDA(cudaMemcpy(d_work, kHostTileWork, kTiles * sizeof(*d_work), cudaMemcpyHostToDevice));

    cudaEvent_t begin, end;
    CUDA(cudaEventCreate(&begin));
    CUDA(cudaEventCreate(&end));

    std::vector<uint32_t> ref_output;
    std::vector<double> kernel_us[NumArms], tail_us[NumArms], tail_ratio[NumArms];
    std::vector<double> block_speedups[NumArms];
    RunResult last[NumArms];
    constexpr const char* kNames[NumArms] = {"plain", "static", "clc"};

    // Palindromic schedule pairs both baselines with CLC within each block.
    constexpr Arm kOrder[] = {Static, CLC, Plain, Plain, CLC, Static};
    for (int blk = 0; blk < kWarmupBlocks + kTimedBlocks; ++blk) {
        const bool warmup = (blk < kWarmupBlocks);
        double block_us[NumArms] = {};
        for (int slot = 0; slot < 6; ++slot) {
            const Arm arm = kOrder[slot];
            RunResult r = run_arm(arm, static_ctas, d_expert, d_work, d_out, d_visits, d_stats, begin, end);
            if (r.missing != 0 || r.duplicate != 0) {
                std::fprintf(stderr, "coverage failure arm=%%s missing=%%d duplicate=%%d\n",
                             kNames[arm], r.missing, r.duplicate);
                return 1;
            }
            if ((arm == CLC && (r.stolen <= 0 || r.active + r.stolen != kTiles)) ||
                (arm == Static && r.active != static_ctas) ||
                (arm == Plain && r.active != kTiles)) {
                std::fprintf(stderr, "scheduling failure arm=%%s active=%%d stolen=%%d tiles=%%d\n",
                             kNames[arm], r.active, r.stolen, kTiles);
                return 1;
            }
            if (ref_output.empty()) {
                ref_output = r.output;
            } else if (r.output != ref_output) {
                std::fprintf(stderr, "output parity mismatch arm=%%s block=%%d slot=%%d\n",
                             kNames[arm], blk, slot);
                return 1;
            }
            std::printf("abba_block=%%d slot=%%d arm=%%s warmup=%%d kernel_us=%%.3f tail_us=%%.3f tail_ratio=%%.3f "
                        "active_ctas=%%d peak_ctas=%%d sms=%%d stolen=%%d "
                        "cta_tiles(min=%%.0f med=%%.0f p99=%%.0f max=%%.0f) "
                        "cta_us(min=%%.2f med=%%.2f p99=%%.2f max=%%.2f)\n",
                        blk, slot, kNames[arm], warmup ? 1 : 0,
                        r.kernel_us, r.tail_us, r.tail_ratio, r.active, r.peak, r.sm_count, r.stolen,
                        r.cta_tiles.min_v, r.cta_tiles.med_v, r.cta_tiles.p99_v, r.cta_tiles.max_v,
                        r.cta_us.min_v, r.cta_us.med_v, r.cta_us.p99_v, r.cta_us.max_v);
            if (!warmup) {
                kernel_us[arm].push_back(r.kernel_us);
                tail_us[arm].push_back(r.tail_us);
                tail_ratio[arm].push_back(r.tail_ratio);
                block_us[arm] += r.kernel_us;
                last[arm] = std::move(r);
            }
        }
        if (!warmup && block_us[CLC] > 0.0) {
            for (Arm arm : {Plain, Static}) {
                block_speedups[arm].push_back(block_us[arm] / block_us[CLC]);
            }
        }
    }

    double med[NumArms], tail_med[NumArms];
    for (Arm arm : {Plain, Static, CLC}) {
        med[arm] = median_val(kernel_us[arm]);
        tail_med[arm] = median_val(tail_us[arm]);
        const RunResult& r = last[arm];
        std::printf("summary arm=%%s n=%%zu median_us=%%.3f median_tail_us=%%.3f median_tail_ratio=%%.3f "
                    "cta_tiles(min=%%.0f med=%%.0f p99=%%.0f max=%%.0f) "
                    "cta_work(min=%%.0f med=%%.0f p99=%%.0f max=%%.0f)\n",
                    kNames[arm], kernel_us[arm].size(), med[arm], tail_med[arm], median_val(tail_ratio[arm]),
                    r.cta_tiles.min_v, r.cta_tiles.med_v, r.cta_tiles.p99_v, r.cta_tiles.max_v,
                    r.cta_work.min_v, r.cta_work.med_v, r.cta_work.p99_v, r.cta_work.max_v);
    }
    for (Arm arm : {Static, Plain}) {
        std::printf("abba_summary baseline=%%s blocks=%%d baseline_median_us=%%.3f clc_median_us=%%.3f "
                    "abba_median_speedup=%%.4fx median_ratio=%%.4fx tail_ratio_baseline_over_clc=%%.4fx\n",
                    kNames[arm], kTimedBlocks, med[arm], med[CLC], median_val(block_speedups[arm]),
                    (med[CLC] > 0.0) ? (med[arm] / med[CLC]) : 0.0,
                    (tail_med[CLC] > 0.0) ? (tail_med[arm] / tail_med[CLC]) : 0.0);
    }

    CUDA(cudaEventDestroy(begin));
    CUDA(cudaEventDestroy(end));
    CUDA(cudaFree(d_expert));
    CUDA(cudaFree(d_work));
    CUDA(cudaFree(d_out));
    CUDA(cudaFree(d_visits));
    CUDA(cudaFree(d_stats));
    std::puts("CLC skewed MoE ABBA exact-once and output parity PASS");
    return 0;
}
`
