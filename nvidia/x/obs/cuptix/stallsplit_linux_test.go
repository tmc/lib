//go:build linux

package cuptix_test

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"maps"
	"os"
	"runtime"
	"slices"
	"sort"
	"strings"
	"testing"

	"github.com/google/pprof/profile"
	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cuda/lock"
	"github.com/tmc/lib/nvidia/x/obs/cuptix"
	"github.com/tmc/lib/nvidia/x/obs/internal/obsprofcore"
)

// stallSplitEnv gates the stall split positive control.
const stallSplitEnv = "CUPTI_PC_STALLSPLIT_TEST"

const (
	stallSplitGrid   = 48
	stallSplitBlock  = 256
	barrierIters     = 4000
	barrierWork      = 64
	membarIters      = 1 << 14
	stallSplitPeriod = 12
)

// stallSplitSource holds one kernel per new stall sample type. Each spends its
// time at the instruction that type names, by construction rather than by any
// reason's spelling.
const stallSplitSource = `
// barrier_imbalance gives the first warp of each block a dependent FMA chain
// and the other seven nothing, then makes all eight meet at __syncthreads.
// Seven of every eight warps sit at the barrier waiting for the first.
extern "C" __global__ void barrier_imbalance(float *out, int iters, int work) {
  float x = threadIdx.x;
  for (int k = 0; k < iters; ++k) {
    if (threadIdx.x < 32) {
      for (int j = 0; j < work; ++j) {
        x = __fmaf_rn(x, 1.0000001f, 1e-7f);
      }
    }
    __syncthreads();
  }
  out[blockIdx.x * blockDim.x + threadIdx.x] = x;
}

// membar_fence stores to global memory and fences, so every iteration waits
// for its store to become visible device-wide before the next.
extern "C" __global__ void membar_fence(int *out, int iters) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  for (int k = 0; k < iters; ++k) {
    out[i] = k;
    __threadfence();
  }
}
`

// TestStallSplitPositiveControl is the hardware control for the barrier and
// membar sample types. Each kernel is built to stall at one instruction; its
// samples go through [cuptix.ProfileBridge] into a cudaprof profile,
// and the type that instruction names must hold the majority of that kernel's
// stall samples in the profile. stall_wait must not, which is where both
// reasons were counted before they were split out.
//
// The test checks the profile, not the native reason names: a classifier that
// routed membar back into stall_wait would leave the native counts unchanged
// and fail here.
func TestStallSplitPositiveControl(t *testing.T) {
	if os.Getenv(stallSplitEnv) != "1" {
		t.Skipf("%s=1 required: needs an NVIDIA GPU with CUPTI PC sampling and NVRTC", stallSplitEnv)
	}
	if _, err := lock.Inherited(os.Getenv); err != nil {
		t.Fatalf("%s=1 requires an inherited gpu-lock: %v", stallSplitEnv, err)
	}
	var buf bytes.Buffer
	native, err := runStallSplit(&buf)
	for _, k := range slices.Sorted(maps.Keys(native)) {
		t.Logf("%s native reasons: %s", k, formatCounts(native[k]))
	}
	if err != nil {
		t.Fatal(err)
	}
	p, err := profile.ParseData(buf.Bytes())
	if err != nil {
		t.Fatalf("parse profile: %v", err)
	}
	byKernel := profileStalls(p)
	for _, k := range slices.Sorted(maps.Keys(byKernel)) {
		t.Logf("%s profile types: %s", k, formatCounts(byKernel[k]))
	}

	tests := []struct {
		kernel string
		want   string
	}{
		{"barrier_imbalance", "stall_barrier"},
		{"membar_fence", "stall_membar"},
	}
	for _, tt := range tests {
		got := byKernel[tt.kernel]
		var total int64
		for name, n := range got {
			if strings.HasPrefix(name, "stall_") {
				total += n
			}
		}
		if total == 0 {
			t.Errorf("%s: no stall samples in the profile", tt.kernel)
			continue
		}
		t.Logf("%s: %s %d of %d stall samples (%.2f%%), stall_wait %d (%.2f%%)",
			tt.kernel, tt.want, got[tt.want], total, 100*float64(got[tt.want])/float64(total),
			got["stall_wait"], 100*float64(got["stall_wait"])/float64(total))
		if 2*got[tt.want] <= total {
			t.Errorf("%s: %s = %d of %d stall samples, want a majority", tt.kernel, tt.want, got[tt.want], total)
		}
		if 2*got["stall_wait"] > total {
			t.Errorf("%s: stall_wait = %d of %d stall samples, want a minority", tt.kernel, got["stall_wait"], total)
		}
	}
}

// runStallSplit samples both kernels in one session, bridges every batch into
// a cudaprof profile written to w, and returns the native base reason counts
// per kernel.
func runStallSplit(w *bytes.Buffer) (map[string]map[string]int64, error) {
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()

	native := map[string]map[string]int64{}
	dev, err := cuda.NewDevice(0)
	if err != nil {
		return native, fmt.Errorf("open device: %w", err)
	}
	defer dev.Close()
	major, minor, err := dev.ComputeCapability()
	if err != nil {
		return native, err
	}
	cuCtx, err := dev.PrimaryContext()
	if err != nil {
		return native, fmt.Errorf("retain primary context: %w", err)
	}
	defer cuCtx.Close()
	ctxHandle := driver.Context(cuCtx.Raw())

	compiled, err := nvrtc.Compile(stallSplitSource,
		nvrtc.WithName("stallsplit.cu"),
		nvrtc.WithFlag(fmt.Sprintf("--gpu-architecture=sm_%d%d", major, minor)),
		nvrtc.WithNoCache())
	if err != nil {
		return native, fmt.Errorf("compile: %w", err)
	}
	// Every module is loaded before sampling is first configured on the
	// context; see the package documentation.
	mod, _, err := compiled.LoadOwnedOutput(dev, nvrtc.OutputCUBIN)
	if err != nil {
		return native, fmt.Errorf("load module: %w", err)
	}
	defer mod.Close()
	barrierFn, err := mod.Function("barrier_imbalance")
	if err != nil {
		return native, err
	}
	membarFn, err := mod.Function("membar_fence")
	if err != nil {
		return native, err
	}
	stream, err := dev.NewStream()
	if err != nil {
		return native, err
	}
	threads := stallSplitGrid * stallSplitBlock
	fout, err := cuda.Alloc[float32](dev, threads)
	if err != nil {
		return native, err
	}
	defer fout.Close()
	iout, err := cuda.Alloc[int32](dev, threads)
	if err != nil {
		return native, err
	}
	defer iout.Close()

	ctx := context.Background()
	launches := []func() error{
		func() error {
			return cuda.OwnedKernel(barrierFn).Grid(stallSplitGrid, 1, 1).Block(stallSplitBlock, 1, 1).On(stream).Launch(fout, int32(barrierIters), int32(barrierWork))
		},
		func() error {
			return cuda.OwnedKernel(membarFn).Grid(stallSplitGrid, 1, 1).Block(stallSplitBlock, 1, 1).On(stream).Launch(iout, int32(membarIters))
		},
	}

	inv, err := readInventory(ctxHandle)
	if err != nil {
		return native, fmt.Errorf("query stall reasons: %w", err)
	}
	config, err := sweepBudget(len(inv.Reasons))
	if err != nil {
		return native, err
	}
	config.Period = stallSplitPeriod
	for _, r := range inv.Reasons {
		config.ReasonIDs = append(config.ReasonIDs, r.Index)
	}

	prof := obsprofcore.NewSession(w)
	if err := prof.SetSampleTypes(append(cuptix.StallSampleTypes(), "pc_samples", "inst_executed")...); err != nil {
		return native, err
	}
	bridge := &cuptix.ProfileBridge{Session: prof, Inventory: inv}
	record := func(b cuptix.Batch) error {
		for _, pc := range b.PCs {
			if pc.Name == "" {
				continue
			}
			m := native[pc.Name]
			if m == nil {
				m = map[string]int64{}
				native[pc.Name] = m
			}
			for _, r := range pc.Reasons {
				name := inv.Lookup(r.Index)
				if name == "" || strings.HasSuffix(name, "_not_issued") {
					continue
				}
				m[strings.TrimPrefix(name, reasonPrefix)] += int64(r.Samples)
			}
		}
		return bridge.RecordBatch(ctx, b)
	}

	session, err := cuptix.StartPCSampling(ctxHandle, config)
	if err != nil {
		if session != nil {
			err = errors.Join(err, session.Close())
		}
		return native, fmt.Errorf("start pc sampling: %w", err)
	}
	var workErr error
	for i, launch := range launches {
		if err := launch(); err != nil {
			workErr = fmt.Errorf("launch %d: %w", i, err)
			break
		}
		if err := stream.Synchronize(ctx); err != nil {
			workErr = fmt.Errorf("launch %d: %w", i, err)
			break
		}
		// Drain after every kernel: the native output holds a fixed number
		// of PCs; see occupancyHarness.run.
		for {
			b, err := session.Read()
			if err != nil {
				workErr = err
				break
			}
			if b.Valid {
				if err := record(b); err != nil {
					workErr = err
					break
				}
			}
			if b.RemainingPCs == 0 {
				break
			}
		}
		if workErr != nil {
			break
		}
	}
	closeErr := session.Close()
	if final, ok := session.Final(); ok && final.Valid {
		workErr = errors.Join(workErr, record(final))
	}
	if bridge.DroppedSamples != 0 {
		workErr = errors.Join(workErr, fmt.Errorf("%d samples dropped", bridge.DroppedSamples))
	}
	return native, errors.Join(workErr, closeErr, prof.Close())
}

// profileStalls sums each sample type over the samples of each kernel label.
func profileStalls(p *profile.Profile) map[string]map[string]int64 {
	out := map[string]map[string]int64{}
	for _, s := range p.Sample {
		k := s.Label["kernel"]
		if len(k) != 1 {
			continue
		}
		m := out[k[0]]
		if m == nil {
			m = map[string]int64{}
			out[k[0]] = m
		}
		for i, st := range p.SampleType {
			m[st.Type] += s.Value[i]
		}
	}
	return out
}

// formatCounts lists the nonzero counts in m, largest first.
func formatCounts(m map[string]int64) string {
	keys := slices.Sorted(maps.Keys(m))
	sort.SliceStable(keys, func(i, j int) bool { return m[keys[i]] > m[keys[j]] })
	var b strings.Builder
	for _, k := range keys {
		if m[k] == 0 {
			continue
		}
		fmt.Fprintf(&b, " %s=%d", k, m[k])
	}
	return strings.TrimSpace(b.String())
}
