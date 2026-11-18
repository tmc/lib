package sass_test

import (
	"context"
	"encoding/binary"
	"errors"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"sort"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
	cudalock "github.com/tmc/lib/nvidia/x/cuda/lock"
	cudasass "github.com/tmc/lib/nvidia/x/isa/sass"
)

// TestFlightStressNative patches kernels the flight recorder was not written
// against: the float32 kernels of a third-party cubin named by
// FLIGHT_STRESS_CUBIN (kernels-community/activation, sm_121), and nvcc-built
// sm_121a kernels with shared memory and barriers, many exits, high register
// pressure and a 2-D grid. For each, Mode=off and Mode=entry_exit must give
// bit-identical outputs to the unpatched kernel, and entry_exit must record
// one entry and one exit per launched thread. It also probes two kernels
// patched in one cubin, Mode=full, a ring smaller than the event count, and
// launch overhead.
func TestFlightStressNative(t *testing.T) {
	if os.Getenv("CUDASASS_NATIVE") != "1" {
		t.Skip("CUDASASS_NATIVE=1 required")
	}
	if _, err := cudalock.Inherited(os.Getenv); err != nil {
		t.Fatalf("run under gpu-lock: %v", err)
	}
	dev, err := cuda.NewDevice(0)
	if err != nil {
		t.Fatal(err)
	}
	defer dev.Close()

	const (
		hdrSize = 64
		recSize = 32
	)

	type kcase struct {
		cubin       []byte
		name, label string
		grid, block [3]uint32
		smem        uint32
		in, out     int // element counts (uint32 slots)
		inGen       func(i int) uint32
		extra       []any // scalar args after (out, in)
		noIn        bool  // kernel takes (out, scalars...)
	}
	threadsOf := func(c kcase) int {
		return int(c.grid[0] * c.grid[1] * c.grid[2] * c.block[0] * c.block[1] * c.block[2])
	}
	floatGen := func(i int) uint32 {
		x := float32(math.Sin(float64(i)*0.37)) * 4
		return math.Float32bits(x)
	}

	var cases []kcase
	if p := os.Getenv("FLIGHT_STRESS_CUBIN"); p != "" {
		hub, err := os.ReadFile(p)
		if err != nil {
			t.Fatal(err)
		}
		const tokens, d = 7, 1500
		for _, k := range []struct {
			name, label string
			gated       bool
			extra       []any
		}{
			{"_ZN4vllm17activation_kernelIfXadL_ZNS_11silu_kernelIfEET_RKS2_EEEEvPS2_PS3_i", "hub silu", false, nil},
			{"_ZN4vllm17activation_kernelIfXadL_ZNS_11gelu_kernelIfEET_RKS2_EEEEvPS2_PS3_i", "hub gelu", false, nil},
			{"_ZN4vllm17activation_kernelIfXadL_ZNS_16gelu_tanh_kernelIfEET_RKS2_EEEEvPS2_PS3_i", "hub gelu_tanh", false, nil},
			{"_ZN4vllm17activation_kernelIfXadL_ZNS_15gelu_new_kernelIfEET_RKS2_EEEEvPS2_PS3_i", "hub gelu_new", false, nil},
			{"_ZN4vllm17activation_kernelIfXadL_ZNS_16gelu_fast_kernelIfEET_RKS2_EEEEvPS2_PS3_i", "hub gelu_fast", false, nil},
			{"_ZN4vllm17activation_kernelIfXadL_ZNS_17gelu_quick_kernelIfEET_RKS2_EEEEvPS2_PS3_i", "hub gelu_quick", false, nil},
			{"_ZN4vllm18act_and_mul_kernelIfXadL_ZNS_11silu_kernelIfEET_RKS2_EELb1EEEvPS2_PS3_i", "hub silu_and_mul", true, nil},
			{"_ZN4vllm18act_and_mul_kernelIfXadL_ZNS_11silu_kernelIfEET_RKS2_EELb0EEEvPS2_PS3_i", "hub mul_and_silu", true, nil},
			{"_ZN4vllm18act_and_mul_kernelIfXadL_ZNS_11gelu_kernelIfEET_RKS2_EELb1EEEvPS2_PS3_i", "hub gelu_and_mul", true, nil},
			{"_ZN4vllm18act_and_mul_kernelIfXadL_ZNS_16gelu_tanh_kernelIfEET_RKS2_EELb1EEEvPS2_PS3_i", "hub gelu_tanh_and_mul", true, nil},
			{"_ZN4vllm29act_and_mul_kernel_with_paramIfXadL_ZNS_14fatrelu_kernelIfEET_RKS2_fEEEEvPS2_PS3_if", "hub fatrelu_and_mul", true, []any{float32(0.5)}},
		} {
			in := tokens * d
			if k.gated {
				in *= 2
			}
			cases = append(cases, kcase{cubin: hub, name: k.name, label: k.label,
				grid: [3]uint32{tokens, 1, 1}, block: [3]uint32{1024, 1, 1},
				in: in, out: tokens * d, inGen: floatGen, extra: append([]any{int32(d)}, k.extra...)})
		}
	}

	own := compileStress(t)
	cases = append(cases,
		kcase{cubin: own, name: "smem_reduce", label: "own smem_reduce (__syncthreads)",
			grid: [3]uint32{16, 1, 1}, block: [3]uint32{256, 1, 1}, in: 4096, out: 16, inGen: floatGen, extra: []any{int32(4096)}},
		kcase{cubin: own, name: "many_exits", label: "own many_exits (4 exits)",
			grid: [3]uint32{8, 1, 1}, block: [3]uint32{128, 1, 1}, in: 1000, out: 1024, inGen: func(i int) uint32 { return uint32(i*7 + 3) }, extra: []any{int32(1000)}},
		kcase{cubin: own, name: "reg_heavy", label: "own reg_heavy (register pressure)",
			grid: [3]uint32{16, 1, 1}, block: [3]uint32{128, 1, 1}, in: 2048, out: 2048, inGen: floatGen, extra: []any{int32(2048)}},
		kcase{cubin: own, name: "grid2d", label: "own grid2d (7x5 grid of 16x8)",
			grid: [3]uint32{7, 5, 1}, block: [3]uint32{16, 8, 1}, out: 100 * 37, noIn: true, extra: []any{int32(100), int32(37)}},
	)

	// One ring for all cases, with a guard region after it.
	const ringCap = 1 << 18
	const guard = 1 << 20
	ringBytes := hdrSize + ringCap*recSize
	ring, err := cuda.Alloc[byte](dev, ringBytes+guard)
	if err != nil {
		t.Fatal(err)
	}
	defer ring.Close()
	resetRing := func(capacity int) {
		b := make([]byte, ringBytes+guard)
		binary.LittleEndian.PutUint64(b[16:24], uint64(capacity))
		for i := hdrSize + capacity*recSize; i < len(b); i++ {
			b[i] = 0xAB
		}
		if err := ring.CopyFromHost(b); err != nil {
			t.Fatal(err)
		}
	}
	readRing := func() []byte {
		b := make([]byte, ringBytes+guard)
		if err := ring.CopyToHost(b); err != nil {
			t.Fatal(err)
		}
		return b
	}

	run := func(c kcase, cubin []byte) ([]uint32, time.Duration, error) {
		mod, err := cuda.LoadModule(dev, cubin)
		if err != nil {
			return nil, 0, err
		}
		defer mod.Close()
		fn, err := mod.Function(c.name)
		if err != nil {
			return nil, 0, err
		}
		out, err := cuda.Alloc[uint32](dev, c.out)
		if err != nil {
			return nil, 0, err
		}
		defer out.Close()
		if err := out.CopyFromHost(make([]uint32, c.out)); err != nil {
			return nil, 0, err
		}
		args := []any{out}
		if !c.noIn {
			in, err := cuda.Alloc[uint32](dev, c.in)
			if err != nil {
				return nil, 0, err
			}
			defer in.Close()
			h := make([]uint32, c.in)
			for i := range h {
				h[i] = c.inGen(i)
			}
			if err := in.CopyFromHost(h); err != nil {
				return nil, 0, err
			}
			args = append(args, in)
		}
		args = append(args, c.extra...)
		var el time.Duration
		err = dev.WithContext(func() error {
			start := time.Now()
			err := cuda.RawKernel(fn.Raw()).Grid(c.grid[0], c.grid[1], c.grid[2]).
				Block(c.block[0], c.block[1], c.block[2]).SharedMem(c.smem).Launch(args...)
			if err == nil {
				err = driver.CtxSynchronize()
			}
			el = time.Since(start)
			return err
		})
		if err != nil {
			return nil, 0, err
		}
		got := make([]uint32, c.out)
		if err := out.CopyToHost(got); err != nil {
			return nil, 0, err
		}
		return got, el, nil
	}
	patch := func(cubin []byte, name string, mode uint32) ([]byte, error) {
		return cudasass.PatchCubinEntryExitWithConfig(cubin, name, cudasass.PatchConfig{RingPtr: uint64(ring.Ptr()), Mode: mode, Mask: 1})
	}

	for _, c := range cases {
		t.Run(c.label, func(t *testing.T) {
			ref, _, err := run(c, c.cubin)
			if err != nil {
				t.Fatalf("unpatched: %v", err)
			}
			pOff, err := patch(c.cubin, c.name, cudasass.FlightModeOff)
			if err != nil {
				t.Fatalf("patch: %v", err)
			}
			resetRing(ringCap)
			got, _, err := run(c, pOff)
			if err != nil {
				t.Fatalf("mode off: %v", err)
			}
			if !slices.Equal(got, ref) {
				t.Errorf("mode off: output differs from unpatched")
			}
			if w := binary.LittleEndian.Uint64(readRing()[8:]); w != 0 {
				t.Errorf("mode off: %d ring entries, want 0", w)
			}
			pOn, err := patch(c.cubin, c.name, cudasass.FlightModeEntryExit)
			if err != nil {
				t.Fatal(err)
			}
			resetRing(ringCap)
			got, _, err = run(c, pOn)
			if err != nil {
				t.Fatalf("mode entry_exit: %v", err)
			}
			if !slices.Equal(got, ref) {
				t.Errorf("mode entry_exit: output differs from unpatched")
			}
			rb := readRing()
			w := int(binary.LittleEndian.Uint64(rb[8:]))
			n := threadsOf(c)
			entries, exits, zeroClk, badCTA := 0, 0, 0, 0
			for i := 0; i < min(w, ringCap); i++ {
				r := rb[hdrSize+i*recSize:]
				if binary.LittleEndian.Uint64(r[0:]) == 0 {
					zeroClk++
				}
				switch binary.LittleEndian.Uint32(r[12:]) {
				case 0:
					entries++
				case 1:
					exits++
				}
				if binary.LittleEndian.Uint32(r[20:]) >= c.grid[0] {
					badCTA++
				}
			}
			if w != 2*n || entries != n || exits != n || zeroClk != 0 || badCTA != 0 {
				t.Errorf("entry_exit ring: writeIdx=%d entries=%d exits=%d (want %d each) zero clocks=%d bad ctaid=%d", w, entries, exits, n, zeroClk, badCTA)
			}
			t.Logf("%d threads: off and entry_exit bit-identical (%d words); %d entry + %d exit records", n, len(ref), entries, exits)
		})
	}

	// Two kernels patched into one cubin.
	if len(cases) > 1 && cases[0].label == "hub silu" {
		t.Run("two kernels in one cubin", func(t *testing.T) {
			a, b := cases[0], cases[1]
			p, err := patch(a.cubin, a.name, cudasass.FlightModeEntryExit)
			if err == nil {
				p, err = patch(p, b.name, cudasass.FlightModeEntryExit)
			}
			if err != nil {
				t.Fatalf("patch both: %v", err)
			}
			for _, c := range []kcase{a, b} {
				ref, _, _ := run(c, c.cubin)
				resetRing(ringCap)
				got, _, err := run(c, p)
				if err != nil {
					t.Fatalf("%s: %v", c.label, err)
				}
				w := binary.LittleEndian.Uint64(readRing()[8:])
				if !slices.Equal(got, ref) || int(w) != 2*threadsOf(c) {
					t.Errorf("%s: identical=%v writeIdx=%d want %d", c.label, slices.Equal(got, ref), w, 2*threadsOf(c))
				}
			}
		})
	}

	// Mode=full is rejected by the entry/exit patcher.
	t.Run("mode full", func(t *testing.T) {
		c := cases[0]
		if _, err := patch(c.cubin, c.name, cudasass.FlightModeFull); !errors.Is(err, cudasass.ErrUnsupportedFlightMode) {
			t.Fatalf("patch(FlightModeFull) err = %v, want ErrUnsupportedFlightMode", err)
		}
	})

	// A ring smaller than the event count must not be written past.
	t.Run("ring overflow", func(t *testing.T) {
		c := cases[0]
		const small = 128
		p, err := patch(c.cubin, c.name, cudasass.FlightModeEntryExit)
		if err != nil {
			t.Fatal(err)
		}
		resetRing(small)
		if _, _, err := run(c, p); err != nil {
			t.Fatalf("launch: %v", err)
		}
		rb := readRing()
		end := hdrSize + small*recSize
		dirty, last := 0, 0
		for i := end; i < len(rb); i++ {
			if rb[i] != 0xAB {
				dirty++
				last = i
			}
		}
		w := binary.LittleEndian.Uint64(rb[8:])
		if dirty > 0 {
			t.Errorf("ring of %d records, %d events (writeIdx %d): %d bytes written past the ring, up to +%d", small, 2*threadsOf(c), w, dirty, last-end)
		}
	})

	// Launch overhead: median host-timed launch+sync of 30 runs.
	t.Run("overhead", func(t *testing.T) {
		c := cases[0]
		if os.Getenv("FLIGHT_STRESS_CUBIN") != "" {
			// 64 tokens of 4096: 65536 threads, 131072 events.
			c.grid, c.in, c.out, c.extra = [3]uint32{64, 1, 1}, 64*4096, 64*4096, []any{int32(4096)}
		}
		pOff, _ := patch(c.cubin, c.name, cudasass.FlightModeOff)
		pOn, _ := patch(c.cubin, c.name, cudasass.FlightModeEntryExit)
		med := func(cubin []byte) time.Duration {
			var ds []time.Duration
			for range 30 {
				resetRing(ringCap)
				_, d, err := run(c, cubin)
				if err != nil {
					t.Fatal(err)
				}
				ds = append(ds, d)
			}
			sort.Slice(ds, func(i, j int) bool { return ds[i] < ds[j] })
			return ds[len(ds)/2]
		}
		t.Logf("median launch+sync of 30, %d threads: unpatched %v, off %v, entry_exit %v", threadsOf(c), med(c.cubin), med(pOff), med(pOn))
	})
}

func compileStress(t *testing.T) []byte {
	const src = `
extern "C" __global__ void smem_reduce(float* out, const float* in, int n) {
	__shared__ float s[256];
	int t = threadIdx.x, i = blockIdx.x * blockDim.x + t;
	s[t] = i < n ? in[i] : 0.f;
	__syncthreads();
	for (int k = blockDim.x / 2; k > 0; k >>= 1) {
		if (t < k) s[t] += s[t + k];
		__syncthreads();
	}
	if (t == 0) out[blockIdx.x] = s[0];
}
extern "C" __global__ void many_exits(int* out, const int* in, int n) {
	int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= n) return;
	int v = in[i];
	if (v % 3 == 0) { out[i] = v * 2; return; }
	if (v % 3 == 1) { out[i] = v + 5; return; }
	out[i] = -v;
}
extern "C" __global__ void reg_heavy(float* out, const float* in, int n) {
	int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= n) return;
	float a[32];
#pragma unroll
	for (int k = 0; k < 32; k++) a[k] = in[(i + k * 61) % n] * (k + 1);
	float s = 0;
#pragma unroll
	for (int k = 0; k < 32; k++) s += a[k] * a[(k + 7) % 32];
	out[i] = s;
}
extern "C" __global__ void grid2d(float* out, int w, int h) {
	int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
	if (x < w && y < h) out[y * w + x] = x * 0.5f + y;
}
`
	dir := t.TempDir()
	cu, cubin := filepath.Join(dir, "stress.cu"), filepath.Join(dir, "stress.cubin")
	if err := os.WriteFile(cu, []byte(src), 0o644); err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithTimeout(context.Background(), time.Minute)
	defer cancel()
	nvcc := "nvcc"
	if p := os.Getenv("NVCC"); p != "" {
		nvcc = p
	}
	if out, err := exec.CommandContext(ctx, nvcc, "-arch=sm_121a", "-cubin", "-o", cubin, cu).CombinedOutput(); err != nil {
		t.Fatalf("nvcc: %v\n%s", err, out)
	}
	b, err := os.ReadFile(cubin)
	if err != nil {
		t.Fatal(err)
	}
	return b
}
