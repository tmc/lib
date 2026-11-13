package train

import (
	"fmt"
	"os"
	"strings"
	"testing"
	"unsafe"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cudadtype"
)

// TestTrainNativeLlamaKernels runs every llamaFixture on the device, NVRTC
// compiled to CUBIN for the device's architecture, and then each of
// llamaKernelMutants, which must fail its fixture's check.
func TestTrainNativeLlamaKernels(t *testing.T) {
	if os.Getenv(trainNativeEnv) != "1" {
		t.Skip("native qualification pending: CUDA_EGRAPH_TRAIN_NATIVE=1 required")
	}
	if err := checkTrainNativeGate(os.Getenv); err != nil {
		t.Fatalf("%v: run under gpu-lock", err)
	}
	dev, err := cuda.NewDevice(0)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := dev.Close(); err != nil {
			t.Error(err)
		}
	})
	major, minor, err := dev.ComputeCapability()
	if err != nil {
		t.Fatal(err)
	}
	target := os.Getenv("CUDA_EGRAPH_TRAIN_NATIVE_ARCH")
	if target == "" {
		target = fmt.Sprintf("sm_%d%da", major, minor)
	}
	stream := newTrainStream(t, dev)
	// The backward kernels the fixtures do not run must still compile for
	// the device in every dtype.
	t.Run("backward_compiles", func(t *testing.T) {
		for _, d := range []cudadtype.DType{cudadtype.BF16, cudadtype.F16, cudadtype.F32} {
			var src strings.Builder
			src.WriteString(Prelude)
			for _, k := range []source{
				RMSNormBackward{Name: "c_rms_bwd", Cols: 64, DType: d},
				SwiGLUBackward{Name: "c_swiglu_bwd", Cols: 64, DType: d},
				CrossEntropySoftcapBackward{Name: "c_ce_bwd", Vocab: 64, Softcap: 30, DType: d},
				RMSNorm{Name: "c_rms", Cols: 64, DType: d},
				SwiGLU{Name: "c_swiglu", Cols: 64, DType: d},
			} {
				s, err := k.CUDA()
				if err != nil {
					t.Fatal(err)
				}
				src.WriteString(s)
			}
			compileTrainNative(t, dev, target, src.String(), []string{"c_rms_bwd", "c_swiglu_bwd", "c_ce_bwd", "c_rms", "c_swiglu"})
		}
	})
	fs := llamaFixtures(t)
	for _, f := range fs {
		t.Run(f.name, func(t *testing.T) {
			if err := f.check(runFixtureNative(t, dev, stream, target, f)); err != nil {
				t.Fatal(err)
			}
		})
	}
	for _, m := range llamaKernelMutants {
		t.Run("mutant_"+m.name, func(t *testing.T) {
			f, ok := fixtureByName(fs, m.fixture)
			if !ok {
				t.Fatalf("no fixture %s", m.fixture)
			}
			f, err := f.mutate(m.from, m.to)
			if err != nil {
				t.Fatal(err)
			}
			if err := f.check(runFixtureNative(t, dev, stream, target, f)); err == nil {
				t.Fatal("mutant passed the check")
			} else {
				t.Logf("mutant_rejected=1: %v", err)
			}
		})
	}
}

// runFixtureNative uploads f's buffers, runs its kernels on stream and
// returns every float32 buffer.
func runFixtureNative(t *testing.T, dev *cuda.Device, s *cuda.Stream, target string, f llamaFixture) map[string][]float32 {
	t.Helper()
	var names []string
	for _, k := range f.kernels {
		names = append(names, k.name)
	}
	kernels := compileTrainNative(t, dev, target, Prelude+f.src, names)
	ptrs := make(map[string]*driver.DevicePtr)
	f32 := make(map[string]func() []float32)
	for _, b := range f.bufs {
		if b.i32 != nil {
			p := devBuf(t, dev, b.i32).Ptr()
			ptrs[b.name] = &p
			continue
		}
		buf := devBuf(t, dev, b.f32)
		p := buf.Ptr()
		ptrs[b.name] = &p
		f32[b.name] = func() []float32 {
			out := make([]float32, buf.Len())
			if err := buf.CopyToHost(out); err != nil {
				t.Fatal(err)
			}
			return out
		}
	}
	for _, k := range f.kernels {
		args := make([]unsafe.Pointer, len(k.args))
		for i, a := range k.args {
			switch a := a.(type) {
			case string:
				p, ok := ptrs[a]
				if !ok {
					t.Fatalf("%s: no buffer %s", k.name, a)
				}
				args[i] = unsafe.Pointer(p)
			case int32:
				args[i] = unsafe.Pointer(&a)
			case float32:
				args[i] = unsafe.Pointer(&a)
			default:
				t.Fatalf("%s: argument %d has type %T", k.name, i, a)
			}
		}
		grid := [3]uint32{uint32(k.grid[0]), uint32(k.grid[1]), uint32(k.grid[2])}
		block := [3]uint32{uint32(k.block[0]), uint32(k.block[1]), uint32(k.block[2])}
		if err := kernels[k.name].Launch(grid, block, 0, s.Raw(), args); err != nil {
			t.Fatalf("%s: %v", k.name, err)
		}
	}
	if err := syncStream(s); err != nil {
		t.Fatal(err)
	}
	out := make(map[string][]float32)
	for name, read := range f32 {
		out[name] = read()
	}
	return out
}
