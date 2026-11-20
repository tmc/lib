package cubin_test

import (
	"context"
	"encoding/json"
	"os"
	"os/exec"
	"path/filepath"
	"testing"
	"time"
	"unsafe"

	"github.com/tmc/lib/nvidia/driver"
	rawnvjitlink "github.com/tmc/lib/nvidia/nvjitlink"
	"github.com/tmc/lib/nvidia/x/compile/nvjitlink"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cuda/cudatest"
	cudalock "github.com/tmc/lib/nvidia/x/cuda/lock"
	"github.com/tmc/lib/nvidia/x/host/cubin"
)

// linkPrograms are programs of several translation units, each with a
// kernel run over 64 threads with a float buffer and the result it must
// leave there.
var linkPrograms = []struct {
	name    string
	sources []string
	kernel  string
	setup   map[string]func(i int) float32 // constant arrays to fill before the launch
	want    func(in []float32) []float32
}{
	{
		name: "call-and-global",
		// The sources of testdata/link: k calls helper, defined with
		// scale and hits in the other unit.
		sources: []string{`
extern __device__ float helper(float);
extern __device__ int hits;
__constant__ float bias = 0.5f;
extern "C" __global__ void k(float *x) {
	int i = threadIdx.x;
	x[i] = helper(x[i]) + bias;
	atomicAdd(&hits, 1);
}`, `
__device__ int hits;
__constant__ float scale = 3.0f;
__device__ __noinline__ float helper(float v) { return v * scale + 1.0f; }
extern "C" __global__ void count(float *x) { x[threadIdx.x] = hits; }`},
		kernel: "k",
		want: func(in []float32) []float32 {
			out := make([]float32, len(in))
			for i, x := range in {
				out[i] = 3*x + 1.5
			}
			return out
		},
	},
	{
		name: "stack",
		// Frames in both units: the kernel's minimum stack is its own
		// frame plus the deepest chain of callee frames.
		sources: []string{`
__device__ __noinline__ float leaf(float v, int i) {
	volatile float a[24];
	for (int j = 0; j < 24; j++) a[j] = v + j;
	return a[i % 24];
}
extern __device__ float mid(float v, int i);
extern "C" __global__ void ks(float *x) {
	int i = threadIdx.x;
	volatile float b[8];
	for (int j = 0; j < 8; j++) b[j] = x[i] + j;
	x[i] = mid(b[i % 8], i) + leaf(1, i);
}`, `
extern __device__ float leaf(float v, int i);
__device__ __noinline__ float mid(float v, int i) {
	volatile float c[40];
	for (int j = 0; j < 40; j++) c[j] = v * j;
	return leaf(c[i % 40], i);
}`},
		kernel: "ks",
		want: func(in []float32) []float32 {
			out := make([]float32, len(in))
			for i, x := range in {
				out[i] = (x+float32(i%8))*float32(i%40) + 2*float32(i%24) + 1
			}
			return out
		},
	},
	{
		name: "constant-banks",
		// Constants of both units at offsets past 16 bits of words, read
		// with constant and computed indices.
		sources: []string{`
extern __constant__ float pad[16000];
extern __constant__ int ival;
__constant__ float own = 0.25f;
extern "C" __global__ void kc(float *x) {
	int i = threadIdx.x;
	// No switch: nvcc would make it a jump table, which Link refuses.
	float v = pad[i * 250] + own;
	v += i == 1 ? pad[1] : 0;
	v += i == 2 ? pad[100] : 0;
	v += i == 3 ? pad[3000] : 0;
	v += i == 4 ? pad[15999] : 0;
	v += i == 5 ? ival : 0;
	x[i] = v;
}`, `
__constant__ float pad[16000];
__constant__ int ival = 42;`},
		kernel: "kc",
		setup:  map[string]func(int) float32{"pad": func(i int) float32 { return float32(i) }},
		want: func(in []float32) []float32 {
			out := make([]float32, len(in))
			extra := []float32{0, 1, 100, 3000, 15999, 42}
			for i := range out {
				out[i] = float32(i*250) + 0.25
				if i < len(extra) {
					out[i] += extra[i]
				}
			}
			return out
		},
	},
}

// TestNativeLink links programs of several units with Link and with
// nvJitLink and runs both on the GPU. It needs CUBIN_NATIVE=1 and an
// inherited gpu-lock; CUBIN_CUDAVET names a cudavet binary to vet each
// linked cubin with.
func TestNativeLink(t *testing.T) {
	if os.Getenv("CUBIN_NATIVE") != "1" {
		t.Skip("set CUBIN_NATIVE=1 under gpu-lock to run on the GPU")
	}
	if _, err := cudalock.Inherited(os.Getenv); err != nil {
		t.Fatalf("CUBIN_NATIVE=1 but %v: run under gpu-lock", err)
	}
	nvcc, _ := cudatest.NVCC(t)
	dev, err := cuda.NewDevice(0)
	if err != nil {
		t.Fatal(err)
	}
	defer dev.Close()
	const n = 64
	buf, err := cuda.Alloc[float32](dev, n)
	if err != nil {
		t.Fatal(err)
	}
	defer buf.Close()
	input := make([]float32, n)
	for i := range input {
		input[i] = float32(i%7) + 2
	}

	for _, p := range linkPrograms {
		t.Run(p.name, func(t *testing.T) {
			dir := t.TempDir()
			var objs []*cubin.File
			var ins []nvjitlink.Input
			for i, src := range p.sources {
				cu := filepath.Join(dir, "u"+string(rune('0'+i))+".cu")
				o := cu[:len(cu)-3] + ".o"
				if err := os.WriteFile(cu, []byte(src), 0o644); err != nil {
					t.Fatal(err)
				}
				ctx, cancel := context.WithTimeout(context.Background(), time.Minute)
				out, err := exec.CommandContext(ctx, nvcc, "-arch=sm_121a", "-rdc=true", "-cubin", "-O3", "-o", o, cu).CombinedOutput()
				cancel()
				if err != nil {
					t.Fatalf("nvcc: %v\n%s", err, out)
				}
				data, err := os.ReadFile(o)
				if err != nil {
					t.Fatal(err)
				}
				f, err := cubin.Parse(data)
				if err != nil {
					t.Fatal(err)
				}
				objs = append(objs, f)
				ins = append(ins, nvjitlink.Input{Name: o, Kind: rawnvjitlink.InputCubin, Data: data})
			}
			f, err := cubin.Link(objs...)
			if err != nil {
				t.Fatal(err)
			}
			ours, err := f.Bytes()
			if err != nil {
				t.Fatal(err)
			}
			r, err := nvjitlink.Link(ins, "-arch=sm_121a")
			if err != nil {
				t.Fatal(err)
			}
			want := p.want(input)
			for _, img := range []struct {
				linker string
				data   []byte
			}{{"cubin.Link", ours}, {"nvJitLink", r.CUBIN}} {
				vetLinked(t, img.linker, img.data)
				got := runLinked(t, dev, buf, img.data, p.kernel, input, p.setup)
				for i := range want {
					if got[i] != want[i] {
						t.Fatalf("%s: x[%d] = %v, want %v", img.linker, i, got[i], want[i])
					}
				}
				t.Logf("%s: %d threads correct", img.linker, n)
			}
		})
	}
}

// runLinked loads image, fills its constant arrays, runs kernel over in
// and returns the buffer. For the call-and-global program it also
// checks the global counter.
func runLinked(t *testing.T, dev *cuda.Device, buf cuda.Slice[float32], image []byte, kernel string, in []float32, setup map[string]func(int) float32) []float32 {
	t.Helper()
	if err := buf.CopyFromHost(in); err != nil {
		t.Fatal(err)
	}
	err := dev.WithContext(func() error {
		mod, err := driver.ModuleLoadData(image)
		if err != nil {
			return err
		}
		defer mod.Close()
		for name, fill := range setup {
			ptr, size, err := mod.Global(name)
			if err != nil {
				return err
			}
			vals := make([]float32, size/4)
			for i := range vals {
				vals[i] = fill(i)
			}
			if err := ptr.CopyFromHost(vals); err != nil {
				return err
			}
		}
		fn, err := mod.Function(kernel)
		if err != nil {
			return err
		}
		p := buf.Ptr()
		if err := fn.LaunchKernel(driver.Dims(1, 1, 1), driver.Dims(uint32(len(in)), 1, 1), 0, 0, []unsafe.Pointer{unsafe.Pointer(&p)}); err != nil {
			return err
		}
		if err := driver.CtxSynchronize(); err != nil {
			return err
		}
		if ptr, _, err := mod.Global("hits"); err == nil {
			var hits [1]int32
			if err := ptr.CopyToHost(hits[:]); err != nil {
				return err
			}
			if int(hits[0]) != len(in) {
				t.Errorf("hits = %d, want %d", hits[0], len(in))
			}
		}
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
	got := make([]float32, len(in))
	if err := buf.CopyToHost(got); err != nil {
		t.Fatal(err)
	}
	return got
}

// vetLinked runs cudavet's cubin checks on image when CUBIN_CUDAVET is
// set.
func vetLinked(t *testing.T, linker string, image []byte) {
	t.Helper()
	bin := os.Getenv("CUBIN_CUDAVET")
	if bin == "" {
		return
	}
	p := filepath.Join(t.TempDir(), "linked.cubin")
	if err := os.WriteFile(p, image, 0o644); err != nil {
		t.Fatal(err)
	}
	out, err := exec.Command(bin, "cubin", "-json", p).Output()
	var rep struct {
		OK      bool `json:"ok"`
		Kernels []struct {
			Name        string   `json:"name"`
			OK          bool     `json:"ok"`
			Diagnostics []string `json:"diagnostics"`
		} `json:"kernels"`
	}
	if jerr := json.Unmarshal(out, &rep); jerr != nil {
		t.Fatalf("%s: cudavet cubin: %v %v\n%s", linker, err, jerr, out)
	}
	if !rep.OK {
		t.Errorf("%s: cudavet cubin: %+v", linker, rep.Kernels)
	}
}
