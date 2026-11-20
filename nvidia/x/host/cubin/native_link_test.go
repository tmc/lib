package cubin_test

import (
	"context"
	"debug/elf"
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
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

// A linkRun is a launch of kernel over 64 threads with a float buffer,
// with shared bytes of dynamic shared memory, and the result it must
// leave in the buffer.
type linkRun struct {
	kernel string
	shared uint32
	want   func(in []float32) []float32
}

// linkPrograms are programs of several translation units and the
// kernels to run in each.
var linkPrograms = []struct {
	name    string
	sources []string
	setup   map[string]func(i int) float32 // constant arrays to fill before the launch
	check   func(objs []*cubin.File) error // what the objects must hold to test their case
	runs    []linkRun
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
		runs: []linkRun{{kernel: "k", want: func(in []float32) []float32 {
			out := make([]float32, len(in))
			for i, x := range in {
				out[i] = 3*x + 1.5
			}
			return out
		}}},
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
		runs: []linkRun{{kernel: "ks", want: func(in []float32) []float32 {
			out := make([]float32, len(in))
			for i, x := range in {
				out[i] = (x+float32(i%8))*float32(i%40) + 2*float32(i%24) + 1
			}
			return out
		}}},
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
	// No switch, which nvcc would make a jump table: see jump-tables.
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
		setup: map[string]func(int) float32{"pad": func(i int) float32 { return float32(i) }},
		runs: []linkRun{{kernel: "kc", want: func(in []float32) []float32 {
			out := make([]float32, len(in))
			extra := []float32{0, 1, 100, 3000, 15999, 42}
			for i := range out {
				out[i] = float32(i*250) + 0.25
				if i < len(extra) {
					out[i] += extra[i]
				}
			}
			return out
		}}},
	},
	{
		name: "shared",
		// Shared variables of mixed alignment in each kernel, a
		// function of the other unit using that unit's file-scope
		// shared variables from two kernels, and dynamic shared memory.
		// Every element is written with its own value before it is
		// read, so variables laid out over each other give wrong
		// results.
		sources: []string{`
extern __device__ float mix(int i, float v);
extern "C" __global__ void sa(float *x) {
	__shared__ double d[3];
	__shared__ char c[5];
	__shared__ float f[64];
	int i = threadIdx.x;
	if (i < 3) d[i] = 1000.0 * (i + 1);
	if (i < 5) c[i] = 10 + i;
	f[i] = 0.5f * i;
	__syncthreads();
	x[i] = mix(i, x[i]) + f[63 - i] + c[i % 5] + (float)d[i % 3];
}
extern "C" __global__ void sb(float *x) {
	__shared__ short s[7];
	__shared__ int n[64];
	int i = threadIdx.x;
	if (i < 7) s[i] = 100 + i;
	n[i] = 3 * i;
	__syncthreads();
	x[i] = mix(i, x[i]) + n[63 - i] + s[i % 7];
}
extern "C" __global__ void sd(float *x) {
	extern __shared__ float dyn[];
	__shared__ int k[3];
	int i = threadIdx.x;
	dyn[i] = 2 * x[i];
	if (i < 3) k[i] = 7 * (i + 1);
	__syncthreads();
	x[i] = dyn[63 - i] + k[i % 3];
}`, `
__shared__ float tbl[64];
__shared__ int cnt;
__device__ __noinline__ float mix(int i, float v) {
	tbl[i] = v + i;
	if (i == 0) cnt = 0;
	__syncthreads();
	atomicAdd(&cnt, 1);
	__syncthreads();
	return tbl[63 - i] + cnt;
}`},
		runs: []linkRun{
			{kernel: "sa", want: func(in []float32) []float32 {
				out := make([]float32, len(in))
				for i := range out {
					j := 63 - i
					out[i] = in[j] + float32(j) + 64 + 0.5*float32(j) + float32(10+i%5) + float32(1000*(i%3+1))
				}
				return out
			}},
			{kernel: "sb", want: func(in []float32) []float32 {
				out := make([]float32, len(in))
				for i := range out {
					j := 63 - i
					out[i] = in[j] + float32(j) + 64 + float32(3*j) + float32(100+i%7)
				}
				return out
			}},
			{kernel: "sd", shared: 64 * 4, want: func(in []float32) []float32 {
				out := make([]float32, len(in))
				for i := range out {
					out[i] = 2*in[63-i] + float32(7*(i%3+1))
				}
				return out
			}},
		},
	},
	{
		name: "weak",
		// Template instances defined weak in both units, with bodies
		// that differ, so references that reach the copy passed over
		// give wrong results. Both linkers keep the first unit's.
		sources: []string{`
template <int N> __device__ __noinline__ float twice(float v) { return v * N + 1; }
template <int N> __global__ void scale(float *x) { x[threadIdx.x] = twice<N>(x[threadIdx.x]); }
template __global__ void scale<3>(float *);
extern "C" __global__ void wa(float *x) { x[threadIdx.x] = twice<2>(x[threadIdx.x]); }`, `
template <int N> __device__ __noinline__ float twice(float v) { return v * N + 7; }
template <int N> __global__ void scale(float *x) { x[threadIdx.x] = twice<N>(x[threadIdx.x]) + 100; }
template __global__ void scale<3>(float *);
extern "C" __global__ void wb(float *x) { x[threadIdx.x] = twice<2>(x[threadIdx.x]) + 5; }`},
		check: func(objs []*cubin.File) error {
			return each(objs, func(f *cubin.File) bool {
				s := f.Symbol("_Z5twiceILi2EEff")
				return s != nil && s.Bind() == elf.STB_WEAK && s.Shndx != elf.SHN_UNDEF
			}, "a weak definition of twice<2>")
		},
		runs: []linkRun{
			{kernel: "wa", want: affine(2, 1)},
			{kernel: "wb", want: affine(2, 6)},
			{kernel: "_Z5scaleILi3EEvPf", want: affine(3, 1)},
		},
	},
	{
		name: "jump-tables",
		// Switches that ptxas makes jump tables, in each kernel's
		// constant bank 2, with constants of both units in bank 3.
		// The loop counts and switch keys depend on reps, which the
		// compiler cannot fold.
		sources: []string{`
extern __device__ float helper(float v);
__constant__ float bias = 0.5f;
__constant__ int reps = 2;
extern "C" __global__ void ja(float *x) {
	int i = threadIdx.x, n = reps + (i & 1);
	float v = x[i];
	switch ((i + reps) % 8) {
	case 0: for (int k = 0; k < n; k++) v = v * 3 + 1; break;
	case 1: for (int k = 0; k < n; k++) v = v * 2 - 1; break;
	case 2: for (int k = 0; k < n; k++) v = v - 7 * k; break;
	case 3: for (int k = 0; k < n; k++) v = v * 0.5f + k; break;
	case 4: for (int k = 0; k < n; k++) v = v * 0.25f + 2; break;
	case 5: for (int k = 0; k < n; k++) v = k - v; break;
	case 6: for (int k = 0; k < n; k++) v = v + 100; break;
	case 7: for (int k = 0; k < n; k++) v = v * 11 - k; break;
	}
	x[i] = helper(v) + bias;
}`, `
__constant__ float scale = 2.0f;
extern __constant__ int reps;
__device__ __noinline__ float helper(float v) { return v * scale; }
extern "C" __global__ void jb(float *x) {
	int i = threadIdx.x, n = reps + (i & 1);
	float v = x[i];
	switch ((i + reps) % 6) {
	case 0: for (int k = 0; k < n; k++) v = v * 2 + k; break;
	case 1: for (int k = 0; k < n; k++) v = v + 9; break;
	case 2: for (int k = 0; k < n; k++) v = v * 0.5f - k; break;
	case 3: for (int k = 0; k < n; k++) v = v - 4 * k; break;
	case 4: for (int k = 0; k < n; k++) v = v * 0.25f + 1; break;
	case 5: for (int k = 0; k < n; k++) v = v + 1000 - k; break;
	}
	x[i] = v;
}`},
		check: func(objs []*cubin.File) error {
			return each(objs, func(f *cubin.File) bool {
				return slices.ContainsFunc(f.Sections, func(s *cubin.Section) bool {
					return strings.HasPrefix(s.Name, ".nv.constant2.")
				})
			}, "a jump table in constant bank 2")
		},
		runs: []linkRun{
			{kernel: "ja", want: func(in []float32) []float32 {
				out := make([]float32, len(in))
				for i, v := range in {
					for j := range 2 + i&1 {
						k := float32(j)
						switch (i + 2) % 8 {
						case 0:
							v = v*3 + 1
						case 1:
							v = v*2 - 1
						case 2:
							v -= 7 * k
						case 3:
							v = v*0.5 + k
						case 4:
							v = v*0.25 + 2
						case 5:
							v = k - v
						case 6:
							v += 100
						case 7:
							v = v*11 - k
						}
					}
					out[i] = v*2 + 0.5
				}
				return out
			}},
			{kernel: "jb", want: func(in []float32) []float32 {
				out := make([]float32, len(in))
				for i, v := range in {
					for j := range 2 + i&1 {
						k := float32(j)
						switch (i + 2) % 6 {
						case 0:
							v = v*2 + k
						case 1:
							v += 9
						case 2:
							v = v*0.5 - k
						case 3:
							v -= 4 * k
						case 4:
							v = v*0.25 + 1
						case 5:
							v = v + 1000 - k
						}
					}
					out[i] = v
				}
				return out
			}},
		},
	},
}

// each returns an error naming what if some object fails ok.
func each(objs []*cubin.File, ok func(*cubin.File) bool, what string) error {
	for i, f := range objs {
		if !ok(f) {
			return fmt.Errorf("unit %d has no %s", i, what)
		}
	}
	return nil
}

// affine returns the function setting each element x to a*x + b.
func affine(a, b float32) func([]float32) []float32 {
	return func(in []float32) []float32 {
		out := make([]float32, len(in))
		for i, x := range in {
			out[i] = a*x + b
		}
		return out
	}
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
			if p.check != nil {
				if err := p.check(objs); err != nil {
					t.Fatalf("nvcc output does not test the case: %v", err)
				}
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
			for _, img := range []struct {
				linker string
				data   []byte
			}{{"cubin.Link", ours}, {"nvJitLink", r.CUBIN}} {
				vetLinked(t, img.linker, img.data)
				for _, run := range p.runs {
					want := run.want(input)
					got := runLinked(t, dev, buf, img.data, run, input, p.setup)
					for i := range want {
						if got[i] != want[i] {
							t.Fatalf("%s: %s: x[%d] = %v, want %v", img.linker, run.kernel, i, got[i], want[i])
						}
					}
					t.Logf("%s: %s: %d threads correct", img.linker, run.kernel, n)
				}
			}
		})
	}
}

// runLinked loads image, fills its constant arrays, makes run over in
// and returns the buffer. For the call-and-global program it also
// checks the global counter.
func runLinked(t *testing.T, dev *cuda.Device, buf cuda.Slice[float32], image []byte, run linkRun, in []float32, setup map[string]func(int) float32) []float32 {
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
		fn, err := mod.Function(run.kernel)
		if err != nil {
			return err
		}
		p := buf.Ptr()
		if err := fn.LaunchKernel(driver.Dims(1, 1, 1), driver.Dims(uint32(len(in)), 1, 1), run.shared, 0, []unsafe.Pointer{unsafe.Pointer(&p)}); err != nil {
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
