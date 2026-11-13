package cudahostemu_test

import (
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"slices"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/internal/testdeadline"

	"github.com/tmc/lib/nvidia/x/cudahostemu"
)

// emu runs p and returns its buffers. It skips the test without a compiler.
func emu(t *testing.T, p cudahostemu.Program) (map[string][]byte, error) {
	t.Helper()
	out, err := cudahostemu.Run(testdeadline.Context(t), t.TempDir(), p)
	if errors.Is(err, cudahostemu.ErrNoCompiler) {
		t.Skip(err)
	}
	return out, err
}

func words(b []byte) []uint32 {
	w := make([]uint32, len(b)/4)
	for i := range w {
		w[i] = binary.LittleEndian.Uint32(b[4*i:])
	}
	return w
}

func bytesOf(w []uint32) []byte {
	b := make([]byte, 4*len(w))
	for i, v := range w {
		binary.LittleEndian.PutUint32(b[4*i:], v)
	}
	return b
}

// dynRevSource is a kernel whose only scratch space is dynamic shared
// memory: each block scales its n inputs into the region, and after a
// barrier every thread reads the element another thread wrote. It is the
// same text on the emulator and, through NVRTC, on a device.
const dynRevSource = `
extern "C" __global__ void dyn_rev(const unsigned int* in, unsigned int* out, int n) {
    extern __shared__ unsigned int s[];
    const int t = threadIdx.x, base = blockIdx.x * n;
    for (int i = t; i < n; i += blockDim.x) s[i] = in[base + i] * 3u + blockIdx.x;
    __syncthreads();
    for (int i = t; i < n; i += blockDim.x) out[base + i] = s[n - 1 - i];
}`

const dynRevBlocks, dynRevThreads = 3, 32

// dynRevSizes are the two launch sizes, in bytes of dynamic shared memory.
var dynRevSizes = []int{96, 320}

func dynRevInput(n int) []uint32 {
	in := make([]uint32, dynRevBlocks*n)
	for i := range in {
		in[i] = uint32(i*i + 7)
	}
	return in
}

// dynRevWant is dyn_rev computed in Go.
func dynRevWant(in []uint32, n int) []uint32 {
	want := make([]uint32, len(in))
	for b := range dynRevBlocks {
		for i := range n {
			want[b*n+i] = in[b*n+n-1-i]*3 + uint32(b)
		}
	}
	return want
}

func dynRevEmu(t *testing.T, bytes int) []uint32 {
	t.Helper()
	n := bytes / 4
	out, err := emu(t, cudahostemu.Program{
		Source: dynRevSource,
		Launch: fmt.Sprintf("eg_emu_launch(dim3(%d), dim3(%d), %d, dyn_rev, in, out, %d)", dynRevBlocks, dynRevThreads, bytes, n),
		Buffers: []cudahostemu.Buffer{
			{Name: "in", CType: "unsigned int", Data: bytesOf(dynRevInput(n))},
			{Name: "out", CType: "unsigned int", Data: cudahostemu.Poison(4 * dynRevBlocks * n)},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	return words(out["out"])
}

// TestDynamicSharedTwoSizes launches one kernel that declares
// "extern __shared__ unsigned int s[]" with two sizes of dynamic shared
// memory and checks both against a Go computation.
func TestDynamicSharedTwoSizes(t *testing.T) {
	for _, bytes := range dynRevSizes {
		t.Run(fmt.Sprint(bytes), func(t *testing.T) {
			t.Parallel()
			n := bytes / 4
			got, want := dynRevEmu(t, bytes), dynRevWant(dynRevInput(n), n)
			if !slices.Equal(got, want) {
				t.Errorf("%d bytes:\n got %v\nwant %v", bytes, got, want)
			}
		})
	}
}

// TestDynamicSharedLaunchSize checks that the region has the launch's size
// and no more: a kernel that writes the element one past it fails the run,
// at every size including zero, and one that reads it reads 0xff bytes.
func TestDynamicSharedLaunchSize(t *testing.T) {
	const src = `
__global__ void past(unsigned int* out, int i, int store) {
    extern __shared__ unsigned int s[];
    if (threadIdx.x != 0) return;
    if (store) s[i] = 7u;
    else out[0] = s[i];
}`
	for _, tt := range []struct {
		bytes, index int
		store        bool
		wantErr      string // "" for success
	}{
		{96, 24, true, "past the launch's 96 bytes"},
		{320, 24, true, ""},
		{320, 80, true, "past the launch's 320 bytes"},
		{0, 0, true, "past the launch's 0 bytes"},
		{0, 0, false, ""},
		{96, 24, false, ""},
	} {
		t.Run(fmt.Sprintf("%d/%d/%v", tt.bytes, tt.index, tt.store), func(t *testing.T) {
			t.Parallel()
			out, err := emu(t, cudahostemu.Program{
				Source:  src,
				Flags:   []string{"-DEG_EMU_ZERO_SMEM"},
				Launch:  fmt.Sprintf("eg_emu_launch(dim3(2), dim3(32), %d, past, out, %d, %v)", tt.bytes, tt.index, tt.store),
				Buffers: []cudahostemu.Buffer{{Name: "out", CType: "unsigned int", Data: make([]byte, 4)}},
			})
			if tt.wantErr != "" {
				if err == nil || !strings.Contains(err.Error(), tt.wantErr) {
					t.Fatalf("err = %v, want one containing %q", err, tt.wantErr)
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			if got := words(out["out"])[0]; !tt.store && got != 0xffffffff {
				t.Errorf("read past %d zeroed bytes = %#x, want 0xffffffff", tt.bytes, got)
			}
		})
	}
}

// TestDynamicSharedPerBlock runs every block of a grid at once. Each block
// fills its region with its own values, waits until every block has, and
// reads its own back: the regions are distinct storage.
func TestDynamicSharedPerBlock(t *testing.T) {
	const src = `
__global__ void own(unsigned int* out, unsigned int* arrived, int n) {
    extern __shared__ unsigned int s[];
    const int t = threadIdx.x;
    for (int i = t; i < n; i += blockDim.x) s[i] = 1000u * (blockIdx.x + 1) + i;
    __syncthreads();
    if (t == 0) {
        atomicAdd(arrived, 1u);
        while (atomicAdd(arrived, 0u) < gridDim.x) {}
    }
    __syncthreads();
    for (int i = t; i < n; i += blockDim.x) out[blockIdx.x * n + i] = s[i];
}`
	const blocks, n = 6, 40
	out, err := emu(t, cudahostemu.Program{
		Source:   src,
		Schedule: cudahostemu.Schedule{Concurrent: true},
		Launch:   fmt.Sprintf("eg_emu_launch(dim3(%d), dim3(32), %d, own, out, arrived, %d)", blocks, 4*n, n),
		Buffers: []cudahostemu.Buffer{
			{Name: "out", CType: "unsigned int", Data: cudahostemu.Poison(4 * blocks * n)},
			{Name: "arrived", CType: "unsigned int", Data: make([]byte, 4)},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	for i, got := range words(out["out"]) {
		if want := uint32(1000*(i/n+1) + i%n); got != want {
			t.Fatalf("block %d element %d = %d, want %d", i/n, i%n, got, want)
		}
	}
}

// TestDynamicSharedAliases checks that every extern __shared__ array,
// whatever its element type and scope, names the start of one region, which
// the kernel carves up by hand, and that the region is 1024-byte aligned.
func TestDynamicSharedAliases(t *testing.T) {
	const src = `
extern __shared__ float f[];  // namespace scope

__global__ void alias(unsigned int* out, int n) {
    extern __shared__ unsigned int u[];
    extern __shared__ __align__(16) unsigned char raw[];
    float* upper = reinterpret_cast<float*>(raw) + n;  // the second half
    const int t = threadIdx.x;
    f[t] = (float)(t + 1);
    upper[t] = -(float)(t + 1);
    __syncthreads();
    out[t] = u[n - 1 - t];
    out[n + t] = u[n + n - 1 - t];
    if (t == 0) {
        out[2 * n] = (void*)u == (void*)raw && (void*)f == (void*)raw && (float*)f + n == upper;
        out[2 * n + 1] = (unsigned int)((uintptr_t)raw % 1024);
    }
}`
	const n = 32
	out, err := emu(t, cudahostemu.Program{
		Source:  src,
		Launch:  fmt.Sprintf("eg_emu_launch(dim3(1), dim3(%d), %d, alias, out, %d)", n, 8*n, n),
		Buffers: []cudahostemu.Buffer{{Name: "out", CType: "unsigned int", Data: cudahostemu.Poison(4 * (2*n + 2))}},
	})
	if err != nil {
		t.Fatal(err)
	}
	got := words(out["out"])
	for i := range n {
		if want := math.Float32bits(float32(n - i)); got[i] != want {
			t.Errorf("lower[%d] = %#x, want %#x", i, got[i], want)
		}
		if want := math.Float32bits(-float32(n - i)); got[n+i] != want {
			t.Errorf("upper[%d] = %#x, want %#x", i, got[n+i], want)
		}
	}
	if got[2*n] != 1 {
		t.Errorf("the three arrays do not share one base")
	}
	if got[2*n+1] != 0 {
		t.Errorf("base address is %d mod 1024, want 0", got[2*n+1])
	}
}

// TestDynamicSharedWithStatic mixes a static __shared__ array with dynamic
// shared memory: they are separate storage, and filling one leaves the
// other alone.
func TestDynamicSharedWithStatic(t *testing.T) {
	const src = `
__global__ void mixed(const unsigned int* in, unsigned int* out, int n) {
    __shared__ unsigned int stat[32];
    extern __shared__ unsigned int dyn[];
    const int t = threadIdx.x;
    stat[t] = in[t] + 1u;
    for (int i = t; i < n; i += blockDim.x) dyn[i] = in[i] * 5u;
    __syncthreads();
    out[t] = stat[31 - t];
    for (int i = t; i < n; i += blockDim.x) out[32 + i] = dyn[n - 1 - i];
    if (t == 0) {
        const char *a = (const char*)stat, *b = (const char*)dyn;
        out[32 + n] = b >= a + sizeof stat || b + 4 * n <= a;
    }
}`
	const n = 72
	in := make([]uint32, n)
	for i := range in {
		in[i] = uint32(3*i + 2)
	}
	out, err := emu(t, cudahostemu.Program{
		Source: src,
		Launch: fmt.Sprintf("eg_emu_launch(dim3(1), dim3(32), %d, mixed, in, out, %d)", 4*n, n),
		Buffers: []cudahostemu.Buffer{
			{Name: "in", CType: "unsigned int", Data: bytesOf(in)},
			{Name: "out", CType: "unsigned int", Data: cudahostemu.Poison(4 * (32 + n + 1))},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	got := words(out["out"])
	for i := range 32 {
		if want := in[31-i] + 1; got[i] != want {
			t.Errorf("static[%d] = %d, want %d", i, got[i], want)
		}
	}
	for i := range n {
		if want := in[n-1-i] * 5; got[32+i] != want {
			t.Errorf("dynamic[%d] = %d, want %d", i, got[32+i], want)
		}
	}
	if got[32+n] != 1 {
		t.Errorf("static and dynamic shared memory overlap")
	}
}

func TestRewriteExternShared(t *testing.T) {
	for _, tt := range []struct {
		name, in, want string
	}{
		{"none", "__global__ void k() { __shared__ int s[4]; }", "__global__ void k() { __shared__ int s[4]; }"},
		{"body",
			"void k() { extern __shared__ float s[]; }",
			"void k() { float (&s)[] = eg_emu_dynamic_shared_array<float []>(); }"},
		{"namespace scope",
			"extern __shared__ float s[];\nvoid k() {}",
			"static const eg_emu_dynamic_shared<float > s{};\nvoid k() {}"},
		{"inside namespace and linkage specification",
			"namespace a { extern \"C\" { extern __shared__ int s[]; } }",
			"namespace a { extern \"C\" { static const eg_emu_dynamic_shared<int > s{}; } }"},
		{"extern C kernel",
			"extern \"C\" __global__ void k() { extern __shared__ int s[]; }",
			"extern \"C\" __global__ void k() { int (&s)[] = eg_emu_dynamic_shared_array<int []>(); }"},
		{"alignment and two-word type",
			"void k() { extern __shared__ __align__(16) unsigned char raw[]; }",
			"void k() { unsigned char (&raw)[] = eg_emu_dynamic_shared_array<unsigned char []>(); }"},
		{"alignment after the type",
			"void k() { extern __shared__ float alignas(64) s [ ] ; }",
			"void k() { float (&s)[] = eg_emu_dynamic_shared_array<float []>(); }"},
		{"further bounds",
			"void k() { extern __shared__ float m[][8]; }",
			"void k() { float (&m)[][8] = eg_emu_dynamic_shared_array<float [][8]>(); }"},
		{"pointer elements and template type",
			"template <class T> void k() { extern __shared__ T* p[]; }",
			"template <class T> void k() { T* (&p)[] = eg_emu_dynamic_shared_array<T* []>(); }"},
		{"line numbers kept",
			"void k() {\n  extern __shared__\n    float s[];\n  s[0] = 1; }",
			"void k() {\n  float (&s)[] = eg_emu_dynamic_shared_array<float []>();\n\n  s[0] = 1; }"},
		{"comments and strings",
			"// extern __shared__ float a[];\n/* { */ const char* m = \"{ extern __shared__ float b[];\"; char c = '{';\nextern __shared__ float s[];",
			"// extern __shared__ float a[];\n/* { */ const char* m = \"{ extern __shared__ float b[];\"; char c = '{';\nstatic const eg_emu_dynamic_shared<float > s{};"},
		{"after a body",
			"void a() { if (1) { } }\nextern __shared__ int s[];\nvoid b() { for (;;) { extern __shared__ int d[]; } }",
			"void a() { if (1) { } }\nstatic const eg_emu_dynamic_shared<int > s{};\nvoid b() { for (;;) { int (&d)[] = eg_emu_dynamic_shared_array<int []>(); } }"},
		{"macro body",
			"#define SMEM(T, name) \\\n    extern __shared__ __align__(16) unsigned char raw_[]; \\\n    T* name = reinterpret_cast<T*>(raw_)\nvoid k() { SMEM(float, s); }",
			"#define SMEM(T, name) \\\n    unsigned char (&raw_)[] = eg_emu_dynamic_shared_array<unsigned char []>(); \\\n    T* name = reinterpret_cast<T*>(raw_)\nvoid k() { SMEM(float, s); }"},
		{"static shared and other externs untouched",
			"extern int g[];\nvoid k() { __shared__ float s[8]; extern __shared__ float d[4]; }",
			"extern int g[];\nvoid k() { __shared__ float s[8]; extern __shared__ float d[4]; }"},
	} {
		if got := cudahostemu.RewriteExternShared(tt.in); got != tt.want {
			t.Errorf("%s:\n got %q\nwant %q", tt.name, got, tt.want)
		}
	}
}

func ExampleRewriteExternShared() {
	fmt.Println(cudahostemu.RewriteExternShared(`__global__ void k(float* x) {
    extern __shared__ float s[];
    s[threadIdx.x] = x[threadIdx.x];
}`))
	// Output:
	// __global__ void k(float* x) {
	//     float (&s)[] = eg_emu_dynamic_shared_array<float []>();
	//     s[threadIdx.x] = x[threadIdx.x];
	// }
}
