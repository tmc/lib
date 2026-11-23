package sass_test

import (
	"context"
	"os"
	"os/exec"
	"path/filepath"
	"testing"
	"time"
	"unsafe"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cuda/cudatest"
	"github.com/tmc/lib/nvidia/x/cuda/lock"
	"github.com/tmc/lib/nvidia/x/isa/sass"
)

// f2i64Source converts values it loads, so that nothing is folded, with
// the intrinsics: a C cast of an out-of-range value is undefined.
const f2i64Source = `
extern "C" __global__ void f2i64(unsigned long long *u, long long *s, const float *in, int n) {
	int i = threadIdx.x + blockIdx.x * blockDim.x;
	if (i >= n) return;
	u[i] = __float2ull_rz(in[i]);
	s[i] = __float2ll_rz(in[i]);
}
`

// TestF2I64Native runs F2I.U64.TRUNC and F2I.S64.TRUNC on the GPU over
// f2i64Cases and over every power of two with its neighbours, of both
// signs, and checks each pair written against the recorded value and
// against f2i64. It also checks that the kernel holds both opcodes and
// that DefsUses gives each a destination pair, the pair the results above
// 2^32 come back through. It needs LIB_CUDA_HARDWARE_TEST=1 and an
// inherited gpu-lock.
func TestF2I64Native(t *testing.T) {
	if os.Getenv("LIB_CUDA_HARDWARE_TEST") != "1" {
		t.Skip("set LIB_CUDA_HARDWARE_TEST=1 under gpu-lock to run on the GPU")
	}
	if _, err := lock.Inherited(os.Getenv); err != nil {
		t.Fatalf("LIB_CUDA_HARDWARE_TEST=1 but %v: run under gpu-lock", err)
	}
	nvcc, _ := cudatest.NVCC(t)
	dir := t.TempDir()
	cu, out := filepath.Join(dir, "f2i64.cu"), filepath.Join(dir, "f2i64.cubin")
	if err := os.WriteFile(cu, []byte(f2i64Source), 0o644); err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Minute)
	defer cancel()
	if b, err := exec.CommandContext(ctx, nvcc, "-arch=sm_121a", "-cubin", "-o", out, cu).CombinedOutput(); err != nil {
		t.Fatalf("nvcc: %v\n%s", err, b)
	}
	image, err := os.ReadFile(out)
	if err != nil {
		t.Fatal(err)
	}

	listing, err := sass.Disassembler{Path: filepath.Join(filepath.Dir(nvcc), "nvdisasm"), TempDir: dir}.Disassemble(ctx, image, sass.Options{PrintCode: true})
	if err != nil {
		t.Fatalf("nvdisasm: %v", err)
	}
	d, err := sass.ParseString(string(listing.Stdout))
	if err != nil {
		t.Fatal(err)
	}
	fn := d.Function("f2i64")
	if fn == nil {
		t.Fatal("no f2i64 in the listing")
	}
	seen := map[string]bool{}
	for _, inst := range fn.Instructions {
		if inst.Opcode != "F2I.U64.TRUNC" && inst.Opcode != "F2I.S64.TRUNC" {
			continue
		}
		seen[inst.Opcode] = true
		defs, uses, ok := sass.DefsUses(inst)
		if !ok {
			t.Fatalf("%s %s is outside the covered subset", inst.Opcode, inst.Operands)
		}
		if len(defs) != 2 || defs[1].Num != defs[0].Num+1 || len(uses) != 1 {
			t.Errorf("%s %s: defs %v, uses %v, want a destination pair and one source", inst.Opcode, inst.Operands, defs, uses)
		}
	}
	for _, op := range []string{"F2I.U64.TRUNC", "F2I.S64.TRUNC"} {
		if !seen[op] {
			t.Errorf("the kernel has no %s:\n%s", op, listing.Stdout)
		}
	}

	var input []uint32
	for _, tt := range f2i64Cases {
		input = append(input, tt.bits)
	}
	recorded := len(input)
	for exp := uint32(0); exp < 256; exp++ {
		for _, sign := range []uint32{0, 1 << 31} {
			for _, frac := range []uint32{0, 1, 1 << 22, 1<<23 - 1} {
				input = append(input, sign|exp<<23|frac)
			}
		}
	}
	n := len(input)

	dev, err := cuda.NewDevice(0)
	if err != nil {
		t.Fatal(err)
	}
	defer dev.Close()
	in, err := cuda.Alloc[uint32](dev, n)
	if err != nil {
		t.Fatal(err)
	}
	defer in.Close()
	u, err := cuda.Alloc[uint64](dev, n)
	if err != nil {
		t.Fatal(err)
	}
	defer u.Close()
	s, err := cuda.Alloc[uint64](dev, n)
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()
	if err := in.CopyFromHost(input); err != nil {
		t.Fatal(err)
	}
	// Neither output may pass on what the buffer held before the launch.
	poison := make([]uint64, n)
	for i := range poison {
		poison[i] = 0xdeadbeefdeadbeef
	}
	if err := u.CopyFromHost(poison); err != nil {
		t.Fatal(err)
	}
	if err := s.CopyFromHost(poison); err != nil {
		t.Fatal(err)
	}
	const block = 128
	err = dev.WithContext(func() error {
		mod, err := driver.ModuleLoadData(image)
		if err != nil {
			return err
		}
		defer mod.Close()
		k, err := mod.Function("f2i64")
		if err != nil {
			return err
		}
		up, sp, ip, cnt := u.Ptr(), s.Ptr(), in.Ptr(), int32(n)
		if err := k.LaunchKernel(driver.Dims(uint32((n+block-1)/block), 1, 1), driver.Dims(block, 1, 1), 0, 0,
			[]unsafe.Pointer{unsafe.Pointer(&up), unsafe.Pointer(&sp), unsafe.Pointer(&ip), unsafe.Pointer(&cnt)}); err != nil {
			return err
		}
		return driver.CtxSynchronize()
	})
	if err != nil {
		t.Fatal(err)
	}
	gotU, gotS := make([]uint64, n), make([]uint64, n)
	if err := u.CopyToHost(gotU); err != nil {
		t.Fatal(err)
	}
	if err := s.CopyToHost(gotS); err != nil {
		t.Fatal(err)
	}
	for i, tt := range f2i64Cases {
		if gotU[i] != tt.u || gotS[i] != tt.s {
			t.Errorf("%s (%#08x): device wrote U64 %#x, S64 %#x; recorded %#x, %#x", tt.name, tt.bits, gotU[i], gotS[i], tt.u, tt.s)
		}
	}
	for i, bits := range input {
		if want := f2i64(bits, false); gotU[i] != want {
			t.Errorf("F2I.U64.TRUNC of %#08x: device wrote %#x, f2i64 gives %#x", bits, gotU[i], want)
		}
		if want := f2i64(bits, true); gotS[i] != want {
			t.Errorf("F2I.S64.TRUNC of %#08x: device wrote %#x, f2i64 gives %#x", bits, gotS[i], want)
		}
	}
	t.Logf("compared %d recorded and %d swept inputs for each opcode", recorded, n-recorded)
}
