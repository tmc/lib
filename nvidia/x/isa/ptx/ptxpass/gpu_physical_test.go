//go:build ptxpass_physical

package ptxpass

// The GPU checks for ptxbuild and ptxpass: build a vector-add kernel
// with ptxbuild, compile it with nvJitLink through x/compile, launch it
// on the device and check every output; then check that DeadRegs and
// TimingProbe rewrites of it compute bit-identical results. Run under
// the host's GPU lease:
//
//	go test -tags ptxpass_physical -run Physical -v ./x/isa/ptx/ptxpass
//
// PTXPASS_ARCH sets the target (default sm_121a, the GB10).

import (
	"math"
	"os"
	"runtime"
	"slices"
	"testing"
	"unsafe"

	"github.com/tmc/lib/nvidia/driver"
	rawnvjitlink "github.com/tmc/lib/nvidia/nvjitlink"
	"github.com/tmc/lib/nvidia/x/compile/nvjitlink"
	"github.com/tmc/lib/nvidia/x/isa/ptx/ptxast"
	"github.com/tmc/lib/nvidia/x/isa/ptx/ptxbuild"
)

func arch() string {
	if a := os.Getenv("PTXPASS_ARCH"); a != "" {
		return a
	}
	return "sm_121a"
}

// vectorAdd builds c[i] = a[i] + b[i] for i < n. With dead, it also
// computes values nothing stores, which DeadRegs must delete: it returns
// how many instructions those are.
func vectorAdd(t *testing.T, dead bool) (*ptxast.Module, int) {
	t.Helper()
	m := ptxbuild.NewModule("8.8", arch())
	f := m.Entry("vadd")
	var bases [3]*ptxbuild.Ptr
	for i, name := range []string{"a", "b", "c"} {
		bases[i] = f.GlobalPtr(f.Param(ptxbuild.U64, name))
	}
	n := f.Reg(ptxbuild.U32)
	f.Inst("ld.param.u32", n, ptxbuild.Addr(f.Param(ptxbuild.U32, "n"), 0))
	i := f.GlobalThreadIndex()
	done := f.Label("done")
	p := f.Reg(ptxbuild.Pred)
	f.Inst("setp.ge.u32", p, i, n)
	f.If(p).Inst("bra.uni", done)
	planted := 0
	if dead {
		x, y, z := f.Reg(ptxbuild.U32), f.Reg(ptxbuild.U32), f.Reg(ptxbuild.F32)
		f.Inst("mul.lo.s32", x, i, ptxbuild.Imm(7))
		f.Inst("add.s32", y, x, n)
		f.Inst("cvt.rn.f32.u32", z, y)
		planted = 3
	}
	off := f.Reg(ptxbuild.U64)
	f.Inst("mul.wide.u32", off, i, ptxbuild.Imm(4))
	var x [3]*ptxbuild.Ptr
	for k := range x {
		x[k] = f.Index(bases[k], off)
	}
	a, b, c := f.Reg(ptxbuild.F32), f.Reg(ptxbuild.F32), f.Reg(ptxbuild.F32)
	f.Inst("ld.global.f32", a, x[0].Addr(0))
	f.Inst("ld.global.f32", b, x[1].Addr(0))
	if dead {
		w := f.Reg(ptxbuild.F32)
		f.Inst("mul.rn.f32", w, a, b)
		planted++
	}
	f.Inst("add.rn.f32", c, a, b)
	f.Inst("st.global.f32", x[2].Addr(0), c)
	f.Mark(done)
	f.Inst("ret")
	mod, err := m.Module()
	if err != nil {
		t.Fatal(err)
	}
	return mod, planted
}

func check(t *testing.T, err error) {
	t.Helper()
	if err != nil {
		t.Fatal(err)
	}
}

// run compiles mod, launches vadd over n elements and returns c and the
// module's probe counters, if it has them.
func run(t *testing.T, mod *ptxast.Module, a, b []float32) (c []float32, probe [2]uint64, hasProbe bool) {
	t.Helper()
	cubin, err := link([]byte(mod.String()), arch())
	check(t, err)
	m, err := driver.ModuleLoadData(cubin)
	check(t, err)
	defer func() { check(t, m.Close()) }()
	fn, err := m.Function("vadd")
	check(t, err)
	n := uint32(len(a))
	size := uint(len(a) * 4)
	var ptrs [3]driver.DevicePtr
	for k := range ptrs {
		ptrs[k], err = driver.MemAllocBytes(size)
		check(t, err)
		defer func() { check(t, ptrs[k].Free()) }()
	}
	check(t, ptrs[0].CopyFromHostPtr(unsafe.Pointer(&a[0]), size))
	check(t, ptrs[1].CopyFromHostPtr(unsafe.Pointer(&b[0]), size))
	const block = 256
	grid := (n + block - 1) / block
	args := []unsafe.Pointer{unsafe.Pointer(&ptrs[0]), unsafe.Pointer(&ptrs[1]), unsafe.Pointer(&ptrs[2]), unsafe.Pointer(&n)}
	check(t, fn.LaunchKernel(driver.Dim3{X: grid, Y: 1, Z: 1}, driver.Dim3{X: block, Y: 1, Z: 1}, 0, 0, args))
	check(t, driver.CtxSynchronize())
	c = make([]float32, len(a))
	check(t, ptrs[2].CopyToHostPtr(unsafe.Pointer(&c[0]), size))
	if g, nbytes, err := m.Global(ProbeSymbol("vadd")); err == nil {
		if nbytes != 16 {
			t.Fatalf("probe counters are %d bytes, want 16", nbytes)
		}
		check(t, g.CopyToHostPtr(unsafe.Pointer(&probe[0]), 16))
		hasProbe = true
	}
	return c, probe, hasProbe
}

func TestPhysical(t *testing.T) {
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	check(t, driver.Init(0))
	dev, err := driver.DeviceGet(0)
	check(t, err)
	ctx, err := dev.PrimaryCtxRetain()
	check(t, err)
	defer func() { check(t, dev.PrimaryCtxRelease()) }()
	check(t, ctx.SetCurrent())

	// n is not a multiple of the block, so the bounds check matters.
	const n = 1<<20 + 37
	a, b := make([]float32, n), make([]float32, n)
	for i := range a {
		a[i] = float32(i)*0.5 - 1000
		b[i] = float32(math.Sin(float64(i)))
	}

	base, _ := vectorAdd(t, false)
	var want []float32
	t.Run("BuildVectorAdd", func(t *testing.T) {
		c, _, has := run(t, base, a, b)
		if has {
			t.Fatal("unprobed module has probe counters")
		}
		for i := range c {
			if w := a[i] + b[i]; math.Float32bits(c[i]) != math.Float32bits(w) {
				t.Fatalf("c[%d] = %g, want %g", i, c[i], w)
			}
		}
		want = c
		t.Logf("%s: ptxbuild vadd over %d elements matches the host bit for bit", arch(), n)
	})
	if want == nil {
		t.FailNow()
	}

	t.Run("DeadRegs", func(t *testing.T) {
		mod, planted := vectorAdd(t, true)
		f := mod.Func("vadd")
		removed := RemoveDeadRegs(f)
		if removed != planted {
			t.Fatalf("DeadRegs deleted %d instructions, planted %d", removed, planted)
		}
		got := opcodes(f)
		if exp := opcodes(base.Func("vadd")); !slices.Equal(got, exp) {
			t.Fatalf("after DeadRegs:\n%q\nwant\n%q", got, exp)
		}
		c, _, _ := run(t, mod, a, b)
		if !bitsEqual(c, want) {
			t.Fatal("DeadRegs output differs from the original kernel's")
		}
		t.Logf("deleted %d planted instructions; output bit-identical", removed)
	})

	t.Run("TimingProbe", func(t *testing.T) {
		mod, _ := vectorAdd(t, false)
		if _, err := Run(mod, TimingProbe{}); err != nil {
			t.Fatal(err)
		}
		c, probe, has := run(t, mod, a, b)
		if !has {
			t.Fatalf("no %s in the probed module", ProbeSymbol("vadd"))
		}
		if !bitsEqual(c, want) {
			t.Fatal("probed output differs from the original kernel's")
		}
		const block = 256
		threads := uint64((n + block - 1) / block * block)
		if probe[1] != threads {
			t.Fatalf("probe counted %d exits, launched %d threads", probe[1], threads)
		}
		if probe[0] == 0 {
			t.Fatal("probe measured no elapsed time")
		}
		t.Logf("%d exits, mean %.1f ns per thread (%%globaltimer); output bit-identical", probe[1], float64(probe[0])/float64(probe[1]))
	})
}

func opcodes(f *ptxast.Func) []string {
	var ops []string
	for _, in := range ptxast.Instrs(f.Body) {
		ops = append(ops, in.Opcode())
	}
	return ops
}

func bitsEqual(x, y []float32) bool {
	if len(x) != len(y) {
		return false
	}
	for i := range x {
		if math.Float32bits(x[i]) != math.Float32bits(y[i]) {
			return false
		}
	}
	return true
}

func link(ptxText []byte, arch string) ([]byte, error) {
	res, err := nvjitlink.LinkWithOptions([]nvjitlink.Input{{Name: "m.ptx", Kind: rawnvjitlink.InputPtx, Data: ptxText}}, nvjitlink.WithArch(arch))
	if err != nil {
		if res != nil {
			return nil, &linkError{err, res.ErrorLog}
		}
		return nil, err
	}
	return res.CUBIN, nil
}

type linkError struct {
	err error
	log string
}

func (e *linkError) Error() string { return e.err.Error() + "\n" + e.log }
