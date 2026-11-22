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
	"runtime"
	"slices"
	"testing"
	"unsafe"

	"github.com/tmc/lib/nvidia/driver"
	rawnvjitlink "github.com/tmc/lib/nvidia/nvjitlink"
	"github.com/tmc/lib/nvidia/x/compile/nvjitlink"
	"github.com/tmc/lib/nvidia/x/isa/ptx/ptxast"
)

func check(t *testing.T, err error) {
	t.Helper()
	if err != nil {
		t.Fatal(err)
	}
}

// run compiles mod, launches vadd over n elements in ctx and returns c
// and the module's probe counters, if it has them. A context is current
// on one OS thread, and each subtest runs on its own goroutine, so run
// pins its goroutine and makes ctx current there.
func run(t *testing.T, ctx driver.Context, mod *ptxast.Module, a, b []float32) (c []float32, probe [2]uint64, hasProbe bool) {
	t.Helper()
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	check(t, ctx.SetCurrent())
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

// TestPhysicalLink compiles the vector-add variants with nvJitLink
// without a device, so a host without a GPU lease can check them.
func TestPhysicalLink(t *testing.T) {
	for _, v := range variants(t) {
		cubin, err := link([]byte(v.mod.String()), arch())
		if err != nil {
			t.Fatalf("%s: %v", v.name, err)
		}
		t.Logf("%s: %d-byte %s cubin", v.name, len(cubin), arch())
	}
}

func TestPhysical(t *testing.T) {
	check(t, driver.Init(0))
	dev, err := driver.DeviceGet(0)
	check(t, err)
	ctx, err := dev.PrimaryCtxRetain()
	check(t, err)
	defer func() { check(t, dev.PrimaryCtxRelease()) }()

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
		c, _, has := run(t, ctx, base, a, b)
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
		got := instrs(f)
		if exp := instrs(base.Func("vadd")); !slices.Equal(got, exp) {
			t.Fatalf("after DeadRegs:\n%q\nwant\n%q", got, exp)
		}
		c, _, _ := run(t, ctx, mod, a, b)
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
		c, probe, has := run(t, ctx, mod, a, b)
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
