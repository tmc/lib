package ptxcubin_test

import (
	"context"
	"fmt"
	"log"

	"github.com/tmc/lib/nvidia/x/compile/ptxcubin"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/isa/ptx/ptxbuild"
)

// vectorAdd builds c[i] = a[i] + b[i] for i < n.
func vectorAdd() *ptxbuild.Module {
	m := ptxbuild.NewModule("8.8", "sm_121a")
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
	f.If(p).Inst("bra", done)
	off := f.Reg(ptxbuild.U64)
	f.Inst("mul.wide.u32", off, i, ptxbuild.Imm(4))
	a, b, c := f.Reg(ptxbuild.F32), f.Reg(ptxbuild.F32), f.Reg(ptxbuild.F32)
	f.Inst("ld.global.f32", a, f.Index(bases[0], off).Addr(0))
	f.Inst("ld.global.f32", b, f.Index(bases[1], off).Addr(0))
	f.Inst("add.rn.f32", c, a, b)
	f.Inst("st.global.f32", f.Index(bases[2], off).Addr(0), c)
	f.Mark(done)
	f.Inst("ret")
	return m
}

// This example builds a kernel, compiles it, and runs it on device 0.
// It needs nvJitLink or ptxas and an sm_121a device.
func Example() {
	mod, err := vectorAdd().Module()
	if err != nil {
		log.Fatal(err)
	}
	res, err := ptxcubin.Compile(context.Background(), []byte(mod.String()), ptxcubin.Options{})
	if err != nil {
		log.Fatal(err)
	}

	dev, err := cuda.NewDevice(0)
	if err != nil {
		log.Fatal(err)
	}
	defer dev.Close()
	m, err := cuda.LoadModule(dev, res.CUBIN)
	if err != nil {
		log.Fatal(err)
	}
	defer m.Close()
	k, err := m.Function("vadd")
	if err != nil {
		log.Fatal(err)
	}

	const n = 1000
	x, y := make([]float32, n), make([]float32, n)
	for i := range x {
		x[i], y[i] = float32(i), float32(2*i)
	}
	var bufs [3]cuda.Slice[float32]
	for i := range bufs {
		if bufs[i], err = cuda.Alloc[float32](dev, n); err != nil {
			log.Fatal(err)
		}
		defer bufs[i].Close()
	}
	if err := bufs[0].CopyFromHost(x); err != nil {
		log.Fatal(err)
	}
	if err := bufs[1].CopyFromHost(y); err != nil {
		log.Fatal(err)
	}
	if err := k.Grid((n+255)/256, 1, 1).Block(256, 1, 1).Launch(bufs[0], bufs[1], bufs[2], uint32(n)); err != nil {
		log.Fatal(err)
	}
	z := make([]float32, n)
	if err := bufs[2].CopyToHost(z); err != nil {
		log.Fatal(err)
	}
	fmt.Println(res.Tool, z[1], z[n-1])
}

// A virtual target has no CUBIN; Options.Arch names the physical one.
func ExampleCompile_virtualTarget() {
	src := []byte(".version 8.8\n.target compute_90\n.address_size 64\n")
	_, err := ptxcubin.Compile(context.Background(), src, ptxcubin.Options{})
	fmt.Println(err)
	// Output: ptxcubin: compute_90 is not a physical target; set Options.Arch
}
