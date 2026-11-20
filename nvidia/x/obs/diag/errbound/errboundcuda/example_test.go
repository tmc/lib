package errboundcuda_test

import (
	"context"
	"fmt"
	"log"
	"os"

	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/obs/diag/errbound"
	"github.com/tmc/lib/nvidia/x/obs/diag/errbound/errboundcuda"
)

func ExampleLaunch_Host() {
	// The reference: y = exp(x) over 128 elements.
	g := errbound.NewGraph()
	x := g.Input("x", 128)
	g.Output(x.Exp())

	l := &errboundcuda.Launch{
		Source: `extern "C" __global__ void expk(const float* x, float* y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = __expf(x[i]);
}`,
		Entry: "expk",
		Grid:  [3]int{1},
		Block: [3]int{128},
		Args:  []errboundcuda.Arg{errboundcuda.Input(0), errboundcuda.Output(0), errboundcuda.Int(128)},
	}
	dir, err := os.MkdirTemp("", "errboundcuda")
	if err != nil {
		log.Fatal(err)
	}
	defer os.RemoveAll(dir)
	k, err := l.Host(context.Background(), dir, g)
	if err != nil {
		log.Fatal(err)
	}
	rep, err := errbound.Check(context.Background(), errbound.Task{Name: "exp", Graph: g, Precision: errbound.FP32}, k, nil)
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(rep.Verdict)
	// Output: accept
}

func ExampleOutputBF16() {
	// A kernel declared to read and write bfloat16: y = 2x.
	g := errbound.NewGraph()
	x := g.Input("x", 64)
	g.Output(x.Mul(g.Const(2)))
	l := &errboundcuda.Launch{
		Source: `extern "C" __global__ void twice(const unsigned short* x, unsigned short* y, int n) {
    int i = threadIdx.x;
    if (i < n) y[i] = (unsigned short)(__float_as_uint(2.0f * __uint_as_float((unsigned)x[i] << 16)) >> 16);
}`,
		Entry: "twice",
		Block: [3]int{64},
		Args:  []errboundcuda.Arg{errboundcuda.InputBF16(0), errboundcuda.OutputBF16(0), errboundcuda.Int(64)},
	}
	dir, err := os.MkdirTemp("", "errboundcuda")
	if err != nil {
		log.Fatal(err)
	}
	defer os.RemoveAll(dir)
	k, err := l.Host(context.Background(), dir, g)
	if err != nil {
		log.Fatal(err)
	}
	rep, err := errbound.Check(context.Background(), errbound.Task{Name: "twice", Graph: g, Precision: errbound.BF16}, k, nil)
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(rep.Verdict)
	// Output: accept
}

func ExampleLaunch_Device() {
	dev, err := cuda.NewDevice(0)
	if err != nil {
		fmt.Println("no GPU")
		return
	}
	defer dev.Close()
	g := errbound.NewGraph()
	g.Output(g.Input("x", 256).Exp())
	l := &errboundcuda.Launch{
		Source: `extern "C" __global__ void expk(const float* x, float* y) { y[threadIdx.x] = expf(x[threadIdx.x]); }`,
		Entry:  "expk",
		Block:  [3]int{256},
		Args:   []errboundcuda.Arg{errboundcuda.Input(0), errboundcuda.Output(0)},
	}
	k, free, err := l.Device(dev, g)
	if err != nil {
		log.Fatal(err)
	}
	defer free()
	rep, err := errbound.Check(context.Background(), errbound.Task{Name: "exp", Graph: g, Precision: errbound.FP32}, k, nil)
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(rep.Verdict)
}
