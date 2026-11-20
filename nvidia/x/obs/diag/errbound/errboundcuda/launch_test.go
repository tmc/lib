package errboundcuda

import (
	"context"
	"testing"

	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/obs/diag/errbound"
)

// reverse stages x in dynamic shared memory and writes it reversed, so a
// launch that drops Launch.Shared fails or reads garbage.
const reverse = `extern "C" __global__ void reverse(const float* x, float* y, int n) {
    extern __shared__ float buf[];
    int i = threadIdx.x;
    if (i < n) buf[i] = x[i];
    __syncthreads();
    if (i < n) y[i] = buf[n - 1 - i];
}`

func reverseCase() (*Launch, errbound.Task) {
	const n = 256
	g := errbound.NewGraph()
	x := g.Input("x", n)
	g.Output(x)
	l := &Launch{Source: reverse, Entry: "reverse", Block: [3]int{n}, Shared: 4 * n,
		Args: []Arg{Input(0), Output(0), Int(n)}}
	return l, errbound.Task{Name: "reverse", Graph: g, Precision: errbound.FP32}
}

func checkReverse(t *testing.T, k errbound.Kernel) {
	t.Helper()
	in := []float64{}
	for i := range 256 {
		in = append(in, float64(i))
	}
	out := [][]float64{make([]float64, 256)}
	if err := k(context.Background(), [][]float64{in}, out); err != nil {
		t.Fatal(err)
	}
	for i, v := range out[0] {
		if v != in[255-i] {
			t.Fatalf("y[%d] = %v, want %v", i, v, in[255-i])
		}
	}
}

func TestSharedHost(t *testing.T) {
	if testing.Short() {
		t.Skip("compiles with cudahostemu")
	}
	l, task := reverseCase()
	k, err := l.Host(context.Background(), t.TempDir(), task.Graph)
	if err != nil {
		t.Fatal(err)
	}
	checkReverse(t, k)
}

func TestSharedDevice(t *testing.T) {
	dev, err := cuda.NewDevice(0)
	if err != nil {
		t.Skipf("no CUDA device: %v", err)
	}
	defer dev.Close()
	l, task := reverseCase()
	k, free, err := l.Device(dev, task.Graph)
	if err != nil {
		t.Fatal(err)
	}
	defer free()
	checkReverse(t, k)
}
