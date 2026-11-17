package cuda_test

import (
	"fmt"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cuda"
)

func TestOwnedKernelRejectsClosed(t *testing.T) {
	for _, kernel := range []*cuda.Kernel{nil, new(cuda.Kernel)} {
		var count cuda.Counter
		if err := cuda.OwnedKernel(kernel).Count(&count).Launch(); err == nil {
			t.Fatal("closed kernel launched")
		}
		if count.Value() != 0 {
			t.Fatal("failed launch counted")
		}
	}
}

func TestBindOwnedInvalidTarget(t *testing.T) {
	for _, target := range []any{nil, new(int), &struct {
		Bad int `cuda:"Bad"`
	}{}, &struct{ hidden *cuda.Kernel }{}} {
		if err := cuda.Bind(nil, target); err == nil {
			t.Fatalf("BindOwned(nil, %T) succeeded", target)
		}
	}
	var kernels struct {
		Embed *cuda.Kernel `cuda:"EmbeddingLookup"`
	}
	err := cuda.Bind(new(cuda.Module), &kernels)
	if err == nil || !strings.Contains(err.Error(), "EmbeddingLookup") {
		t.Fatalf("BindOwned: %v", err)
	}
}

func ExampleOwnedKernel() {
	var kernel cuda.Kernel // A zero kernel has no live module.
	err := cuda.OwnedKernel(&kernel).Grid(1, 1, 1).Block(32, 1, 1).Launch()
	fmt.Println(err != nil)
	// Output: true
}

func ExampleBind() {
	var module cuda.Module // A zero module is closed.
	var kernels struct {
		Add *cuda.Kernel `cuda:"VectorAdd"`
	}
	fmt.Println(cuda.Bind(&module, &kernels) != nil)
	// Output: true
}
