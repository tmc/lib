package astedit_test

import (
	"errors"
	"fmt"

	"github.com/tmc/lib/treesitter/astedit"
)

func ExampleSupportedLanguages() {
	fmt.Println(astedit.SupportedLanguages())
	// Output:
	// [c cpp cuda go]
}

func ExampleCheckCUDASignatureLock() {
	oldSrc := []byte(`__global__ void scale(float *x, int n) {
	int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i < n) x[i] *= 2.0f;
}
`)
	bodyEdit := []byte(`__global__ void scale(float *x, int n) {
	int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i < n) x[i] *= 4.0f;
}
`)
	sigEdit := []byte(`__global__ void scale(double *x, int n) {
	int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i < n) x[i] *= 4.0f;
}
`)

	fmt.Println("body edit ok:", astedit.CheckCUDASignatureLock(oldSrc, bodyEdit, []string{"scale"}) == nil)
	err := astedit.CheckCUDASignatureLock(oldSrc, sigEdit, []string{"scale"})
	fmt.Println("sig drift detected:", errors.Is(err, astedit.ErrSignatureDrift))
	// Output:
	// body edit ok: true
	// sig drift detected: true
}

func ExampleTextMatches() {
	ranges, err := astedit.TextMatches([]byte("a + a"), "a", 2)
	fmt.Println(ranges, err)
	// Output: [[0 1] [4 5]] <nil>
}
