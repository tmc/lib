package gotest_test

import (
	"fmt"
	"strings"

	"github.com/tmc/lib/nvidia/internal/gotest"
)

func Example() {
	const out = `{"Action":"run","Package":"p","Test":"TestA"}
{"Action":"pass","Package":"p","Test":"TestA"}
{"Action":"run","Package":"p","Test":"TestGPU"}
{"Action":"output","Package":"p","Test":"TestGPU","Output":"    no CUDA device\n"}
{"Action":"skip","Package":"p","Test":"TestGPU"}
{"Action":"pass","Package":"p"}`
	r, _ := gotest.Count(strings.NewReader(out), nil)
	fmt.Printf("passed=%d skipped=%d failed=%d err=%v\n", r.Passed, r.Skipped, r.Failed, r.Err())
	for _, t := range r.With(gotest.Skip) {
		fmt.Printf("skipped %s: %s", t.Name, strings.TrimSpace(t.Output))
	}
	// Output:
	// passed=1 skipped=1 failed=0 err=<nil>
	// skipped TestGPU: no CUDA device
}
