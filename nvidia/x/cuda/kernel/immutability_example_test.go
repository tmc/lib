package kernel_test

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/cuda/kernel"
)

func ExampleNewArtifactFromSpec() {
	a, err := kernel.NewArtifactFromSpec(kernel.ArtifactSpec{
		Kind: kernel.KindPTX, Raw: []byte("fixture ptx"), EntryPoint: "first", Target: "sm_80",
	})
	if err != nil {
		fmt.Println(err)
		return
	}
	s := a.Spec()
	s.EntryPoint = "second"
	b, err := kernel.NewArtifactFromSpec(s)
	if err != nil {
		fmt.Println(err)
		return
	}
	fmt.Println(a.EntryPoint(), b.EntryPoint(), a.Digest() == b.Digest(), *a == *b)
	// Output: first second true false
}
