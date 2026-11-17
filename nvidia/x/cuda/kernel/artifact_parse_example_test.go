package kernel_test

import (
	"encoding/json"
	"fmt"
	"strings"

	"github.com/tmc/lib/nvidia/x/cuda/kernel"
)

func ExampleParseArtifact() {
	a, err := kernel.NewArtifact(kernel.KindPTX, []byte("fixture ptx"), "k", kernel.Schema{}, "sm_80")
	if err != nil {
		fmt.Println(err)
		return
	}
	data, err := json.Marshal(a)
	if err != nil {
		fmt.Println(err)
		return
	}
	b, err := kernel.ParseArtifact(data)
	if err != nil {
		fmt.Println(err)
		return
	}
	fmt.Println(b.EntryPoint(), b.Digest() == a.Digest())

	extra := strings.Replace(string(data), `"kind":`, `"extra":1,"kind":`, 1)
	_, err = kernel.ParseArtifact([]byte(extra))
	fmt.Println(err)
	// Output:
	// k true
	// cudakernel: parse artifact: json: unknown field "extra"
}

func ExampleArtifact_Size() {
	a, err := kernel.NewArtifact(kernel.KindPTX, []byte("fixture ptx"), "k", kernel.Schema{}, "sm_80")
	if err != nil {
		fmt.Println(err)
		return
	}
	var zero kernel.Artifact
	fmt.Println(a.Size(), zero.Size())
	// Output: 11 0
}
