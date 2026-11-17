package fatbin_test

import (
	"encoding/hex"
	"fmt"
	"log"
	"os"
	"strings"

	"github.com/tmc/lib/nvidia/x/compile/fatbin"
)

func ExampleBuild() {
	_, err := fatbin.Build(nil)
	fmt.Println(err)
	// Output: nvfatbinx: no inputs
}

func ExampleInput() {
	input := fatbin.Input{Kind: fatbin.PTX, Name: "kernel", Arch: "80"}
	fmt.Println(input.Name, input.Arch)
	// Output: kernel 80
}

func ExampleResult_Close() {
	var result fatbin.Result
	fmt.Println(result.Close())
	// Output: <nil>
}

func ExampleInspect() {
	h, err := os.ReadFile("testdata/nvcc-fill/nocompress.fatbin.hex")
	if err != nil {
		log.Fatal(err)
	}
	data, err := hex.DecodeString(strings.Join(strings.Fields(string(h)), ""))
	if err != nil {
		log.Fatal(err)
	}
	entries, err := fatbin.Inspect(data)
	if err != nil {
		log.Fatal(err)
	}
	for _, e := range entries {
		if e.Kind == fatbin.CUBIN {
			fmt.Println("cubin", e.Arch)
		} else {
			fmt.Println("ptx", e.Arch)
		}
	}
	// Output:
	// ptx 121
	// cubin 121a
	// ptx 121a
}
