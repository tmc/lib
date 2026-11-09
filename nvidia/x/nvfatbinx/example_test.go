package nvfatbinx_test

import (
	"encoding/hex"
	"fmt"
	"log"
	"os"
	"strings"

	"github.com/tmc/lib/nvidia/x/nvfatbinx"
)

func ExampleBuild() {
	_, err := nvfatbinx.Build(nil)
	fmt.Println(err)
	// Output: nvfatbinx: no inputs
}

func ExampleInput() {
	input := nvfatbinx.Input{Kind: nvfatbinx.PTX, Name: "kernel", Arch: "80"}
	fmt.Println(input.Name, input.Arch)
	// Output: kernel 80
}

func ExampleResult_Close() {
	var result nvfatbinx.Result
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
	entries, err := nvfatbinx.Inspect(data)
	if err != nil {
		log.Fatal(err)
	}
	for _, e := range entries {
		if e.Kind == nvfatbinx.CUBIN {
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
