package safetensors_test

import (
	"fmt"
	"log"

	"github.com/tmc/lib/nvidia/x/host/safetensors"
)

func ExampleOpenRegular() {
	f, err := safetensors.OpenRegular("testdata/torch_save_file.hex")
	if err != nil {
		log.Fatal(err)
	}
	defer f.Close()
	info, err := f.Stat()
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(info.Name())
	// Output: torch_save_file.hex
}
