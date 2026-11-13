package servecert_test

import (
	"errors"
	"fmt"
	"log"

	"github.com/tmc/lib/nvidia/x/cudaadmit"
	"github.com/tmc/lib/nvidia/x/servecert"
)

func Example() {
	cubin, dis := fixture(nil)
	k, err := servecert.NewKernel(cubin, dis, "fill")
	if err != nil {
		log.Fatal(err)
	}
	m := &servecert.Manifest{
		Version:  servecert.Version,
		Model:    servecert.Bind([]byte(`{"hidden_size":2048}`), nil, servecert.Tested),
		Settings: servecert.Bind([]byte(`{}`), nil, servecert.Tested),
		Kernels:  []servecert.Kernel{k},
	}
	img := servecert.Image{
		Model:    []byte(`{"hidden_size":2048}`),
		Settings: []byte(`{}`),
		Modules:  []servecert.Module{{Cubin: cubin, Kernels: []string{"fill"}}},
	}
	fmt.Println("certified:", m.Check(img) == nil)

	img.Model = []byte(`{"hidden_size":4096}`)
	var r *cudaadmit.Refusal
	fmt.Println("other model refused:", errors.As(m.Check(img), &r))
	// Output:
	// certified: true
	// other model refused: true
}
