package cert_test

import (
	"errors"
	"fmt"
	"log"

	admit "github.com/tmc/lib/nvidia/x/cuda/kernel"
	"github.com/tmc/lib/nvidia/x/nn/serve/cert"
)

func Example() {
	cubin, dis := fixture(nil)
	k, err := cert.NewKernel(cubin, dis, "fill")
	if err != nil {
		log.Fatal(err)
	}
	m := &cert.Manifest{
		Version:  cert.Version,
		Model:    cert.Bind([]byte(`{"hidden_size":2048}`), nil, cert.Tested),
		Settings: cert.Bind([]byte(`{}`), nil, cert.Tested),
		Kernels:  []cert.Kernel{k},
	}
	img := cert.Image{
		Model:    []byte(`{"hidden_size":2048}`),
		Settings: []byte(`{}`),
		Modules:  []cert.Module{{Cubin: cubin, Kernels: []string{"fill"}}},
	}
	fmt.Println("certified:", m.Check(img) == nil)

	img.Model = []byte(`{"hidden_size":4096}`)
	var r *admit.Refusal
	fmt.Println("other model refused:", errors.As(m.Check(img), &r))
	// Output:
	// certified: true
	// other model refused: true
}
