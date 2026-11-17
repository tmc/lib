package lane_test

import (
	"fmt"
	"log"

	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cuda/lane"
)

// This example builds a lane with its own module and activations on a new
// stream. It needs a CUDA device, so it has no output to check.
func Example() {
	dev, err := cuda.NewDevice(0)
	if err != nil {
		log.Fatal(err)
	}
	defer dev.Close()
	stream, err := dev.NewStream()
	if err != nil {
		log.Fatal(err)
	}
	var x cuda.Slice[float32]
	l, err := lane.New(stream, nil, func(l *lane.Lane) error {
		mod, err := cuda.LoadModule(dev, ptx)
		if err != nil {
			return fmt.Errorf("load kernels: %w", err)
		}
		l.Defer(mod.Close)
		x = cuda.AllocIn[float32](l.Arena(), "x", 1024)
		return nil
	})
	if err != nil {
		log.Fatal(err) // New has closed stream.
	}
	defer l.Close()
	fmt.Println(x.Len())
}

var ptx []byte
