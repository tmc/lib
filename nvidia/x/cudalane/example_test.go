package cudalane_test

import (
	"fmt"
	"log"

	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cudalane"
	"github.com/tmc/lib/nvidia/x/cudamem"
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
	var x cudamem.Slice[float32]
	lane, err := cudalane.New(stream, nil, func(l *cudalane.Lane) error {
		mod, err := cuda.LoadModule(dev, ptx)
		if err != nil {
			return fmt.Errorf("load kernels: %w", err)
		}
		l.Defer(mod.Close)
		x = cudamem.AllocIn[float32](l.Arena(), "x", 1024)
		return nil
	})
	if err != nil {
		log.Fatal(err) // New has closed stream.
	}
	defer lane.Close()
	fmt.Println(x.Len())
}

var ptx []byte
