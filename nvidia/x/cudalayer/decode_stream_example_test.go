package cudalayer_test

import (
	"context"
	"fmt"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cudalayer"
)

// ExampleWithDecodeStream confines a decode runner to a green context:
// its persistent grid is sized to the green context's SMs and every
// launch goes to a stream in it. It needs a GPU, so it has no output.
func ExampleWithDecodeStream() {
	ctx := context.Background()
	dev, err := cuda.NewDevice(0)
	if err != nil {
		fmt.Println(err)
		return
	}
	defer dev.Close()
	var green driver.GreenCtx // from cudagreen.Partitions.GreenCtx, with 32 SMs
	s, err := dev.NewGreenStream(green)
	if err != nil {
		fmt.Println(err)
		return
	}
	defer s.Close()
	runner, err := cudalayer.NewLlamaDecodeMegakernelGPUBenchmark(ctx, dev, cudalayer.Llama32_1BConfig(), cudalayer.WithDecodeStream(s, 32))
	if err != nil {
		fmt.Println(err)
		return
	}
	defer runner.Close()
	next, err := runner.StepDecode(ctx, 1, 0)
	fmt.Println(next, err)
}
