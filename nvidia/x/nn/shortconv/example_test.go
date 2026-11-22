package shortconv_test

import (
	"fmt"
	"log"

	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/nn/shortconv"
)

func Example() {
	weights := []uint16{cuda.BF16bits(2), cuda.BF16bits(1)}
	k, err := shortconv.New(shortconv.Config{Channels: 1, Taps: 2, Scale: 1}, weights)
	if err != nil {
		log.Fatal(err)
	}
	s, err := k.NewState(nil)
	if err != nil {
		log.Fatal(err)
	}
	y, err := s.Forward([]uint16{cuda.BF16bits(3), cuda.BF16bits(4)})
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(cuda.BF16frombits(y[0]), cuda.BF16frombits(y[1]), cuda.BF16frombits(s.History()[0]))
	// Output: 3 10 4
}

func ExampleDeviceLayout() {
	shape, err := shortconv.DeviceLayout(129, 3)
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(shortconv.DeviceEntry, shape.Blocks, shape.Threads, shape.HistoryWords)
	// Output: shortconv_bf16 2 128 258
}
