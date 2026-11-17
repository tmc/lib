package train_test

import (
	"fmt"
	"strings"

	nntrain "github.com/tmc/lib/nvidia/x/nn/train"
)

func ExampleEmitPackedReLUMaskSource() {
	cfg := nntrain.ReLUMaskConfig{
		FuncPrefix:            "cudaoptim",
		HiddenDim:             512,
		BatchSize:             256,
		UseBF16WorkingWeights: true,
	}
	src, err := nntrain.EmitPackedReLUMaskSource(cfg)
	if err != nil {
		panic(err)
	}
	mask, post := nntrain.PackReLUMaskHost([]float32{-1.5, 2.0, 0.0, 3.5})
	dx, err := nntrain.ApplyReLUMaskBackwardHost([]float32{0.5, 0.5, 0.5, 0.5}, mask)
	if err != nil {
		panic(err)
	}
	fmt.Printf("words=%d bytes=%d ballot=%t mask=0x%02x post=%v dx=%v\n",
		cfg.MaskWords(), cfg.MaskBytes(),
		strings.Contains(src, "__ballot_sync"),
		mask[0], post, dx)
	// Output:
	// words=4096 bytes=16384 ballot=true mask=0x0a post=[0 2 0 3.5] dx=[0 0.5 0 0.5]
}
