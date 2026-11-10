package cudakv_test

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/cudakv"
)

func ExampleLayout() {
	l := cudakv.Layout{Codec: cudakv.FP8E4M3, Scale: cudakv.ScalePerTokenHead, Slots: 4, Layers: 16, Tokens: 2048, Heads: 8, HeadDim: 64}
	if err := l.Check(); err != nil {
		fmt.Println(err)
		return
	}
	i, _ := l.Index(1, 2, 3, 4)
	s, _ := l.ScaleIndex(1, 2, 3, 4)
	fmt.Println(l.DataBytes(), l.ScaleBytes())
	fmt.Println(i, s)
	// Output:
	// 67108864 4194304
	// 18876160 294940
}
