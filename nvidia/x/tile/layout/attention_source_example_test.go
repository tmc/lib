package layout_test

import (
	"fmt"
	"strings"

	tilelayout "github.com/tmc/lib/nvidia/x/tile/layout"
)

func ExamplePipelineSchedule_AttentionSource() {
	layout := tilelayout.AttentionLayout{Keys: 5, HeadDim: 3, TileSize: 2}
	payload, err := layout.PayloadBytes()
	if err != nil {
		panic(err)
	}
	schedule, err := tilelayout.BuildWarpSpecializedSchedule(2, payload, 3)
	if err != nil {
		panic(err)
	}
	source, schema, err := schedule.AttentionSource("attention", layout)
	if err != nil {
		panic(err)
	}
	fmt.Println(payload, len(schema.Params), strings.Contains(source, "u[d]/l"))
	// Output: 32 2 true
}
