package itltail_test

import (
	"fmt"
	"strings"

	"github.com/tmc/lib/examples/internal/itltail"
)

func Example() {
	steps, err := itltail.ReadSteps(strings.NewReader(`{"step_id":1,"wall_ms":11.1,"gpu_ms":11,"decode_rows":1,"graph_or_eager":"graph_hit"}
{"step_id":2,"wall_ms":11.1,"gpu_ms":11,"decode_rows":1,"graph_or_eager":"graph_hit"}
{"step_id":3,"wall_ms":19.1,"gpu_ms":19,"decode_rows":1,"prompt_rows":300,"graph_or_eager":"graph_hit"}
`))
	if err != nil {
		panic(err)
	}
	samples := itltail.Join([]itltail.Request{{ServerReqID: "a", ITL: []float64{0.0111, 0.0191}, TokenStepIDs: []uint64{1, 2, 3}}})
	itltail.Classify(samples, steps, itltail.Baseline(steps, 1))
	for _, s := range samples {
		fmt.Printf("%.1f ms %s\n", s.ITLMs, s.Cause)
	}
	// Output:
	// 11.1 ms H4_host_or_ipc_stall
	// 19.1 ms H2_single_prompt_mixed_cost
}
