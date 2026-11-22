package rank_test

import (
	"context"
	"fmt"

	nvrtc "github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"github.com/tmc/lib/nvidia/x/host/timing"
	cudaautotune "github.com/tmc/lib/nvidia/x/ir/rank"
)

func ExampleLoop_Sweep() {
	block := &cudaautotune.Knob{
		Name:   "block",
		Values: []string{"64", "128", "256"},
		Edits: func(v string) []cudaautotune.Edit {
			return []cudaautotune.Edit{{File: "scale.cu", Old: "#define BLOCK 64\n", New: "#define BLOCK " + v + "\n"}}
		},
	}
	l := &cudaautotune.Loop{
		Space:      &cudaautotune.Space{Knobs: []*cudaautotune.Knob{block}},
		Base:       cudaautotune.Sources{"scale.cu": ("#define BLOCK 64\n" + nvrtc.KernelAttr + " void scale(float *x) {}\n")},
		Eval:       &modelEval{},
		Benches:    []string{"step"},
		Arch:       "sm_121a",
		Confirm:    timing.Plan{Pairs: 8},
		MaxConfirm: 3,
	}
	shapes, err := l.Space.Configs(16)
	if err != nil {
		fmt.Println(err)
		return
	}
	// Every shape is judged against block=64, the shape in use.
	rr, err := l.Sweep(context.Background(), cudaautotune.Config{"block": "64"}, shapes)
	if err != nil {
		fmt.Println(err)
		return
	}
	for _, r := range rr.Results {
		fmt.Printf("%s: %s", r.Config.Key(), r.Stage)
		if rep, ok := r.Confirm["step"]; ok {
			fmt.Printf(" %v", rep.Outcome)
		}
		fmt.Println()
	}
	fmt.Println("winner:", rr.Next.Key())
	// Output:
	// block=128: confirm FASTER
	// block=256: screen
	// winner: block=128
}
