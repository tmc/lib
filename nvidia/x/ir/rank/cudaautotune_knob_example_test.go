package rank_test

import (
	"context"
	"fmt"
	nvrtc "github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"github.com/tmc/lib/nvidia/x/host/timing"
	cudaautotune "github.com/tmc/lib/nvidia/x/ir/rank"
	"github.com/tmc/lib/nvidia/x/isa/ptx"
	"strings"
)

// modelEval stands in for a compiler and a GPU. It reads the block size
// back from the edited source and times a kernel whose cost is smallest
// at 128 threads.
type modelEval struct{ tick float64 }

func (e *modelEval) Build(ctx context.Context, c cudaautotune.Config, src cudaautotune.Sources) (*cudaautotune.Build, error) {
	var block int
	if _, err := fmt.Sscanf(src["scale.cu"], "#define BLOCK %d", &block); err != nil {
		return nil, err
	}
	rep, err := ptx.ParsePTXASInfo(strings.NewReader(
		"ptxas info    : Compiling entry function 'scale' for 'sm_121a'\n" +
			"ptxas info    : Function properties for scale\n" +
			"    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads\n" +
			"ptxas info    : Used 16 registers, used 0 barriers\n"))
	if err != nil {
		return nil, err
	}
	cost := map[int]float64{64: 1300, 128: 1000, 256: 1100}[block]
	arm := timeFunc(func(context.Context) (float64, error) {
		e.tick++ // a deterministic wobble, so A/A blocks are not identical
		return cost + float64(int(e.tick)%3), nil
	})
	threads := map[string]int{"scale": block}
	return &cudaautotune.Build{Compiled: cudaautotune.Compiled{Report: rep, Threads: threads}, Output: "ok", Arms: map[string]timing.PairedArm{"step": arm}}, nil
}

type timeFunc func(context.Context) (float64, error)

func (f timeFunc) Time(ctx context.Context) (float64, error) { return f(ctx) }

func ExampleLoop_Search() {
	block := &cudaautotune.Knob{
		Name:   "block",
		Values: []string{"64", "128", "256"},
		Edits: func(v string) []cudaautotune.Edit {
			return []cudaautotune.Edit{{File: "scale.cu", Old: "#define BLOCK 64\n", New: "#define BLOCK " + v + "\n"}}
		},
	}
	l := &cudaautotune.Loop{
		Space:   &cudaautotune.Space{Knobs: []*cudaautotune.Knob{block}},
		Base:    cudaautotune.Sources{"scale.cu": ("#define BLOCK 64\n" + nvrtc.KernelAttr + " void scale(float *x) {}\n")},
		Eval:    &modelEval{},
		Benches: []string{"step"},
		Arch:    "sm_121a",
		Confirm: timing.Plan{Pairs: 8},
	}
	rounds, err := l.Search(context.Background(), cudaautotune.Config{"block": "64"}, 5)
	if err != nil {
		fmt.Println(err)
		return
	}
	for i, rr := range rounds {
		fmt.Printf("round %d from %s\n", i+1, rr.Incumbent.Key())
		for _, r := range rr.Results {
			fmt.Printf("  %s: %s", r.Config.Key(), r.Stage)
			if rep, ok := r.Confirm["step"]; ok {
				fmt.Printf(" %v", rep.Outcome)
			}
			fmt.Println()
		}
	}
	// Output:
	// round 1 from block=64
	//   block=128: confirm FASTER
	// round 2 from block=128
	//   block=64: screen
	//   block=256: screen
}
