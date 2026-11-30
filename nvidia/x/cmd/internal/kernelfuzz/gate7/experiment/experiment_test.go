package experiment_test

import (
	"context"
	"errors"
	"fmt"
	"slices"
	"testing"

	"github.com/tmc/lib/nvidia/x/cmd/internal/kernelfuzz/gate7/experiment"
)

func ExampleRun() {
	r, err := experiment.Run(context.Background(), experiment.Config{Arm: experiment.Constant, Count: 4, Batch: 2}, func(_ context.Context, in experiment.Input) (experiment.Observation, error) {
		return experiment.Observation{Output: in.Reference(), Blocks: []uint16{1}}, nil
	})
	fmt.Println(r.Complete, r.Completed, len(r.Findings), err)
	// Output: true 4 0 <nil>
}

func ExampleInput_Reference() {
	fmt.Println((experiment.Input{Variant: 2, Value: -3}).Reference())
	// Output: 6
}

func TestArmsUseDeterministicBatchedFeedback(t *testing.T) {
	collect := func(arm experiment.Arm) []experiment.Input {
		t.Helper()
		var inputs []experiment.Input
		var blocks [2]uint16 // exercise borrowed storage reused by evaluator
		r, err := experiment.Run(t.Context(), experiment.Config{Arm: arm, Count: 81, Batch: 8, Seed: 19}, func(_ context.Context, in experiment.Input) (experiment.Observation, error) {
			inputs = append(inputs, in)
			if in.Value < -32 || in.Value > 31 || in.Variant > 3 {
				t.Fatalf("out-of-envelope input %+v", in)
			}
			blocks[0], blocks[1] = uint16(in.Variant), uint16(int(in.Value)+36)
			out := in.Reference()
			if in.Variant == 2 {
				out++
			}
			return experiment.Observation{Output: out, Blocks: blocks[:]}, nil
		})
		if err != nil || !r.Complete || r.Attempted != 81 || r.Completed != 81 || len(r.Findings) != 1 || r.Findings[0].Input.Variant != 2 {
			t.Fatalf("arm %d: result = %+v, error = %v", arm, r, err)
		}
		return inputs
	}
	guided, constant, shuffled := collect(experiment.Guided), collect(experiment.Constant), collect(experiment.Shuffled)
	for _, tt := range []struct {
		arm  experiment.Arm
		want []experiment.Input
	}{{experiment.Guided, guided}, {experiment.Constant, constant}, {experiment.Shuffled, shuffled}} {
		if got := collect(tt.arm); !slices.Equal(got, tt.want) {
			t.Fatalf("arm %d changed sequence on replay", tt.arm)
		}
		if !slices.Equal(guided[:8], tt.want[:8]) {
			t.Fatalf("arm %d differed before first feedback batch", tt.arm)
		}
	}
	if slices.Equal(guided, constant) || slices.Equal(guided, shuffled) || slices.Equal(constant, shuffled) {
		t.Fatal("at least two arms produced identical selection for the entire fixture")
	}
}

func TestRunRejectsInvalidCompletion(t *testing.T) {
	for _, tt := range []struct {
		name string
		obs  experiment.Observation
		err  error
	}{
		{"device_error", experiment.Observation{}, errors.New("readback failed")},
		{"missing_feedback", experiment.Observation{Output: 1}, nil},
		{"fixed_mismatch", experiment.Observation{Output: 1000, Blocks: []uint16{1}}, nil},
	} {
		t.Run(tt.name, func(t *testing.T) {
			r, err := experiment.Run(t.Context(), experiment.Config{Arm: experiment.Guided, Count: 4, Batch: 2}, func(context.Context, experiment.Input) (experiment.Observation, error) {
				return tt.obs, tt.err
			})
			if err == nil || r.Complete || r.Attempted != 1 || r.Completed != 0 || len(r.Findings) != 0 {
				t.Fatalf("result = %+v, error = %v", r, err)
			}
		})
	}
}
