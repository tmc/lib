package cudadiagdemo

import (
	"context"
	"math"
	"os"
	"testing"

	"github.com/tmc/lib/nvidia/x/cuptiactivity"
)

func TestNativeBoundsRefuseBeforeAdmission(t *testing.T) {
	for _, cfg := range []NativeConfig{{Elements: 0, Rounds: 1}, {Elements: 1 << 21, Rounds: 1}, {Elements: 1, Rounds: 65}, {Device: -1, Elements: 1, Rounds: 1}} {
		if result, err := RunNative(context.Background(), cfg); err == nil || result != nil {
			t.Fatalf("invalid bounds admitted: %+v", cfg)
		}
	}
}
func TestNativeOracle(t *testing.T) {
	for _, output := range [][]float32{{3, 5}, {3, 6}, {3, float32(math.NaN())}, {3, float32(math.Inf(1))}, {}} {
		err := checkNativeOutput([]float32{1, 2}, output)
		if len(output) == 2 && output[1] == 5 {
			if err != nil {
				t.Fatal(err)
			}
		} else if err == nil {
			t.Fatalf("incorrect output accepted: %v", output)
		}
	}
}
func TestNativeCaptureCompleteness(t *testing.T) {
	if nativeCaptureComplete(cuptiactivity.Result{}) || nativeCaptureComplete(cuptiactivity.Result{Closed: true}) {
		t.Fatal("empty capture qualified")
	}
}
func TestNativePhysical(t *testing.T) {
	if os.Getenv("GPUDIAGDEMO_NATIVE_TEST") != "1" {
		t.Skip("opt-in physical GPU execution requires GPUDIAGDEMO_NATIVE_TEST=1 and canonical lease")
	}
	result, err := RunNative(context.Background(), NativeConfig{Elements: 4096, Rounds: 2})
	if err != nil {
		t.Fatal(err)
	}
	if result.Synthetic || result.Qualification != "partial" || len(result.Trials) != 4 {
		t.Fatalf("invalid native receipt: %+v", result)
	}
	for _, trial := range result.Trials {
		if !trial.Correct || len(trial.Calls) != 4 || trial.OutputSHA256 == "" {
			t.Fatalf("invalid physical trial: %+v", trial)
		}
	}
}
