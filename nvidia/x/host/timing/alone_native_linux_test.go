//go:build linux

package timing_test

import (
	"context"
	"fmt"
	"os"
	"slices"
	"testing"
	"time"
)

// TestNativeDecodeAlone runs the partitioned decode with no tile for
// CORUN_ALONE_STEPS steps (default 4000, about one co-run arm), under the
// same deadline as an arm: CORUN_ARM_TIMEOUT_MIN minutes (default 5),
// after which the process exits with status 3 and the count of completed
// steps. It is the no-tile control for the decode hang: a decode error,
// such as a grid barrier timeout, fails the test with the step it
// stopped at.
func TestNativeDecodeAlone(t *testing.T) {
	if os.Getenv("CORUN_NATIVE") != "1" {
		t.Skip("set CORUN_NATIVE=1 to decode on device 0")
	}
	steps := envInt(t, "CORUN_ALONE_STEPS", 4000)
	r := openRig(t)
	ctx, cancel := context.WithTimeout(context.Background(), 60*time.Minute)
	defer cancel()
	runner := r.runner(t, ctx, "partitioned")
	defer runner.Close()
	dec := &countingDecoder{d: runner}

	armCtx, armCancel := context.WithTimeout(ctx, time.Duration(envInt(t, "CORUN_ARM_TIMEOUT_MIN", 5))*time.Minute)
	defer armCancel()
	times := make([]time.Duration, 0, steps)
	for i := range steps {
		start := time.Now()
		_, err := dec.StepDecode(armCtx, 1, 64)
		if armCtx.Err() != nil && ctx.Err() == nil {
			fmt.Fprintf(os.Stderr, "%s/partitioned/alone: hung after %d completed steps, last step started %v ago: %v\n",
				r.arch, dec.done.Load(), time.Since(time.Unix(0, dec.started.Load())), err)
			os.Exit(3)
		}
		if err != nil {
			t.Fatalf("step %d of %d: %v", i, steps, err)
		}
		times = append(times, time.Since(start))
	}
	slices.Sort(times)
	t.Logf("%s/partitioned/alone: %d steps, p50 %v, p99 %v, max %v", r.arch, len(times), times[len(times)/2], times[len(times)*99/100], times[len(times)-1])
}
