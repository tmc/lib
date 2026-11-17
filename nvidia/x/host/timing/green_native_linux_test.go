//go:build linux

package timing_test

import (
	"context"
	"os"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/host/timing"
	"github.com/tmc/lib/nvidia/x/tile/mega"
)

// TestNativeCorun co-runs a Llama 3.2 1B decode step, with benchmark
// weights, beside cudamega's background tile on a green context of about
// CORUN_BG_FRACTION_PCT percent (default 17) of the SMs. The foreground
// runs in two ways, chosen by CORUN_FOREGROUND (shared, partitioned or,
// by default, both):
//
//   - shared: in the primary context on every SM, the tile's included;
//   - partitioned: on a stream in a second green context, the rest of
//     the plan's SMs, with its persistent grid sized to them.
//
// Each way runs two arms: blocks of CORUN_BG_ITERS iterations (default
// 1024), sized from cudamega's TestNativeBackgroundBlockTime to stay under
// 20 µs (12.2 µs on GB10; 64 iters, 1.3 µs, spends the 1<<20 budget within
// an A/B block there), and blocks of CORUN_BG_LONG_ITERS (default 50
// times as many). The partitioned arms are logged.
//
// The shared arms are the negative control. The decode kernel's persistent
// grid barrier needs a CTA on every SM, and the tile holds its partition's
// SMs until it yields, which only Stop asks, so no step can finish beside
// it, whatever the block length. Each shared run therefore uses
// [corun.Plan.Patience]: a step still running at the deadline stops the
// tile, and three such steps end the segment. The test asserts the
// starvation directly: no together step ends while the tile is resident,
// so every one is late and attainment is 0; once the tile leaves, the
// rest of a step takes no longer than an alone step; and the median alone
// step of the same blocks stays under the deadline.
//
// Before the partitioned arms the foreground's green stream runs
// cudagreen's SM probe unless CORUN_PROBE_FOREGROUND=0. Each arm has its
// own deadline, CORUN_ARM_TIMEOUT_MIN minutes (default 5). An arm that
// outlives it leaves the process with status 3 and the count of completed
// steps, without freeing anything, since a stuck device would block every
// free.
//
// Each arm's block length must have a block time measured on the device
// (see cudamega.LookupBlockTime); cudamega.OpenGreenTile refuses others.
func TestNativeCorun(t *testing.T) {
	if os.Getenv("CORUN_NATIVE") != "1" {
		t.Skip("set CORUN_NATIVE=1 to co-run on device 0")
	}
	modes := []string{"shared", "partitioned"}
	switch m := os.Getenv("CORUN_FOREGROUND"); m {
	case "", "both":
	case "shared", "partitioned":
		modes = []string{m}
	default:
		t.Fatalf("CORUN_FOREGROUND=%q: want shared, partitioned or both", m)
	}
	r := openRig(t)
	ctx, cancel := context.WithTimeout(context.Background(), 40*time.Minute)
	defer cancel()
	iters := envInt(t, "CORUN_BG_ITERS", 1024)

	for _, mode := range modes {
		runner := r.runner(t, ctx, mode)
		attain := map[string]float64{}
		for _, arm := range []struct {
			name  string
			iters int
		}{
			{"short", iters},
			{"long", envInt(t, "CORUN_BG_LONG_ITERS", 50*iters)},
		} {
			name := r.arch + "/" + mode + "/" + arm.name
			tile := r.tile(t, ctx, name, mega.BackgroundTile{Iters: uint32(arm.iters)})
			plan := timing.CorunPlan{Steps: 50, Warmup: 10, Blocks: 8}
			if mode == "shared" {
				plan.Patience, plan.Unit = 3, time.Microsecond
			}
			g := r.run(t, ctx, name, runner, tile, plan)
			t.Logf("%s foreground, %s blocks of %d iters\n%v", mode, arm.name, arm.iters, g)
			attain[arm.name] = g.Attainment.Value
			if mode != "shared" {
				continue
			}
			segs := 2 * plan.Blocks
			if g.Late != g.Together.N || g.Cut != segs || g.Attainment.Value != 0 || g.Together.P50 < g.Deadline {
				t.Errorf("shared/%s: %d of %d together steps late, %d of %d segments cut, attainment %.3f, together p50 %.4g against deadline %.4g: want every step late and none before the deadline",
					arm.name, g.Late, g.Together.N, g.Cut, segs, g.Attainment.Value, g.Together.P50, g.Deadline)
			}
			if g.Resident != 0 {
				t.Errorf("shared/%s: %d together steps ended with the tile resident, want 0", arm.name, g.Resident)
			}
			if g.Tail.N != g.Late || !(g.Tail.P50 <= g.Alone.P99) {
				t.Errorf("shared/%s: tail %+v after the tile left, want %d steps with p50 at most the alone p99 %.4g", arm.name, g.Tail, g.Late, g.Alone.P99)
			}
			if g.Alone.N != segs*plan.Steps || !(g.Alone.P50 < g.Deadline) {
				t.Errorf("shared/%s: alone %+v, want %d steps with p50 under the deadline %.4g", arm.name, g.Alone, segs*plan.Steps, g.Deadline)
			}
		}
		if err := runner.Close(); err != nil {
			t.Errorf("%s: close runner: %v", mode, err)
		}
		if mode == "shared" && attain["long"] >= 0.5 {
			t.Errorf("shared foreground, long blocks: attainment %.3f, want under 0.5: the control did not collapse it", attain["long"])
		}
	}
}
