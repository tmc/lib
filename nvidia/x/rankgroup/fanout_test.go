package rankgroup

import (
	"errors"
	"math"
	"os"
	"runtime"
	"slices"
	"strconv"
	"sync/atomic"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/hoststate"
	"github.com/tmc/lib/nvidia/x/racktopology"
	"github.com/tmc/lib/nvidia/x/stepdesc"
)

func allActive(n int) stepdesc.Header {
	var h stepdesc.Header
	for r := range n {
		h.SetActive(r, 0)
	}
	return h
}

// rowsFor plans rank+1 rows for every rank.
func rowsFor(rank int, step uint64) []stepdesc.Row {
	rows := make([]stepdesc.Row, rank+1)
	for i := range rows {
		rows[i] = stepdesc.Row{Token: int32(step), Pos: int32(i), Seq: uint32(rank)}
	}
	return rows
}

// A fakeClock moves only when a test advances it, so a deadline passes
// when the test says and never because the host is loaded.
type fakeClock struct{ t atomic.Int64 }

func (c *fakeClock) now() time.Duration      { return time.Duration(c.t.Load()) }
func (c *fakeClock) advance(d time.Duration) { c.t.Add(int64(d)) }

// waitFor waits on the host's clock until cond holds. It waits on
// progress, not time: the minute is only a backstop against a hang.
func waitFor(t *testing.T, what string, cond func() bool) {
	t.Helper()
	for end := time.Now().Add(time.Minute); !cond(); runtime.Gosched() {
		if time.Now().After(end) {
			t.Fatalf("timed out waiting for %s", what)
		}
	}
}

// acked reports whether every rank but those in except has acknowledged
// step.
func (f *Fanout) acked(step uint64, except ...int) bool {
	for r, rk := range f.ranks {
		if !slices.Contains(except, r) && rk.ack.Load() <= step {
			return false
		}
	}
	return true
}

type stepOut struct {
	res *StepResult
	err error
}

// stepAfter runs step on f, waits until every rank but except has
// acknowledged it, advances clk by d, and returns the step's outcome.
func stepAfter(t *testing.T, f *Fanout, clk *fakeClock, h stepdesc.Header, d time.Duration, except ...int) (*StepResult, error) {
	t.Helper()
	step := f.step
	out := make(chan stepOut, 1)
	go func() {
		res, err := f.Step(h)
		out <- stepOut{res, err}
	}()
	waitFor(t, "acknowledgements", func() bool { return f.acked(step, except...) })
	clk.advance(d)
	select {
	case o := <-out:
		return o.res, o.err
	case <-time.After(time.Minute):
		t.Fatalf("step %d did not return after the clock passed its deadline", step)
		return nil, nil
	}
}

func tray(t int) []int { return []int{4 * t, 4*t + 1, 4*t + 2, 4*t + 3} }

func TestFanoutSteps(t *testing.T) {
	clk := new(fakeClock)
	f, err := NewFanout(FanoutConfig{Ranks: 10, Topology: racktopology.GB300NVL72, Epoch: 7, Deadline: time.Millisecond, Plan: rowsFor, Clock: clk.now})
	if err != nil {
		t.Fatal(err)
	}
	for s := range 50 {
		res, err := f.Step(allActive(10))
		if err != nil {
			t.Fatalf("step %d: %v", s, err)
		}
		for r, rs := range res.Ranks {
			if rs.Cause != stepdesc.AbortNone || rs.Ack != 0 || res.Latency != 0 {
				t.Fatalf("step %d rank %d: %+v, step latency %v; want no time on a clock that has not moved", s, r, rs, res.Latency)
			}
		}
	}
	stops, err := f.Stop(time.Minute)
	if err != nil {
		t.Fatal(err)
	}
	for r, st := range stops {
		if st.Cause != stepdesc.AbortShutdown {
			t.Errorf("rank %d stopped with %v, want shutdown", r, st.Cause)
		}
	}
}

func TestNewFanoutRejects(t *testing.T) {
	for _, c := range []FanoutConfig{
		{Ranks: 0, Topology: racktopology.GB300NVL72, Deadline: time.Second},
		{Ranks: stepdesc.MaxRanks + 1, Topology: racktopology.GB300NVL72, Deadline: time.Second},
		{Ranks: 8, Topology: racktopology.Topology{Trays: 2}, Deadline: time.Second},
		{Ranks: 73, Topology: racktopology.GB300NVL72, Deadline: time.Second},
		{Ranks: 8, Topology: racktopology.GB300NVL72},
	} {
		if _, err := NewFanout(c); err == nil {
			t.Errorf("NewFanout(%+v) succeeded", c)
		}
	}
}

// TestFanoutDrills checks that each failure stops the group at the step
// deadline, that every rank reports the same cause from the shared table,
// and that the step names exactly the ranks at fault. The clock is fake:
// it passes the deadline only once every healthy rank has acknowledged,
// so the outcome does not depend on the host's load.
func TestFanoutDrills(t *testing.T) {
	const (
		ranks    = 16
		deadline = 20 * time.Millisecond
		failAt   = 3
	)
	tests := []struct {
		name    string
		cfg     func(*FanoutConfig)
		advance time.Duration // how far to move the clock at the failing step
		cause   uint32
		culprit []int
	}{
		{
			name: "rank stalls in its wait",
			cfg: func(c *FanoutConfig) {
				c.Stall = func(r int, s uint64) bool { return r == 6 && s == failAt }
			},
			advance: deadline + 1,
			cause:   stepdesc.AbortDeadline,
			culprit: []int{6},
		},
		{
			name: "descriptor channel to a tray cut",
			cfg: func(c *FanoutConfig) {
				c.Hop1 = func(tray int, s uint64) (time.Duration, bool) { return 0, !(tray == 2 && s >= failAt) }
			},
			advance: deadline + 1,
			cause:   stepdesc.AbortDeadline,
			culprit: tray(2),
		},
		{
			name: "tray late past the deadline",
			cfg: func(c *FanoutConfig) {
				c.Hop1 = func(tray int, s uint64) (time.Duration, bool) {
					if tray == 3 && s == failAt {
						return 2 * deadline, true
					}
					return 0, true
				}
			},
			advance: 2 * deadline,
			cause:   stepdesc.AbortDeadline,
			culprit: tray(3),
		},
		{
			name: "rank from an old epoch",
			cfg: func(c *FanoutConfig) {
				c.RankEpoch = func(r int) uint64 { return c.Epoch - boolInt(r == 1) }
			},
			cause:   stepdesc.AbortStaleEpoch,
			culprit: []int{1},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			clk := new(fakeClock)
			c := FanoutConfig{Ranks: ranks, Topology: racktopology.GB300NVL72, Epoch: 5, Deadline: deadline, Plan: rowsFor, Clock: clk.now}
			tt.cfg(&c)
			f, err := NewFanout(c)
			if err != nil {
				t.Fatal(err)
			}
			var res *StepResult
			var step int
			for step = range failAt + 1 {
				if step < failAt || tt.advance == 0 {
					res, err = f.Step(allActive(ranks))
				} else {
					res, err = stepAfter(t, f, clk, allActive(ranks), tt.advance, tt.culprit...)
				}
				if err != nil {
					break
				}
			}
			if !errors.Is(err, ErrAborted) {
				t.Fatalf("step %d: err = %v, want ErrAborted", step, err)
			}
			if want := failAt * boolInt(tt.advance != 0); uint64(step) != want {
				t.Errorf("aborted at step %d, want %d", step, want)
			}
			if res.Cause != tt.cause {
				t.Errorf("step %d: cause %s, want %s", step, stepdesc.AbortName(res.Cause), stepdesc.AbortName(tt.cause))
			}
			var culprits []int
			for r, rs := range res.Ranks {
				if rs.Cause != stepdesc.AbortNone {
					culprits = append(culprits, r)
					if rs.Cause != tt.cause {
						t.Errorf("rank %d at fault reports %s, want %s", r, stepdesc.AbortName(rs.Cause), stepdesc.AbortName(tt.cause))
					}
				}
			}
			if !slices.Equal(culprits, tt.culprit) {
				t.Errorf("ranks at fault %v, want %v", culprits, tt.culprit)
			}
			if _, err := f.Step(allActive(ranks)); !errors.Is(err, ErrAborted) {
				t.Errorf("step after abort: err = %v, want ErrAborted", err)
			}
			stops, err := f.Stop(time.Minute)
			if err != nil {
				t.Fatal(err)
			}
			for r, st := range stops {
				// The clock has not moved since the abort.
				if st.Cause != tt.cause || st.After != 0 {
					t.Errorf("rank %d stopped with %s %v after the abort, want %s at once", r, stepdesc.AbortName(st.Cause), st.After, stepdesc.AbortName(tt.cause))
				}
			}
		})
	}
}

func boolInt(b bool) uint64 {
	if b {
		return 1
	}
	return 0
}

// TestFanoutNoAbortCheckHangs is the abort path's positive control: with
// the ranks' abort check disabled, a stalled rank's drill no longer stops
// the group, so the drill test above measures the mechanism.
func TestFanoutNoAbortCheckHangs(t *testing.T) {
	clk := new(fakeClock)
	const deadline = 10 * time.Millisecond
	c := FanoutConfig{Ranks: 8, Topology: racktopology.GB300NVL72, Epoch: 1, Deadline: deadline, Clock: clk.now,
		Stall: func(r int, s uint64) bool { return r == 3 && s == 1 }}
	f, err := newFanout(c, false)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := f.Step(allActive(8)); err != nil {
		t.Fatal(err)
	}
	if _, err := stepAfter(t, f, clk, allActive(8), deadline+1, 3); !errors.Is(err, ErrAborted) {
		t.Fatalf("err = %v, want ErrAborted", err)
	}
	// The ranks can never stop, so a short wait shows it at any load.
	if _, err := f.Stop(100 * time.Millisecond); err == nil {
		t.Fatal("ranks stopped without checking the abort word")
	}
}

// TestFanoutPlantedTrayDelay plants a 100 us hop-1 delay on odd steps of
// one tray of 64 ranks. On the fake clock the delay shows exactly: that
// tray's ranks acknowledge delayed steps 100 us after the planner's
// write, and every other acknowledgement takes no time.
func TestFanoutPlantedTrayDelay(t *testing.T) {
	const (
		ranks   = 64
		planted = 100 * time.Microsecond
		slow    = 9
		steps   = 20
	)
	delayed := func(s uint64) bool { return s%2 == 1 }
	clk := new(fakeClock)
	f, err := NewFanout(FanoutConfig{
		Ranks: ranks, Topology: racktopology.GB300NVL72, Epoch: 1, Deadline: time.Second, Plan: rowsFor, Clock: clk.now,
		Hop1: func(tray int, s uint64) (time.Duration, bool) {
			if tray == slow && delayed(s) {
				return planted, true
			}
			return 0, true
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	defer f.Stop(time.Minute)
	for s := range uint64(steps) {
		var res *StepResult
		if delayed(s) {
			res, err = stepAfter(t, f, clk, allActive(ranks), planted, tray(slow)...)
		} else {
			res, err = f.Step(allActive(ranks))
		}
		if err != nil {
			t.Fatalf("step %d: %v", s, err)
		}
		var wantLatency time.Duration
		for r, rs := range res.Ranks {
			var want time.Duration
			if r/4 == slow && delayed(s) {
				want, wantLatency = planted, planted
			}
			if rs.Ack != want {
				t.Errorf("step %d rank %d (tray %d): acknowledged %v after the write, want %v", s, r, r/4, rs.Ack, want)
			}
		}
		if res.Latency != wantLatency {
			t.Errorf("step %d: latency %v, want %v", s, res.Latency, wantLatency)
		}
	}
}

// TestFanoutRealClock runs on the host's clock with a deadline no load
// reaches, and checks only what holds at any load: every step completes,
// no rank acknowledges later than the step's latency, and no rank of the
// delayed tray acknowledges a delayed step sooner than the delay.
func TestFanoutRealClock(t *testing.T) {
	const planted = 100 * time.Microsecond
	f, err := NewFanout(FanoutConfig{
		Ranks: 16, Topology: racktopology.GB300NVL72, Epoch: 1, Deadline: time.Minute, Plan: rowsFor,
		Hop1: func(tray int, s uint64) (time.Duration, bool) {
			if tray == 2 && s%2 == 1 {
				return planted, true
			}
			return 0, true
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	for s := range uint64(100) {
		res, err := f.Step(allActive(16))
		if err != nil {
			t.Fatalf("step %d: %v", s, err)
		}
		for r, rs := range res.Ranks {
			if rs.Ack > res.Latency {
				t.Errorf("step %d rank %d: acknowledged at %v, after the step's latency %v", s, r, rs.Ack, res.Latency)
			}
			if r/4 == 2 && s%2 == 1 && rs.Ack < planted {
				t.Errorf("step %d rank %d: acknowledged a delayed step %v after the write, want at least %v", s, r, rs.Ack, planted)
			}
		}
	}
	stops, err := f.Stop(time.Minute)
	if err != nil {
		t.Fatal(err)
	}
	for r, st := range stops {
		if st.Cause != stepdesc.AbortShutdown {
			t.Errorf("rank %d stopped with %s, want shutdown", r, stepdesc.AbortName(st.Cause))
		}
	}
}

// pct returns the nearest-rank p-th percentile of sorted d.
func pct(d []time.Duration, p float64) time.Duration {
	return d[max(0, int(math.Ceil(p*float64(len(d))))-1)]
}

// TestFanoutTable logs the M1 tables when FANOUT_TABLE_STEPS is set: the
// fan-out latency to 64 ranks in trays of 4, and planning time against
// tray count at 64 ranks. All numbers are host latency: they bound the
// protocol and the Go code, not a NIC or NVLink.
func TestFanoutTable(t *testing.T) {
	steps, _ := strconv.Atoi(os.Getenv("FANOUT_TABLE_STEPS"))
	if steps <= 0 {
		t.Skip("set FANOUT_TABLE_STEPS to run")
	}
	// The table is a measurement: on a busy host it measures the other
	// tenants, so it fails there rather than print their numbers.
	hoststate.RequireQuiet(t, 0.5)
	const ranks = 64
	// plan spends about 2 us per rank, a stand-in for one DP rank's batch.
	plan := func(rank int, s uint64) []stepdesc.Row {
		for t0 := time.Now(); time.Since(t0) < 2*time.Microsecond; {
		}
		return rowsFor(rank%8, s)
	}
	t.Logf("host latency, %s/%s, %d CPUs, GOMAXPROCS %d, %d steps per row", runtime.GOOS, runtime.GOARCH, runtime.NumCPU(), runtime.GOMAXPROCS(0), steps)
	t.Logf("%5s %6s %10s %10s %10s %14s %14s %s", "trays", "/tray", "p50", "p99", "max", "plan/rank p50", "plan/tray p99", "false aborts")
	for _, perTray := range []int{64, 32, 16, 8, 4} {
		cfg := FanoutConfig{Ranks: ranks, Topology: racktopology.Topology{Trays: ranks / perTray, GPUsPerTray: perTray}, Epoch: 1, Deadline: time.Second, Plan: plan}
		f, err := NewFanout(cfg)
		if err != nil {
			t.Fatal(err)
		}
		lat := make([]time.Duration, 0, steps)
		var rankPlan, trayPlan []time.Duration
		aborts := 0
		for range steps {
			res, err := f.Step(allActive(ranks))
			if errors.Is(err, ErrAborted) {
				// A healthy rank starved past the deadline: a false abort.
				// Count it, keep its latency, and start a new group.
				aborts++
				lat = append(lat, res.Latency)
				f.Stop(time.Second)
				if f, err = NewFanout(cfg); err != nil {
					t.Fatal(err)
				}
				continue
			}
			if err != nil {
				t.Fatal(err)
			}
			lat = append(lat, res.Latency)
			for tr := 0; tr < ranks; tr += perTray {
				var sum time.Duration
				for _, rs := range res.Ranks[tr : tr+perTray] {
					rankPlan = append(rankPlan, rs.Plan)
					sum += rs.Plan
				}
				trayPlan = append(trayPlan, sum)
			}
		}
		f.Stop(time.Second)
		slices.Sort(lat)
		slices.Sort(rankPlan)
		slices.Sort(trayPlan)
		t.Logf("%5d %6d %10v %10v %10v %14v %14v %d", ranks/perTray, perTray, pct(lat, .5), pct(lat, .99), lat[len(lat)-1], pct(rankPlan, .5), pct(trayPlan, .99), aborts)
	}
}
