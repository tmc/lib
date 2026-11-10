package rankgroup

import (
	"errors"
	"math"
	"os"
	"runtime"
	"slices"
	"strconv"
	"testing"
	"time"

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

func TestFanoutSteps(t *testing.T) {
	f, err := NewFanout(FanoutConfig{Ranks: 10, RanksPerTray: 4, Epoch: 7, Deadline: time.Second, Plan: rowsFor})
	if err != nil {
		t.Fatal(err)
	}
	for s := range 50 {
		res, err := f.Step(allActive(10))
		if err != nil {
			t.Fatalf("step %d: %v", s, err)
		}
		for r, rs := range res.Ranks {
			if rs.Cause != stepdesc.AbortNone || rs.Ack <= 0 || rs.Ack > res.Latency {
				t.Fatalf("step %d rank %d: %+v, step latency %v", s, r, rs, res.Latency)
			}
		}
	}
	stops, err := f.Stop(time.Second)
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
		{Ranks: 0, RanksPerTray: 4, Deadline: time.Second},
		{Ranks: stepdesc.MaxRanks + 1, RanksPerTray: 4, Deadline: time.Second},
		{Ranks: 8, RanksPerTray: 0, Deadline: time.Second},
		{Ranks: 8, RanksPerTray: 4},
	} {
		if _, err := NewFanout(c); err == nil {
			t.Errorf("NewFanout(%+v) succeeded", c)
		}
	}
}

// TestFanoutDrills checks that each failure stops the group within the
// step deadline, that every rank reports the same cause from the shared
// table, and that the step names the rank at fault.
//
// The bounds allow slack for a loaded host, where the planner itself may
// not run for tens of milliseconds, and a healthy rank starved past the
// deadline is logged as a false abort rather than failing the test.
func TestFanoutDrills(t *testing.T) {
	const (
		ranks    = 16
		deadline = 250 * time.Millisecond
		slack    = deadline
		failAt   = 3
	)
	tests := []struct {
		name    string
		cfg     func(*FanoutConfig)
		cause   uint32
		culprit []int
	}{
		{
			name: "rank stalls in its wait",
			cfg: func(c *FanoutConfig) {
				c.Stall = func(r int, s uint64) bool { return r == 6 && s == failAt }
			},
			cause:   stepdesc.AbortDeadline,
			culprit: []int{6},
		},
		{
			name: "descriptor channel to a tray cut",
			cfg: func(c *FanoutConfig) {
				c.Hop1 = func(tray int, s uint64) (time.Duration, bool) { return 0, !(tray == 2 && s >= failAt) }
			},
			cause:   stepdesc.AbortDeadline,
			culprit: []int{8, 9, 10, 11},
		},
		{
			name: "rank late past the deadline",
			cfg: func(c *FanoutConfig) {
				c.Hop1 = func(tray int, s uint64) (time.Duration, bool) {
					if tray == 3 && s == failAt {
						return 2 * deadline, true
					}
					return 0, true
				}
			},
			cause:   stepdesc.AbortDeadline,
			culprit: []int{12, 13, 14, 15},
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
			c := FanoutConfig{Ranks: ranks, RanksPerTray: 4, Epoch: 5, Deadline: deadline, Plan: rowsFor}
			tt.cfg(&c)
			f, err := NewFanout(c)
			if err != nil {
				t.Fatal(err)
			}
			var res *StepResult
			var step int
			for step = range failAt + 1 {
				t0 := time.Now()
				res, err = f.Step(allActive(ranks))
				if wall := time.Since(t0); wall > deadline+slack {
					t.Errorf("step %d took %v, deadline %v", step, wall, deadline)
				}
				if err != nil {
					break
				}
			}
			if !errors.Is(err, ErrAborted) {
				t.Fatalf("step %d: err = %v, want ErrAborted", step, err)
			}
			if res.Cause != tt.cause {
				t.Errorf("step %d: cause %v, want %v", step, res.Cause, tt.cause)
			}
			var others []int
			for r, rs := range res.Ranks {
				switch {
				case slices.Contains(tt.culprit, r) && rs.Cause != tt.cause:
					t.Errorf("rank %d at fault reports %v, want %v", r, rs.Cause, tt.cause)
				case !slices.Contains(tt.culprit, r) && rs.Cause != stepdesc.AbortNone:
					others = append(others, r)
				}
			}
			if len(others) > 0 {
				t.Logf("false aborts: ranks %v also missed the deadline (host load)", others)
			}
			if _, err := f.Step(allActive(ranks)); !errors.Is(err, ErrAborted) {
				t.Errorf("step after abort: err = %v, want ErrAborted", err)
			}
			stops, err := f.Stop(deadline + slack)
			if err != nil {
				t.Fatal(err)
			}
			for r, st := range stops {
				if st.Cause != tt.cause || st.After > deadline+slack {
					t.Errorf("rank %d stopped with %v %v after the abort, want %v within %v", r, st.Cause, st.After, tt.cause, deadline+slack)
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
	c := FanoutConfig{Ranks: 8, RanksPerTray: 4, Epoch: 1, Deadline: 10 * time.Millisecond,
		Stall: func(r int, s uint64) bool { return r == 3 && s == 1 }}
	f := startFanout(c, false)
	var err error
	for range 2 {
		if _, err = f.Step(allActive(8)); err != nil {
			break
		}
	}
	if !errors.Is(err, ErrAborted) {
		t.Fatalf("err = %v, want ErrAborted", err)
	}
	if _, err := f.Stop(100 * time.Millisecond); err == nil {
		t.Fatal("ranks stopped without checking the abort word")
	}
}

// TestFanoutPlantedTrayDelay plants a 100 us hop-1 delay on odd steps of
// one tray of 64 ranks. No rank of that tray can acknowledge a delayed
// step sooner than 100 us after the planner's write, whatever the host's
// load; every other tray acknowledges sooner at least once.
func TestFanoutPlantedTrayDelay(t *testing.T) {
	const (
		ranks   = 64
		planted = 100 * time.Microsecond
		slow    = 9
		steps   = 200
	)
	delayed := func(s uint64) bool { return s%2 == 1 }
	f, err := NewFanout(FanoutConfig{
		Ranks: ranks, RanksPerTray: 4, Epoch: 1, Deadline: time.Second, Plan: rowsFor,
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
	defer f.Stop(time.Second)
	minOn := make([]time.Duration, ranks/4)
	minOff := make([]time.Duration, ranks/4)
	for i := range minOn {
		minOn[i], minOff[i] = math.MaxInt64, math.MaxInt64
	}
	for s := range uint64(steps) {
		res, err := f.Step(allActive(ranks))
		if err != nil {
			t.Fatal(err)
		}
		m := minOff
		if delayed(s) {
			m = minOn
		}
		for r, rs := range res.Ranks {
			m[r/4] = min(m[r/4], rs.Ack)
		}
	}
	for tray := range minOn {
		if minOff[tray] >= planted {
			t.Errorf("tray %d: undelayed steps acknowledged no sooner than %v", tray, minOff[tray])
		}
		switch {
		case tray == slow && minOn[tray] < planted:
			t.Errorf("tray %d: delayed step acknowledged %v after the write, want at least %v", tray, minOn[tray], planted)
		case tray != slow && minOn[tray] >= planted:
			t.Errorf("tray %d: steps delayed on tray %d acknowledged here no sooner than %v", tray, slow, minOn[tray])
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
		cfg := FanoutConfig{Ranks: ranks, RanksPerTray: perTray, Epoch: 1, Deadline: time.Second, Plan: plan}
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
