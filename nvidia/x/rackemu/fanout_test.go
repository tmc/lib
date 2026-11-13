package rackemu

import (
	"context"
	"errors"
	"fmt"
	"math"
	"os"
	"runtime"
	"slices"
	"strconv"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/cudahostemu"
	"github.com/tmc/lib/nvidia/x/stepdesc"
)

func TestTrays(t *testing.T) {
	tests := []struct {
		ranks, perTray int
		trays          int
		lastTray       []int
		trayOf71       int
	}{
		{ranks: 4, perTray: 4, trays: 1, lastTray: []int{0, 1, 2, 3}},
		{ranks: 8, perTray: 4, trays: 2, lastTray: []int{4, 5, 6, 7}},
		{ranks: 36, perTray: 4, trays: 9, lastTray: []int{32, 33, 34, 35}},
		{ranks: 72, perTray: 4, trays: 18, lastTray: []int{68, 69, 70, 71}},
		{ranks: 6, perTray: 4, trays: 2, lastTray: []int{4, 5}},
		{ranks: 3, perTray: 1, trays: 3, lastTray: []int{2}},
	}
	for _, tt := range tests {
		c := Config{Ranks: tt.ranks, GPUsPerTray: tt.perTray}
		if got := c.Trays(); got != tt.trays {
			t.Errorf("%d ranks in trays of %d: Trays() = %d, want %d", tt.ranks, tt.perTray, got, tt.trays)
		}
		if got := c.TrayRanks(tt.trays - 1); !slices.Equal(got, tt.lastTray) {
			t.Errorf("%d ranks in trays of %d: TrayRanks(%d) = %v, want %v", tt.ranks, tt.perTray, tt.trays-1, got, tt.lastTray)
		}
		for tray := range tt.trays {
			for _, r := range c.TrayRanks(tray) {
				if got := c.Tray(r); got != tray {
					t.Errorf("%d ranks in trays of %d: Tray(%d) = %d, want %d", tt.ranks, tt.perTray, r, got, tray)
				}
			}
		}
	}
}

func TestConfigValidate(t *testing.T) {
	ok := Config{Ranks: 72, GPUsPerTray: GB300, Steps: 1, Period: time.Millisecond, Deadline: 900 * time.Microsecond}
	tests := []struct {
		name string
		edit func(*Config)
		ok   bool
	}{
		{"ok", func(*Config) {}, true},
		{"no ranks", func(c *Config) { c.Ranks = 0 }, false},
		{"too many ranks", func(c *Config) { c.Ranks = 129 }, false},
		{"no tray", func(c *Config) { c.GPUsPerTray = 0 }, false},
		{"no steps", func(c *Config) { c.Steps = 0 }, false},
		{"no period", func(c *Config) { c.Period = 0 }, false},
		{"no deadline", func(c *Config) { c.Deadline = 0 }, false},
		{"deadline at period", func(c *Config) { c.Deadline = c.Period }, false},
	}
	for _, tt := range tests {
		c := ok
		tt.edit(&c)
		if err := c.validate(); (err == nil) != tt.ok {
			t.Errorf("%s: validate() = %v, want ok %v", tt.name, err, tt.ok)
		}
	}
}

func TestStats(t *testing.T) {
	us := func(n int) time.Duration { return time.Duration(n) * time.Microsecond }
	// Rank 0 reads steps 0-99 at 1..100 us; rank 1 misses step 99.
	r := &Result{Config: Config{Ranks: 2, GPUsPerTray: 1, Steps: 100, Deadline: us(900)}}
	r.lat = make([]int64, 200)
	r.out = make([]Outcome, 200)
	for s := range 100 {
		r.lat[s] = int64(us(s + 1))
		r.lat[100+s] = int64(us(2))
	}
	r.lat[199], r.out[199] = int64(us(950)), Missed
	tests := []struct {
		name string
		got  Stats
		want Stats
	}{
		{"rank 0", r.Summary([]int{0}, nil), Stats{N: 100, Min: us(1), P50: us(50), P99: us(99), Max: us(100)}},
		{"rank 0 even steps", r.Summary([]int{0}, func(s int) bool { return s%2 == 0 }), Stats{N: 50, Min: us(1), P50: us(49), P99: us(99), Max: us(99)}},
		{"rank 1", r.Summary([]int{1}, nil), Stats{N: 100, Missed: 1, Min: us(2), P50: us(2), P99: us(2), Max: us(950)}},
		{"total", r.Total(nil), Stats{N: 100, Missed: 1, Min: us(2), P50: us(50), P99: us(99), Max: us(950)}},
		{"none", r.Total(func(int) bool { return false }), Stats{}},
		{"tray 0", r.PerTray(nil)[0], r.Summary([]int{0}, nil)},
		{"tray 1", r.PerTray(nil)[1], r.Summary([]int{1}, nil)},
	}
	for _, tt := range tests {
		if tt.got != tt.want {
			t.Errorf("%s: got %v, want %v", tt.name, tt.got, tt.want)
		}
	}
}

// TestPlantedTrayDelay plants a 100 us hop-1 delay on odd steps of the
// last tray and checks that it shows in that tray's reads and no other's.
// The host may be loaded, and a loaded host can make every tray late on
// alternate steps, so the test compares no latency with a fixed bound.
// It relies on one fact that holds under any load, that no rank of the
// delayed tray can read a delayed step sooner than 100 us after the
// planner's write, and on a contrast that cancels whatever a step does to
// every tray: how much later a tray read odd step s than step s-1, less
// the same for the ranks of the other trays. On the delayed tray it must
// be positive in more pairs than chance allows (z at least 3); on the
// others its median must be under half the planted delay.
//
// A host that misses most deadlines cannot run the 1 ms period and hides
// the delay behind its own. Misses can pile onto a few trays, so the
// test skips when the delayed tray missed more than half its reads or
// shares fewer than minPairs step pairs with the others, and leaves
// unjudged any other tray that shares fewer than minPairs.
func TestPlantedTrayDelay(t *testing.T) {
	const (
		planted  = 100 * time.Microsecond
		minPairs = 20
	)
	for _, ranks := range []int{4, 8, 36, 72} {
		t.Run(fmt.Sprint(ranks), func(t *testing.T) {
			if testing.Short() && ranks > 8 {
				t.Skip("short")
			}
			c := Config{
				Ranks:       ranks,
				GPUsPerTray: GB300,
				Steps:       400,
				Period:      time.Millisecond,
				Deadline:    900 * time.Microsecond,
				Epoch:       3,
			}
			slow := c.Trays() - 1
			delayed := func(s int) bool { return s%2 == 1 }
			c.Hop1 = func(tray, step int) time.Duration {
				if tray == slow && delayed(step) {
					return planted
				}
				return 0
			}
			r, err := Run(context.Background(), c)
			if errors.Is(err, cudahostemu.ErrNoCompiler) {
				t.Skip(err)
			}
			if err != nil {
				t.Fatal(err)
			}
			on := r.Summary(c.TrayRanks(slow), delayed)
			t.Logf("tray %d: delayed steps %v", slow, on)
			if on.N == on.Missed {
				t.Fatalf("tray %d read no delayed step: %v", slow, on)
			}
			if on.Min < planted {
				t.Errorf("tray %d: delayed steps read %v after the planner's write, want at least %v", slow, on.Min, planted)
			}
			if st := r.Summary(c.TrayRanks(slow), nil); 2*st.Missed > st.N {
				t.Skipf("host too loaded to resolve a %v delay: tray %d missed %d of %d reads at the %v deadline", planted, slow, st.Missed, st.N, c.Deadline)
			}
			for tray := range c.Trays() {
				var rest []int
				for o := range c.Trays() {
					if o == tray || o == slow {
						continue
					}
					rest = append(rest, c.TrayRanks(o)...)
				}
				if len(rest) == 0 {
					continue
				}
				diff := contrast(r, c.TrayRanks(tray), rest)
				later := 0
				for _, x := range diff {
					if x > 0 {
						later++
					}
				}
				d := summarize(diff, 0)
				t.Logf("tray %d against the others: %v; later in %d", tray, d, later)
				if d.N < minPairs {
					if tray == slow {
						t.Skipf("host too loaded to resolve a %v delay: tray %d and the others both read only %d of %d step pairs", planted, tray, d.N, c.Steps/2)
					}
					t.Logf("tray %d not judged: both it and the others read only %d step pairs", tray, d.N)
					continue
				}
				// Where the host's own latency exceeds the delay it absorbs
				// it, which shrinks the median but leaves no pair earlier
				// than chance; so the delayed tray is judged by a sign test.
				z := float64(2*later-d.N) / math.Sqrt(float64(d.N))
				switch {
				case tray == slow && z < 3:
					t.Errorf("tray %d: delayed steps read later than the step before, relative to the other trays, in %d of %d pairs (z=%.1f), want z at least 3", tray, later, d.N, z)
				case tray != slow && d.P50 >= planted/2:
					t.Errorf("tray %d: steps delayed on tray %d read a median %v later than the step before, relative to the other trays, want under %v", tray, slow, d.P50, planted/2)
				}
			}
			t.Logf("total: %v", r.Total(nil))
		})
	}
}

// contrast returns, for odd steps s, how much later ranks a read s
// than s-1, less how much later ranks b did, each set's read of a step
// being the median over its ranks that read it. It leaves out a pair
// either set did not read.
func contrast(r *Result, a, b []int) []time.Duration {
	med := func(ranks []int, s int) (time.Duration, bool) {
		var lat []time.Duration
		for _, rank := range ranks {
			if d, o := r.At(rank, s); o == Read {
				lat = append(lat, d)
			}
		}
		if len(lat) == 0 {
			return 0, false
		}
		return summarize(lat, 0).P50, true
	}
	var diff []time.Duration
	for s := 1; s < r.Steps; s += 2 {
		a1, ok1 := med(a, s)
		a0, ok2 := med(a, s-1)
		b1, ok3 := med(b, s)
		b0, ok4 := med(b, s-1)
		if ok1 && ok2 && ok3 && ok4 {
			diff = append(diff, (a1-a0)-(b1-b0))
		}
	}
	return diff
}

// TestFanoutTable logs the fan-out latency table at the rank counts lane
// 86 measures on the rack. It runs only when RACKEMU_TABLE_STEPS is set,
// to the number of steps per rank count. Its numbers are host emulator
// latency, sensitive to the host's load, and say nothing about NVLink.
func TestFanoutTable(t *testing.T) {
	steps, _ := strconv.Atoi(os.Getenv("RACKEMU_TABLE_STEPS"))
	if steps <= 0 {
		t.Skip("set RACKEMU_TABLE_STEPS to run")
	}
	t.Logf("host emulator latency, %s/%s, %d CPUs, period 1ms, deadline 900us, hop 1 = 0", runtime.GOOS, runtime.GOARCH, runtime.NumCPU())
	t.Logf("%5s %5s  %-70s  %s", "ranks", "trays", "planner write to last rank's read", "slowest tray")
	for _, ranks := range []int{4, 8, 36, 72} {
		c := Config{Ranks: ranks, GPUsPerTray: GB300, Steps: steps, Period: time.Millisecond, Deadline: 900 * time.Microsecond, Epoch: 1}
		r, err := Run(context.Background(), c)
		if err != nil {
			t.Fatal(err)
		}
		var worst Stats
		wt := 0
		for tray := range c.Trays() {
			if s := r.Summary(c.TrayRanks(tray), nil); s.P99 > worst.P99 {
				worst, wt = s, tray
			}
		}
		t.Logf("%5d %5d  %-70v  tray %d p99=%v", ranks, c.Trays(), r.Total(nil), wt, worst.P99)
	}
}

// drillConfig is 3 trays of 4 with a deadline long enough that a loaded
// host does not miss it before the drill.
func drillConfig(d Drill) Config {
	return Config{
		Ranks:       12,
		GPUsPerTray: GB300,
		Steps:       8,
		Period:      250 * time.Millisecond,
		Deadline:    200 * time.Millisecond,
		Epoch:       2,
		Abort:       true,
		Drill:       d,
	}
}

// TestDrills checks the three failures of lane 83: in each, the planner
// raises AbortDeadline at the drilled step's deadline, and every
// surviving rank stops with that cause within a deadline of the abort.
// Ranks of a dropped tray report AbortRankLost.
func TestDrills(t *testing.T) {
	const at = 4
	tests := []struct {
		name string
		d    Drill
		lost []int
	}{
		{"drop a tray", Drill{Kind: DropTray, Target: 1, Step: at}, []int{4, 5, 6, 7}},
		{"delay one rank past the deadline", Drill{Kind: LateRank, Target: 9, Step: at}, nil},
		{"cut the descriptor channel to a tray", Drill{Kind: CutTray, Target: 2, Step: at}, nil},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			c := drillConfig(tt.d)
			r, err := Run(context.Background(), c)
			if errors.Is(err, cudahostemu.ErrNoCompiler) {
				t.Skip(err)
			}
			if err != nil {
				t.Fatal(err)
			}
			deadline := r.Planned(at) + c.Deadline
			t.Logf("abort %s at %v; step %d deadline %v", stepdesc.AbortName(r.Abort), r.AbortAt, at, deadline)
			if r.Abort != stepdesc.AbortDeadline {
				t.Fatalf("abort word %s, want %s", stepdesc.AbortName(r.Abort), stepdesc.AbortName(stepdesc.AbortDeadline))
			}
			if r.AbortAt < deadline || r.AbortAt > deadline+c.Deadline {
				t.Errorf("abort raised at %v, want within a deadline after %v", r.AbortAt, deadline)
			}
			for rank, st := range r.Stops {
				want := uint32(stepdesc.AbortDeadline)
				if slices.Contains(tt.lost, rank) {
					want = stepdesc.AbortRankLost
				}
				switch {
				case st.Cause != want:
					t.Errorf("rank %d stopped with %s, want %s", rank, stepdesc.AbortName(st.Cause), stepdesc.AbortName(want))
				case want == stepdesc.AbortDeadline && st.At-r.AbortAt > c.Deadline:
					t.Errorf("rank %d stopped %v after the abort, want within %v", rank, st.At-r.AbortAt, c.Deadline)
				}
				for s := range at {
					if _, o := r.At(rank, s); o != Read {
						t.Errorf("rank %d step %d before the drill: %v", rank, s, o)
					}
				}
			}
		})
	}
}

// TestDrillsNeedTheDeadlineCheck is the drills' mutant: built without the
// planner's deadline check, no drill raises the abort word. Trays do not
// wait on each other in the fan-out, so the other trays run on as if
// nothing failed, past the deadline that should have stopped them, and
// the cut-off tray's ranks wait until their backstop, ten deadlines on.
// On the rack those ranks would be in the next collective, and hang.
func TestDrillsNeedTheDeadlineCheck(t *testing.T) {
	if testing.Short() {
		t.Skip("short")
	}
	const at = 4
	c := drillConfig(Drill{Kind: CutTray, Target: 1, Step: at})
	c.Steps, c.Period, c.Deadline = 6, 25*time.Millisecond, 20*time.Millisecond
	c.flags = []string{"-DFANOUT_NO_DEADLINE"}
	r, err := Run(context.Background(), c)
	if errors.Is(err, cudahostemu.ErrNoCompiler) {
		t.Skip(err)
	}
	if err != nil {
		t.Fatal(err)
	}
	if r.Abort != 0 {
		t.Fatalf("abort word %s raised without the deadline check", stepdesc.AbortName(r.Abort))
	}
	backstop := r.Planned(at) + 10*c.Deadline
	for rank, st := range r.Stops {
		switch {
		case rank/GB300 == 1 && (st.Cause != stepdesc.AbortSpinExhausted || st.At < backstop):
			t.Errorf("cut-off rank %d stopped with %s at %v, want spin exhausted after %v", rank, stepdesc.AbortName(st.Cause), st.At, backstop)
		case rank/GB300 != 1 && st.Cause != 0:
			t.Errorf("rank %d stopped with %s; want it to run on", rank, stepdesc.AbortName(st.Cause))
		}
	}
}
