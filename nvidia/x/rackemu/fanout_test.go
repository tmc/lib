package rackemu

import (
	"context"
	"errors"
	"fmt"
	"os"
	"runtime"
	"slices"
	"strconv"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/cudahostemu"
	"github.com/tmc/lib/nvidia/x/racktopology"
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
		c := Config{Ranks: tt.ranks, Topology: racktopology.Topology{Trays: tt.trays, GPUsPerTray: tt.perTray}}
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
	ok := Config{Ranks: 72, Topology: racktopology.GB300NVL72, Steps: 1, Period: time.Millisecond, Deadline: 900 * time.Microsecond}
	tests := []struct {
		name string
		edit func(*Config)
		ok   bool
	}{
		{"ok", func(*Config) {}, true},
		{"no ranks", func(c *Config) { c.Ranks = 0 }, false},
		{"too many ranks", func(c *Config) { c.Ranks = 129 }, false},
		{"no tray", func(c *Config) { c.Topology.GPUsPerTray = 0 }, false},
		{"more ranks than the rack", func(c *Config) { c.Ranks = 73 }, false},
		{"no steps", func(c *Config) { c.Steps = 0 }, false},
		{"no period", func(c *Config) { c.Period = 0 }, false},
		{"no deadline", func(c *Config) { c.Deadline = 0 }, false},
		{"deadline at period", func(c *Config) { c.Deadline = c.Period }, false},
		{"virtual", func(c *Config) { c.VirtualClock = true }, true},
		{"virtual with abort", func(c *Config) { c.VirtualClock, c.Abort = true, true }, false},
		{"virtual with drill", func(c *Config) { c.VirtualClock, c.Drill = true, Drill{Kind: LateRank} }, false},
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
	r := &Result{Config: Config{Ranks: 2, Topology: racktopology.Topology{Trays: 2, GPUsPerTray: 1}, Steps: 100, Deadline: us(900)}}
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
// last tray and checks that it shows in that tray's reads of those steps
// and nowhere else. The run is on virtual clocks, so it does not depend on
// the host's load: every rank reads every step, and its latency is the
// hop-1 delay planted on its own tray for that step plus the same protocol
// cost for every rank and step, which is below the planted delay.
func TestPlantedTrayDelay(t *testing.T) {
	const planted = 100 * time.Microsecond
	for _, ranks := range []int{4, 8, 36, 72} {
		t.Run(fmt.Sprint(ranks), func(t *testing.T) {
			if testing.Short() && ranks > 8 {
				t.Skip("short")
			}
			c := Config{
				Ranks:        ranks,
				Topology:     racktopology.GB300NVL72,
				Steps:        400,
				Period:       time.Millisecond,
				Deadline:     900 * time.Microsecond,
				Epoch:        3,
				VirtualClock: true,
			}
			slow := c.Trays() - 1
			hop1 := func(tray, step int) time.Duration {
				if tray == slow && step%2 == 1 {
					return planted
				}
				return 0
			}
			c.Hop1 = hop1
			r, err := Run(context.Background(), c)
			if errors.Is(err, cudahostemu.ErrNoCompiler) {
				t.Skip(err)
			}
			if err != nil {
				t.Fatal(err)
			}
			cost, _ := r.At(0, 0)
			if cost <= 0 || cost >= planted {
				t.Fatalf("rank 0 step 0: latency %v, want a protocol cost in (0, %v)", cost, planted)
			}
			bad := 0
			for rank := range ranks {
				for step := range c.Steps {
					d, out := r.At(rank, step)
					if want := hop1(c.Tray(rank), step) + cost; out != Read || d != want {
						if bad++; bad <= 10 {
							t.Errorf("rank %d (tray %d) step %d: %v after %v, want read after %v", rank, c.Tray(rank), step, out, d, want)
						}
					}
				}
			}
			if bad > 10 {
				t.Errorf("%d more mismatches", bad-10)
			}
			t.Logf("protocol cost %v; total %v", cost, r.Total(nil))
		})
	}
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
		c := Config{Ranks: ranks, Topology: racktopology.GB300NVL72, Steps: steps, Period: time.Millisecond, Deadline: 900 * time.Microsecond, Epoch: 1}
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
		Ranks:    12,
		Topology: racktopology.GB300NVL72,
		Steps:    8,
		Period:   250 * time.Millisecond,
		Deadline: 200 * time.Millisecond,
		Epoch:    2,
		Abort:    true,
		Drill:    d,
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
		case rank/racktopology.GB300NVL72.GPUsPerTray == 1 && (st.Cause != stepdesc.AbortSpinExhausted || st.At < backstop):
			t.Errorf("cut-off rank %d stopped with %s at %v, want spin exhausted after %v", rank, stepdesc.AbortName(st.Cause), st.At, backstop)
		case rank/racktopology.GB300NVL72.GPUsPerTray != 1 && st.Cause != 0:
			t.Errorf("rank %d stopped with %s; want it to run on", rank, stepdesc.AbortName(st.Cause))
		}
	}
}
