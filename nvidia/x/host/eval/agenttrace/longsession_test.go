package agenttrace

import (
	"bytes"
	"math"
	"slices"
	"strings"
	"testing"
	"time"
)

// longSessionTasks generates and reads back n long-session tasks.
func longSessionTasks(t *testing.T, cfg SynthConfig) []*Task {
	t.Helper()
	cfg.Shape = LongSession
	var b bytes.Buffer
	if err := Generate(&b, cfg); err != nil {
		t.Fatal(err)
	}
	tasks, err := ReadAll(&b)
	if err != nil {
		t.Fatal(err)
	}
	if len(tasks) != cfg.Tasks {
		t.Fatalf("read %d tasks, want %d", len(tasks), cfg.Tasks)
	}
	return tasks
}

// generates returns the generate events of a's agent.
func generates(a *Agent) []*Event {
	var out []*Event
	for i := range a.Events {
		if a.Events[i].Kind == KindGenerate {
			out = append(out, &a.Events[i])
		}
	}
	return out
}

// quantile returns the q quantile of sorted xs by nearest rank.
func quantile(xs []float64, q float64) float64 {
	return xs[int(math.Round(q*float64(len(xs)-1)))]
}

// TestLongSessionLengths checks that the prompt lengths of all requests
// keep the published median:p90:max ratio 146:276:550, scaled to the
// median: within 3% where the fit holds, within 10% for short contexts or
// coarse blocks, whose growth is coarser.
func TestLongSessionLengths(t *testing.T) {
	tests := []struct {
		name   string
		median int
		block  int
		seed   uint64
		tol    float64
	}{
		{"default", 8192, 0, 1, 0.03},
		{"seed 9", 8192, 0, 9, 0.03},
		{"median 65536", 65536, 0, 1, 0.03},
		{"median 2048", 2048, 0, 1, 0.10},
		{"block 64", 8192, 64, 1, 0.10},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			c := DefaultLongSession()
			c.MedianTokens = tt.median
			tasks := longSessionTasks(t, SynthConfig{Tasks: 256, Seed: tt.seed, BlockSize: tt.block, LongSession: &c})
			var prompts []float64
			for _, task := range tasks {
				size := task.Agents[0].Block.Size
				for _, e := range generates(task.Agents[0]) {
					prompts = append(prompts, float64(RunBlocks(e.PromptRuns))*float64(size)/float64(tt.median))
				}
			}
			slices.Sort(prompts)
			max := prompts[len(prompts)-1]
			for _, q := range []struct {
				name      string
				got, want float64
			}{
				{"median", quantile(prompts, 0.5), 1},
				{"p90", quantile(prompts, 0.9), 276.0 / 146},
				{"max", max, 550.0 / 146},
			} {
				if q.got < (1-tt.tol)*q.want || q.got > q.want/(1-tt.tol) {
					t.Errorf("%s/median = %.3f, want %.3f within %.0f%%", q.name, q.got, q.want, 100*tt.tol)
				}
			}
			if max > 550.0/146*1.01 {
				t.Errorf("max/median = %.3f, above the cap %.3f", max, 550.0/146)
			}
		})
	}
}

// TestLongSessionCeiling pins the ideal hit rate h* of the default shape.
func TestLongSessionCeiling(t *testing.T) {
	for _, tt := range []struct {
		tasks int
		seed  uint64
	}{{8, 1}, {32, 1}, {32, 2}, {128, 3}} {
		tasks := longSessionTasks(t, SynthConfig{Tasks: tt.tasks, Seed: tt.seed})
		rep, err := Ceiling(tasks, 16, BlockPrompter(0, testPool()))
		if err != nil {
			t.Fatal(err)
		}
		if h := rep.Total.Rate(); h < 0.95 || h > 0.97 {
			t.Errorf("tasks=%d seed=%d: h* = %.4f, want in [0.95, 0.97]", tt.tasks, tt.seed, h)
		}
	}
}

// TestLongSessionTurns checks the structure of each conversation: prompts
// only grow, by a few percent a turn after the opening, the long gaps and
// cold starts come in their configured numbers, and waits are user time.
func TestLongSessionTurns(t *testing.T) {
	c := DefaultLongSession()
	const n = 40
	tasks := longSessionTasks(t, SynthConfig{Tasks: n, Seed: 5, LongSession: &c})
	cold, gaps, long := 0, 0, 0
	for _, task := range tasks {
		a := task.Agents[0]
		if len(task.Agents) != 1 || len(task.Deps) != 0 {
			t.Fatalf("%s: %d agents and %d dependencies, want one agent and none", task.ID, len(task.Agents), len(task.Deps))
		}
		g := generates(a)
		if len(g) < c.Turns/2 || len(g) > c.Turns+3 {
			t.Errorf("%s: %d generates, want %d to %d", task.ID, len(g), c.Turns/2, c.Turns+3)
		}
		var prev []int
		for i, e := range g {
			b, err := NewBlocks(a.Block, 0, testPool())
			if err != nil {
				t.Fatal(err)
			}
			p, err := b.Tokens(e.PromptRuns, -1)
			if err != nil {
				t.Fatal(err)
			}
			if !slices.Equal(p[:len(prev)], prev) || len(p) <= len(prev) {
				t.Fatalf("%s generate %d: prompt does not extend the previous one", task.ID, i)
			}
			prev = p
		}
		// A cold conversation's first request is its whole opening, at
		// least a quarter of its final length; a fresh one's is a short
		// message.
		final := RunBlocks(g[len(g)-1].PromptRuns)
		if RunBlocks(g[0].PromptRuns)*4 >= final {
			cold++
		}
		for _, e := range a.Events {
			if e.Kind != KindWait {
				continue
			}
			if e.Actor != "user" {
				t.Errorf("%s: wait actor %q, want user", task.ID, e.Actor)
			}
			if e.Seconds > c.TTL.Seconds() {
				long++
				if e.Seconds > 2*c.TTL.Seconds() {
					t.Errorf("%s: gap %.0fs longer than twice the TTL", task.ID, e.Seconds)
				}
			} else if e.Seconds > 10 {
				t.Errorf("%s: short gap %.1fs, want at most 10s", task.ID, e.Seconds)
			}
		}
		gaps += len(g) - 1
	}
	if want := int(math.Round(c.ColdStarts * n)); cold != want {
		t.Errorf("%d cold starts, want %d", cold, want)
	}
	if frac := float64(long) / float64(gaps); frac < 0.07 || frac > 0.11 {
		t.Errorf("%d of %d gaps long (%.3f), want about %.2f", long, gaps, frac, c.LongGaps)
	}
}

func TestLongSessionDeterministic(t *testing.T) {
	gen := func(seed uint64) []byte {
		var b bytes.Buffer
		if err := Generate(&b, SynthConfig{Shape: LongSession, Tasks: 4, Seed: seed}); err != nil {
			t.Fatal(err)
		}
		return b.Bytes()
	}
	if !bytes.Equal(gen(1), gen(1)) {
		t.Error("the same seed wrote different bytes")
	}
	if bytes.Equal(gen(1), gen(2)) {
		t.Error("seeds 1 and 2 wrote the same bytes")
	}
	if !strings.Contains(string(gen(1)), `"synthetic_shape":"long-session"`) {
		t.Error("tasks do not name their shape")
	}
}

func TestLongSessionConfigErrors(t *testing.T) {
	tests := []struct {
		name string
		edit func(*LongSessionConfig)
		want string
	}{
		{"median", func(c *LongSessionConfig) { c.MedianTokens = 0 }, "median"},
		{"turns", func(c *LongSessionConfig) { c.Turns = 0 }, "turns"},
		{"ttl", func(c *LongSessionConfig) { c.TTL = -time.Second }, "ttl"},
		{"long gaps", func(c *LongSessionConfig) { c.LongGaps = 1.5 }, "long-gap"},
		{"cold starts", func(c *LongSessionConfig) { c.ColdStarts = math.NaN() }, "cold-start"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			c := DefaultLongSession()
			tt.edit(&c)
			var b bytes.Buffer
			err := Generate(&b, SynthConfig{Shape: LongSession, Tasks: 1, LongSession: &c})
			if err == nil || !strings.Contains(err.Error(), tt.want) {
				t.Errorf("Generate = %v, want an error about %s", err, tt.want)
			}
		})
	}
}
