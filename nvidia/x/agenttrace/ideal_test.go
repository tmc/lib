package agenttrace

import (
	"bytes"
	"fmt"
	"math"
	"testing"
)

// TestCeiling checks the ideal ceiling on a hand-built task: the second
// prompt extends the first by one block, and the first's output never
// reappears.
func TestCeiling(t *testing.T) {
	line := func(t2 float64) string {
		return `{"schema_version": 2, "trace_id": "c", "events": [` +
			`{"type": "generate", "max_tokens": 4, "recorded_prompt_block_runs": [[0, 4]], "recorded_output_block_runs": [[100, 1]], "source_t_s": 0, "source_api_time_s": 1},` +
			fmt.Sprintf(`{"type": "generate", "max_tokens": 4, "recorded_prompt_block_runs": [[0, 6]], "recorded_output_block_runs": [[101, 1]], "source_t_s": %g, "source_api_time_s": 1}`, t2) +
			`], "metadata": {"block_tokens": ` + spec4 + `}}`
	}
	for _, tt := range []struct {
		name   string
		t2     float64
		cached int64
	}{
		{"after", 10, 16}, // 4 cached blocks of 4 tokens
		{"at the end", 1, 16},
		{"overlapping", 0.5, 0},
	} {
		t.Run(tt.name, func(t *testing.T) {
			task, err := ParseTask([]byte(line(tt.t2)))
			if err != nil {
				t.Fatal(err)
			}
			rep, err := Ceiling([]*Task{task}, 4, BlockPrompter(0, nil))
			if err != nil {
				t.Fatal(err)
			}
			if rep.Total != (Reuse{Requests: 2, Prompt: 16 + 24, Cached: tt.cached}) {
				t.Errorf("total = %+v, want 40 prompt tokens, %d cached", rep.Total, tt.cached)
			}
			if rep.PerAgent[[2]string{"c", "c"}] != rep.Total {
				t.Errorf("per agent = %+v", rep.PerAgent)
			}
		})
	}
}

// TestRegistryMatch checks block alignment, the stop at the first unseen
// block, and that the last prompt token is never matched, as in the
// reference GlobalPrefixRegistry.match_tokens.
func TestRegistryMatch(t *testing.T) {
	r, err := NewRegistry(4)
	if err != nil {
		t.Fatal(err)
	}
	r.Insert(seq(0, 10)) // blocks [0,4) and [4,8); 8 and 9 are a partial block
	for _, tt := range []struct {
		name   string
		prompt []int
		want   int
	}{
		{"empty", nil, 0},
		{"one block exactly", seq(0, 4), 0},
		{"one block plus one", seq(0, 5), 4},
		{"two blocks exactly", seq(0, 8), 4},
		{"two blocks plus one", seq(0, 9), 8},
		{"partial block not inserted", seq(0, 13), 8},
		{"first block differs", append([]int{99}, seq(1, 9)...), 0},
		{"second block differs", append(seq(0, 4), 99, 5, 6, 7, 8), 4},
	} {
		if got := r.Match(tt.prompt); got != tt.want {
			t.Errorf("%s: Match = %d, want %d", tt.name, got, tt.want)
		}
	}
}

func seq(lo, hi int) []int {
	var s []int
	for i := lo; i < hi; i++ {
		s = append(s, i)
	}
	return s
}

// TestDynamicSubagentsShareParentPrefix checks that the sub-agents of the
// dynamic shape reuse their parent's prefix, and that dropping the parent
// link removes that reuse and lowers the ceiling.
func TestDynamicSubagentsShareParentPrefix(t *testing.T) {
	ceiling := func(noParent bool) *CeilingReport {
		var buf bytes.Buffer
		if err := Generate(&buf, SynthConfig{Shape: Dynamic, Tasks: 4, Seed: 3, NoParentPrefix: noParent}); err != nil {
			t.Fatal(err)
		}
		tasks, err := ReadAll(&buf)
		if err != nil {
			t.Fatal(err)
		}
		rep, err := Ceiling(tasks, 16, BlockPrompter(0, testPool()))
		if err != nil {
			t.Fatal(err)
		}
		return rep
	}
	linked, unlinked := ceiling(false), ceiling(true)
	for k, u := range linked.PerAgent {
		if k[1] == "main" {
			continue
		}
		// The first prompt of each sub-agent hits the parent's fork prompt.
		if u.Rate() < 0.5 {
			t.Errorf("%v: sub-agent reuse %.3f, want at least 0.5", k, u.Rate())
		}
		if v := unlinked.PerAgent[k]; v.Rate() >= u.Rate() {
			t.Errorf("%v: without the parent link reuse is %.3f, not below %.3f", k, v.Rate(), u.Rate())
		}
	}
	if !(unlinked.Total.Rate() < linked.Total.Rate()) {
		t.Errorf("ceiling without parent link %.4f, with %.4f: want lower", unlinked.Total.Rate(), linked.Total.Rate())
	}
}

func TestLostReuse(t *testing.T) {
	for _, tt := range []struct{ h, hstar, want float64 }{
		{0.5, 1, 0.5},
		{0.9, 0.9, 0},
		{0, 0.8, 1},
	} {
		if got := LostReuse(tt.h, tt.hstar); math.Abs(got-tt.want) > 1e-12 {
			t.Errorf("LostReuse(%v, %v) = %v, want %v", tt.h, tt.hstar, got, tt.want)
		}
	}
	if !math.IsNaN(LostReuse(0.5, 0)) {
		t.Error("LostReuse with no ideal reuse is not NaN")
	}
}

func testPool() []int {
	pool := make([]int, 1000)
	for i := range pool {
		pool[i] = 5000 + i
	}
	return pool
}
