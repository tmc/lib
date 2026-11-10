package cudamegacpu_test

import (
	"encoding/binary"
	"fmt"
	"math/rand/v2"
	"reflect"
	"slices"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudamega"
	"github.com/tmc/lib/nvidia/x/cudamegacpu"
	"github.com/tmc/lib/nvidia/x/cudataskgraph"
	"github.com/tmc/lib/nvidia/x/stepdesc"
)

// randomProgram builds a random DAG of 1 to 8 tasks. Each task depends on up
// to three earlier ones; some name two of them as data inputs through a
// two-operand body, and the rest of their dependencies are ordering edges.
func randomProgram(t *testing.T, r *rand.Rand, grid cudamega.Grid) *cudamega.Program {
	t.Helper()
	n := 1 + r.IntN(8)
	tasks := make([]cudataskgraph.Task, n)
	ops := map[string]cudamega.Operation{}
	for i := range tasks {
		id := fmt.Sprintf("t%d", i)
		task := cudataskgraph.Task{ID: id, Scope: cudataskgraph.ScopeDevice}
		if r.IntN(4) == 0 {
			task.Scope = cudataskgraph.ScopeSystem
		}
		for _, j := range r.Perm(i)[:min(i, r.IntN(4))] {
			task.Deps = append(task.Deps, tasks[j].ID)
			task.Rank = max(task.Rank, tasks[j].Rank+1)
		}
		switch {
		case len(task.Deps) >= 2 && r.IntN(2) == 0:
			task.Inputs = task.Deps[:2]
			ops[id] = cudamega.Operation{Body: mixBody{}}
		case r.IntN(2) == 0:
			ops[id] = cudamega.Operation{Kind: cudamega.Add, Scalar: uint32(r.IntN(1000))}
		default:
			ops[id] = cudamega.Operation{Kind: cudamega.Multiply, Scalar: uint32(r.IntN(1000)) | 1}
		}
		tasks[i] = task
	}
	g, err := cudataskgraph.New(tasks)
	if err != nil {
		t.Fatal(err)
	}
	p, err := cudamega.NewProgram(g, ops, grid, cudamega.SM80)
	if err != nil {
		t.Fatal(err)
	}
	return p
}

// mixBody computes 3x + y, so that swapping its operands changes the result.
type mixBody struct{}

func (mixBody) Inputs() int { return 2 }
func (mixBody) Source(in []string, out string) (string, error) {
	return fmt.Sprintf("%s = 3u*%s + %s;", out, in[0], in[1]), nil
}
func (mixBody) Evaluate(in []uint32) uint32 { return 3*in[0] + in[1] }

// orders returns three topological orders of p: program order, the one that
// takes the latest ready task first, and a random one.
func orders(p *cudamega.Program, r *rand.Rand) [][]string {
	steps := p.Steps()
	topo := func(pick func(ready []int) int) []string {
		indeg := make([]int, len(steps))
		for i, s := range steps {
			indeg[i] = len(s.Deps)
		}
		var ready, out []int
		for i := range steps {
			if indeg[i] == 0 {
				ready = append(ready, i)
			}
		}
		for len(ready) > 0 {
			k := pick(ready)
			i := ready[k]
			ready = slices.Delete(ready, k, k+1)
			out = append(out, i)
			for j, s := range steps {
				for _, d := range s.Deps {
					if d == i {
						if indeg[j]--; indeg[j] == 0 {
							ready = append(ready, j)
						}
					}
				}
			}
		}
		ids := make([]string, len(out))
		for k, i := range out {
			ids[k] = steps[i].Task.ID
		}
		return ids
	}
	return [][]string{
		nil,
		topo(func(ready []int) int { return slices.Index(ready, slices.Max(ready)) }),
		topo(func(ready []int) int { return r.IntN(len(ready)) }),
	}
}

func randomInput(r *rand.Rand, n int) []uint32 {
	in := make([]uint32, n)
	for i := range in {
		in[i] = r.Uint32()
	}
	return in
}

// TestScheduleMatchesReference runs random DAGs under Waves and under PerSM
// with three orders, with and without claimer queues, at several admissions,
// and requires the schedule run's scratch to equal Reference word for word.
func TestScheduleMatchesReference(t *testing.T) {
	r := rand.New(rand.NewPCG(1, 2))
	admissions := []struct{ ctas, threads uint32 }{{1, 32}, {3, 8}, {8, 4}, {132, 2}}
	const dags = 6
	var runs, words int
	for dag := range dags {
		for _, a := range admissions {
			grid := cudamega.Grid{CTAs: a.ctas, ThreadsPerCTA: a.threads, MaxElements: 1 << 12}
			if dag%2 == 1 {
				grid.Policy = cudamega.CountedPolicy
			}
			p := randomProgram(t, r, grid)
			input := randomInput(r, 1+r.IntN(300))
			want, err := cudamegacpu.Reference(p, input)
			if err != nil {
				t.Fatal(err)
			}
			placements := []cudamega.Placement{cudamega.Waves}
			steps := p.Steps()
			for _, o := range orders(p, r) {
				tiles := []int{0, 1, 5}[r.IntN(3)]
				placements = append(placements, cudamega.PerSM{Order: o, Tiles: tiles})
				claim := map[string]int{steps[r.IntN(len(steps))].Task.ID: 1 + r.IntN(4)}
				placements = append(placements, cudamega.PerSM{Order: o, Tiles: tiles, Claim: claim})
			}
			e, err := cudamegacpu.New(cudamega.Admission{ResidentCTAs: a.ctas, WorkerThreads: a.threads, SharedBytes: 1})
			if err != nil {
				t.Fatal(err)
			}
			for _, place := range placements {
				name := fmt.Sprintf("dag %d %dx%d %+v", dag, a.ctas, a.threads, place)
				s, err := place.Place(p)
				if err != nil {
					t.Fatalf("%s: %v", name, err)
				}
				if err := s.Verify(p); err != nil {
					t.Fatalf("%s: %v", name, err)
				}
				res, err := e.RunSchedule(p, s.Bytes(), input, 1, 0)
				if err != nil {
					t.Fatalf("%s: %v", name, err)
				}
				if res.Abort != stepdesc.AbortNone {
					t.Fatalf("%s: abort %d", name, res.Abort)
				}
				if !slices.Equal(res.Scratch, want) {
					t.Fatalf("%s: scratch differs from Reference", name)
				}
				descs := 0
				for _, l := range s.Lists {
					descs += len(l)
				}
				if res.StartOrder[0] != uint64(descs) || slices.Contains(res.StartOrder[3:], 0) {
					t.Fatalf("%s: %d of %d descriptors started", name, res.StartOrder[0], descs)
				}
				runs++
				words += len(want)
			}
		}
	}
	if want := dags * len(admissions) * 7; runs != want || words == 0 {
		t.Fatalf("compared %d runs, %d words; want %d runs and some words", runs, words, want)
	}
	t.Logf("%d schedule runs, %d scratch words compared with Reference", runs, words)
}

// chain is a -> b -> c on ctas CTAs, with a small spin limit so that a wait
// that cannot end ends quickly.
func chain(t *testing.T, ctas uint32) *cudamega.Program {
	t.Helper()
	g, err := cudataskgraph.New([]cudataskgraph.Task{
		{ID: "a", Rank: 0, Scope: cudataskgraph.ScopeDevice},
		{ID: "b", Rank: 1, Deps: []string{"a"}, Scope: cudataskgraph.ScopeDevice},
		{ID: "c", Rank: 2, Deps: []string{"b"}, Scope: cudataskgraph.ScopeDevice},
	})
	if err != nil {
		t.Fatal(err)
	}
	p, err := cudamega.NewProgram(g, map[string]cudamega.Operation{
		"a": {Kind: cudamega.Add, Scalar: 1},
		"b": {Kind: cudamega.Multiply, Scalar: 3},
		"c": {Kind: cudamega.Add, Scalar: 5},
	}, cudamega.Grid{CTAs: ctas, ThreadsPerCTA: 4, MaxElements: 1 << 10, SpinLimit: 1 << 12}, cudamega.SM80)
	if err != nil {
		t.Fatal(err)
	}
	return p
}

// word returns the image index of word k of the descriptor of task with tile.
func word(t *testing.T, s *cudamega.Schedule, task, tile int32, k int) int {
	t.Helper()
	at := cudamega.ScheduleHeader + len(s.Lists) + 1 + 2*len(s.Queues)
	for _, l := range s.Lists {
		for _, d := range l {
			if d[cudamega.DescTask] == task && d[cudamega.DescTile] == tile {
				return at + k
			}
			at += cudamega.DescWords
		}
	}
	t.Fatalf("no descriptor for task %d tile %d", task, tile)
	return -1
}

func set(b []byte, w int, v int32) []byte {
	out := append([]byte(nil), b...)
	binary.LittleEndian.PutUint32(out[4*w:], uint32(v))
	return out
}

func changed(a, b []byte) []int {
	if len(a) != len(b) {
		return []int{-1}
	}
	var out []int
	for i := 0; i < len(a); i += 4 {
		if binary.LittleEndian.Uint32(a[i:]) != binary.LittleEndian.Uint32(b[i:]) {
			out = append(out, i/4)
		}
	}
	return out
}

// TestScheduleMutants writes each defect into a verified PerSM image, checks
// that the intended words changed, and runs the mutated bytes through both
// Verify and RunSchedule. Each must be rejected by at least one, and the
// table states which.
func TestScheduleMutants(t *testing.T) {
	p := chain(t, 2)
	const a, b = 0, 1
	s, err := cudamega.PerSM{Tiles: 3}.Place(p)
	if err != nil {
		t.Fatal(err)
	}
	if err := s.Verify(p); err != nil {
		t.Fatal(err)
	}
	good := s.Bytes()
	input := randomInput(rand.New(rand.NewPCG(3, 4)), 100)
	e, err := cudamegacpu.New(cudamega.Admission{ResidentCTAs: 2, WorkerThreads: 4, SharedBytes: 1})
	if err != nil {
		t.Fatal(err)
	}
	want, err := cudamegacpu.Reference(p, input)
	if err != nil {
		t.Fatal(err)
	}
	if res, err := e.RunSchedule(p, good, input, 1, 0); err != nil || res.Abort != 0 || !slices.Equal(res.Scratch, want) {
		t.Fatalf("unmutated run: %v, abort %d", err, res.Abort)
	}
	// Lists: cta 0 a0 a2 b1 c0 c2; cta 1 a1 b0 b2 c1.
	swap := func() ([]byte, []int) {
		x, y := 4*word(t, s, a, 2, 0), 4*word(t, s, b, 1, 0)
		n := 4 * cudamega.DescWords
		if y < x {
			t.Fatal("b1 precedes a2")
		}
		bad := append([]byte(nil), good...)
		copy(bad[x:x+n], good[y:y+n])
		copy(bad[y:y+n], good[x:x+n])
		return bad, changed(good, bad)
	}
	single := func(task, tile int32, k int, v int32) func() ([]byte, []int) {
		return func() ([]byte, []int) {
			w := word(t, s, task, tile, k)
			return set(good, w, v), []int{w}
		}
	}
	wide := func() ([]byte, []int) {
		s4, err := cudamega.PerSM{Tiles: 3}.Place(chain(t, 4))
		if err != nil {
			t.Fatal(err)
		}
		return s4.Bytes(), []int{-1}
	}
	for _, m := range []struct {
		name    string
		mutate  func() ([]byte, []int)
		verify  string   // substring of Verify's refusal
		aborts  []uint32 // RunSchedule's possible abort codes
		refused string   // substring of RunSchedule's error, or ""
		wrong   bool     // a run that does not abort writes a wrong scratch
	}{
		{"swapped slot", swap, "circular wait", []uint32{stepdesc.AbortSpinExhausted}, "", false},
		{"dropped signal", single(a, 1, cudamega.DescSignal, -1), "2 of its 3 descriptors signal", []uint32{stepdesc.AbortSpinExhausted}, "", false},
		{"wait target plus one", single(b, 0, cudamega.DescWait+1, 4), "above its 3 producers", []uint32{stepdesc.AbortSpinExhausted}, "", false},
		// The consumer may start after two of three producer tiles, or see
		// the third and abort: the run cannot be relied on to notice.
		{"wait target minus one", single(b, 0, cudamega.DescWait+1, 2), "below its 3 producers", []uint32{0, stepdesc.AbortBadCompletion}, "", false},
		// Every counter still reaches its target; tile 2 is never written.
		{"duplicated tile", single(a, 2, cudamega.DescTile, 0), "tile 0 placed twice", []uint32{0}, "", true},
		{"two CTAs per SM on one", wide, "schedule has 4 lists, program admits 2", nil, "abort code 2", false},
	} {
		t.Run(m.name, func(t *testing.T) {
			bad, words := m.mutate()
			if len(words) == 0 || words[0] != -1 && !reflect.DeepEqual(changed(good, bad), words) {
				t.Fatalf("mutation changed words %v, want %v", changed(good, bad), words)
			}
			if slices.Equal(bad, good) {
				t.Fatal("mutation did not change the image")
			}
			ps, err := cudamega.ParseSchedule(bad)
			if err != nil {
				t.Fatal(err)
			}
			verr := ps.Verify(p)
			if m.verify == "" && verr != nil || m.verify != "" && (verr == nil || !strings.Contains(verr.Error(), m.verify)) {
				t.Errorf("Verify = %v, want %q", verr, m.verify)
			}
			res, rerr := e.RunSchedule(p, bad, input, 1, 0)
			switch {
			case m.refused != "":
				if rerr == nil || !strings.Contains(rerr.Error(), m.refused) {
					t.Errorf("RunSchedule = %v, want refusal %q", rerr, m.refused)
				}
			case rerr != nil:
				t.Errorf("RunSchedule: %v", rerr)
			case !slices.Contains(m.aborts, res.Abort):
				t.Errorf("RunSchedule abort %d, want one of %v", res.Abort, m.aborts)
			case m.wrong && slices.Equal(res.Scratch, want):
				t.Error("RunSchedule wrote the Reference scratch; the mutant is not load-bearing")
			}
			t.Logf("verify: %v; run: err %v abort %d", verr, rerr, res.Abort)
		})
	}
}

// TestScheduleZeroTileQueue runs a schedule whose queue for b, which c
// consumes, holds no tiles. Verify refuses it, and the run aborts with
// AbortBadLaunch before c can read b's unwritten output.
func TestScheduleZeroTileQueue(t *testing.T) {
	p := chain(t, 2)
	s, err := cudamega.PerSM{Tiles: 3, Claim: map[string]int{"b": 2}}.Place(p)
	if err != nil {
		t.Fatal(err)
	}
	e, err := cudamegacpu.New(cudamega.Admission{ResidentCTAs: 2, WorkerThreads: 4, SharedBytes: 1})
	if err != nil {
		t.Fatal(err)
	}
	input := randomInput(rand.New(rand.NewPCG(5, 6)), 100)
	if res, err := e.RunSchedule(p, s.Bytes(), input, 1, 0); err != nil || res.Abort != stepdesc.AbortNone {
		t.Fatalf("unmutated run: %v, abort %d", err, res.Abort)
	}
	s.Queues[0].Tiles = 0
	if err := s.Verify(p); err == nil || !strings.Contains(err.Error(), "holds no tiles") {
		t.Errorf("Verify = %v, want a zero-tile refusal", err)
	}
	res, err := e.RunSchedule(p, s.Bytes(), input, 1, 0)
	if err != nil || res.Abort != stepdesc.AbortBadLaunch {
		t.Errorf("RunSchedule: %v, abort %d, want %d", err, res.Abort, stepdesc.AbortBadLaunch)
	}
}

// TestScheduleRunRefusals covers the launch-time refusals RunSchedule
// shares with the emitted worker.
func TestScheduleRunRefusals(t *testing.T) {
	p := chain(t, 2)
	s, err := cudamega.Waves.Place(p)
	if err != nil {
		t.Fatal(err)
	}
	img := s.Bytes()
	input := make([]uint32, 10)
	e, err := cudamegacpu.New(cudamega.Admission{ResidentCTAs: 2, WorkerThreads: 4, SharedBytes: 1})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := e.RunSchedule(p, img, input, 0, 0); err == nil {
		t.Error("zero epoch ran")
	}
	if _, err := e.RunSchedule(p, img[:len(img)-4], input, 1, 0); err == nil {
		t.Error("truncated image ran")
	}
	if _, err := e.RunSchedule(p, set(img, 0, 0), input, 1, 0); err == nil {
		t.Error("image without magic ran")
	}
	res, err := e.RunSchedule(p, set(img, word(t, s, 0, 0, cudamega.DescOp), 9), input, 1, 0)
	if err != nil || res.Abort != stepdesc.AbortBadLaunch {
		t.Errorf("unknown opcode: %v, abort %d, want %d", err, res.Abort, stepdesc.AbortBadLaunch)
	}
	res, err = e.RunSchedule(p, img, input, 1, stepdesc.AbortHostRequest)
	if err != nil || res.Abort != stepdesc.AbortHostRequest || res.StartOrder[0] != 0 {
		t.Errorf("host abort: %v, abort %d, %d started", err, res.Abort, res.StartOrder[0])
	}
	other, err := cudamegacpu.New(cudamega.Admission{ResidentCTAs: 1, WorkerThreads: 4, SharedBytes: 1})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := other.RunSchedule(p, img, input, 1, 0); err == nil {
		t.Error("1-CTA executor ran a 2-CTA program")
	}
}
