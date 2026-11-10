package cudamega_test

import (
	"encoding/binary"
	"fmt"
	"os"
	"reflect"
	"slices"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudamega"
	"github.com/tmc/lib/nvidia/x/cudataskgraph"
	"github.com/tmc/lib/nvidia/x/nvrtcx"
	"github.com/tmc/lib/nvidia/x/stepdesc"
)

// chainProgram is a -> b -> c plus an independent sink d, on ctas CTAs.
func chainProgram(t *testing.T, ctas uint32, policy cudamega.Policy) *cudamega.Program {
	t.Helper()
	g, err := cudataskgraph.New([]cudataskgraph.Task{
		{ID: "a", Rank: 0, Scope: cudataskgraph.ScopeDevice},
		{ID: "d", Rank: 0, Scope: cudataskgraph.ScopeDevice},
		{ID: "b", Rank: 1, Deps: []string{"a"}, Scope: cudataskgraph.ScopeDevice},
		{ID: "c", Rank: 2, Deps: []string{"b", "a"}, Inputs: []string{"b"}, Scope: cudataskgraph.ScopeSystem},
	})
	if err != nil {
		t.Fatal(err)
	}
	p, err := cudamega.NewProgram(g, map[string]cudamega.Operation{
		"a": {Kind: cudamega.Add, Scalar: 1},
		"b": {Kind: cudamega.Multiply, Scalar: 3},
		"c": {Kind: cudamega.Add, Scalar: 5},
		"d": {Kind: cudamega.Add, Scalar: 7},
	}, cudamega.Grid{CTAs: ctas, ThreadsPerCTA: 32, MaxElements: 1 << 12, Policy: policy}, cudamega.SM80)
	if err != nil {
		t.Fatal(err)
	}
	return p
}

func stepIndex(t *testing.T, p *cudamega.Program, id string) int32 {
	t.Helper()
	for i, s := range p.Steps() {
		if s.Task.ID == id {
			return int32(i)
		}
	}
	t.Fatalf("no task %q", id)
	return -1
}

// find returns the list position of the descriptor of task with tile, or
// fails.
func find(t *testing.T, s *cudamega.Schedule, task, tile int32) (int, int) {
	t.Helper()
	for c, l := range s.Lists {
		for j, d := range l {
			if d[cudamega.DescTask] == task && d[cudamega.DescTile] == tile {
				return c, j
			}
		}
	}
	t.Fatalf("no descriptor for task %d tile %d", task, tile)
	return -1, -1
}

// changedWords lists the word indices at which two images differ, or -1 if
// their lengths differ.
func changedWords(a, b []byte) []int {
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

func TestScheduleBytesRoundTrip(t *testing.T) {
	p := chainProgram(t, 3, cudamega.WavePolicy)
	for _, place := range []cudamega.Placement{cudamega.Waves, cudamega.PerSM{Tiles: 5, Claim: map[string]int{"b": 2}}} {
		s, err := place.Place(p)
		if err != nil {
			t.Fatal(err)
		}
		b := s.Bytes()
		got, err := cudamega.ParseSchedule(b)
		if err != nil {
			t.Fatal(err)
		}
		if !reflect.DeepEqual(got, s) {
			t.Fatalf("ParseSchedule(Bytes()) = %+v, want %+v", got, s)
		}
		if err := got.Verify(p); err != nil {
			t.Fatal(err)
		}
	}
	for _, b := range [][]byte{nil, make([]byte, 19), make([]byte, 20)} {
		if _, err := cudamega.ParseSchedule(b); err == nil {
			t.Errorf("ParseSchedule(%d bytes) accepted", len(b))
		}
	}
}

// TestWavesIsOwnerRanges checks that Waves writes the program's own owner
// ranges as lists: CTA c holds tile c-Lo of Count for every task it owns,
// and nothing else.
func TestWavesIsOwnerRanges(t *testing.T) {
	for _, policy := range []cudamega.Policy{cudamega.WavePolicy, cudamega.CountedPolicy} {
		p := chainProgram(t, 5, policy)
		s, err := cudamega.Waves.Place(p)
		if err != nil {
			t.Fatal(err)
		}
		if err := s.Verify(p); err != nil {
			t.Fatalf("%s: %v", policy, err)
		}
		steps := p.Steps()
		rows := 0
		for c, l := range s.Lists {
			var want []int32
			for i, st := range steps {
				if st.Owner.Contains(uint32(c)) {
					want = append(want, int32(i), int32(uint32(c)-st.Owner.Lo), int32(st.Owner.Count()))
				}
			}
			var got []int32
			for _, d := range l {
				got = append(got, d[cudamega.DescTask], d[cudamega.DescTile], d[cudamega.DescTiles])
			}
			if !reflect.DeepEqual(got, want) {
				t.Errorf("%s: cta %d list %v, want %v", policy, c, got, want)
			}
			rows += len(l)
		}
		if rows == 0 {
			t.Fatalf("%s: no descriptors compared", policy)
		}
	}
}

func TestPerSMRefuses(t *testing.T) {
	p := chainProgram(t, 2, cudamega.WavePolicy)
	for _, o := range []cudamega.PerSM{
		{Order: []string{"b", "a", "c", "d"}},
		{Order: []string{"a", "b", "c"}},
		{Order: []string{"a", "a", "b", "c"}},
		{Order: []string{"a", "b", "c", "x"}},
		{Tiles: -1},
		{Claim: map[string]int{"x": 1}},
		{Claim: map[string]int{"a": 0}},
	} {
		if _, err := o.Place(p); err == nil {
			t.Errorf("%+v placed", o)
		}
	}
}

// A mutant is one defect written into a correct schedule's image.
type mutant struct {
	name string
	// build returns the correct schedule and the mutated image, and the
	// words the mutation must have changed.
	build func(t *testing.T) (p *cudamega.Program, good, bad []byte, words []int)
	want  string
}

// descWord is the image word index of word k of descriptor j of list c.
func descWord(s *cudamega.Schedule, c, j, k int) int {
	at := cudamega.ScheduleHeader + len(s.Lists) + 1 + 2*len(s.Queues)
	for _, l := range s.Lists[:c] {
		at += len(l) * cudamega.DescWords
	}
	return at + j*cudamega.DescWords + k
}

func setWord(b []byte, w int, v int32) []byte {
	out := append([]byte(nil), b...)
	binary.LittleEndian.PutUint32(out[4*w:], uint32(v))
	return out
}

// perSM is the schedule the mutants start from: PerSM with 3 tiles on 2
// CTAs, so that every task's tiles span both lists.
func perSM(t *testing.T) (*cudamega.Program, *cudamega.Schedule) {
	t.Helper()
	p := chainProgram(t, 2, cudamega.WavePolicy)
	s, err := cudamega.PerSM{Tiles: 3}.Place(p)
	if err != nil {
		t.Fatal(err)
	}
	if err := s.Verify(p); err != nil {
		t.Fatal(err)
	}
	return p, s
}

func singleWord(field int, task string, tile int32, delta int32) func(t *testing.T) (*cudamega.Program, []byte, []byte, []int) {
	return func(t *testing.T) (*cudamega.Program, []byte, []byte, []int) {
		p, s := perSM(t)
		c, j := find(t, s, stepIndex(t, p, task), tile)
		w := descWord(s, c, j, field)
		good := s.Bytes()
		return p, good, setWord(good, w, s.Lists[c][j][field]+delta), []int{w}
	}
}

// perSMClaim is perSM with b drained by two claimers from one queue.
func perSMClaim(t *testing.T) (*cudamega.Program, *cudamega.Schedule) {
	t.Helper()
	p := chainProgram(t, 2, cudamega.WavePolicy)
	s, err := cudamega.PerSM{Tiles: 3, Claim: map[string]int{"b": 2}}.Place(p)
	if err != nil {
		t.Fatal(err)
	}
	if err := s.Verify(p); err != nil {
		t.Fatal(err)
	}
	return p, s
}

type fixture func(t *testing.T) (*cudamega.Program, *cudamega.Schedule)

// descSet sets word field of the descriptor of task with tile to v. A claim
// descriptor's tile is -1, and find returns the first.
func descSet(fix fixture, task string, tile int32, field int, v int32) func(t *testing.T) (*cudamega.Program, []byte, []byte, []int) {
	return func(t *testing.T) (*cudamega.Program, []byte, []byte, []int) {
		p, s := fix(t)
		c, j := find(t, s, stepIndex(t, p, task), tile)
		w := descWord(s, c, j, field)
		good := s.Bytes()
		return p, good, setWord(good, w, v), []int{w}
	}
}

// queueSet sets word k (0 the task, 1 the tiles) of queue q to v.
func queueSet(fix fixture, q, k int, v int32) func(t *testing.T) (*cudamega.Program, []byte, []byte, []int) {
	return func(t *testing.T) (*cudamega.Program, []byte, []byte, []int) {
		p, s := fix(t)
		w := cudamega.ScheduleHeader + len(s.Lists) + 1 + 2*q + k
		good := s.Bytes()
		return p, good, setWord(good, w, v), []int{w}
	}
}

// edit rewrites the schedule itself, changing the image's length.
func edit(fix fixture, f func(p *cudamega.Program, s *cudamega.Schedule)) func(t *testing.T) (*cudamega.Program, []byte, []byte, []int) {
	return func(t *testing.T) (*cudamega.Program, []byte, []byte, []int) {
		p, s := fix(t)
		good := s.Bytes()
		f(p, s)
		return p, good, s.Bytes(), []int{-1}
	}
}

// dropDescs removes the descriptors of task id for which drop reports true.
func dropDescs(p *cudamega.Program, s *cudamega.Schedule, id string, drop func(d cudamega.Desc) bool) {
	for c, l := range s.Lists {
		s.Lists[c] = slices.DeleteFunc(l, func(d cudamega.Desc) bool {
			return p.Steps()[d[cudamega.DescTask]].Task.ID == id && drop(d)
		})
	}
}

var mutants = []mutant{
	{
		// b tile 1 moves ahead of a tile 2 on the same CTA, and waits for
		// all three of a's tiles.
		name: "swapped slot",
		build: func(t *testing.T) (*cudamega.Program, []byte, []byte, []int) {
			p, s := perSM(t)
			a, b := stepIndex(t, p, "a"), stepIndex(t, p, "b")
			c, ja, jb := -1, -1, -1
			for cc, l := range s.Lists {
				for i, d := range l {
					for j := i + 1; j < len(l); j++ {
						if c < 0 && d[cudamega.DescTask] == a && l[j][cudamega.DescTask] == b {
							c, ja, jb = cc, i, j
						}
					}
				}
			}
			if c < 0 {
				t.Fatal("fixture puts no consumer tile after a producer tile on one CTA")
			}
			good := s.Bytes()
			bad := append([]byte(nil), good...)
			x, y := 4*descWord(s, c, ja, 0), 4*descWord(s, c, jb, 0)
			n := 4 * cudamega.DescWords
			copy(bad[x:x+n], good[y:y+n])
			copy(bad[y:y+n], good[x:x+n])
			var words []int
			for k := range cudamega.DescWords {
				if s.Lists[c][ja][k] != s.Lists[c][jb][k] {
					words = append(words, descWord(s, c, ja, k), descWord(s, c, jb, k))
				}
			}
			slices.Sort(words)
			return p, good, bad, words
		},
		want: "circular wait",
	},
	{
		name: "dropped signal",
		build: func(t *testing.T) (*cudamega.Program, []byte, []byte, []int) {
			p, s := perSM(t)
			c, j := find(t, s, stepIndex(t, p, "a"), 1)
			w := descWord(s, c, j, cudamega.DescSignal)
			good := s.Bytes()
			return p, good, setWord(good, w, -1), []int{w}
		},
		want: "2 of its 3 descriptors signal",
	},
	{name: "wait target plus one", build: singleWord(cudamega.DescWait+1, "b", 0, +1), want: "above its 3 producers"},
	{name: "wait target minus one", build: singleWord(cudamega.DescWait+1, "b", 0, -1), want: "below its 3 producers"},
	{name: "duplicated tile", build: singleWord(cudamega.DescTile, "a", 2, -2), want: "tile 0 placed twice"},
	{
		// A sink signalling its own counter: no descriptor waits on it.
		name: "signal with no waiter",
		build: func(t *testing.T) (*cudamega.Program, []byte, []byte, []int) {
			p, s := perSM(t)
			d := stepIndex(t, p, "d")
			c, j := find(t, s, d, 0)
			w := descWord(s, c, j, cudamega.DescSignal)
			good := s.Bytes()
			return p, good, setWord(good, w, d), []int{w}
		},
		want: "which no descriptor waits on",
	},
	{
		// c waits on a only as an ordering edge; drop that wait.
		name: "dropped wait",
		build: func(t *testing.T) (*cudamega.Program, []byte, []byte, []int) {
			p, s := perSM(t)
			c, j := find(t, s, stepIndex(t, p, "c"), 0)
			w := descWord(s, c, j, cudamega.DescWaits)
			good := s.Bytes()
			bad := setWord(good, w, s.Lists[c][j][cudamega.DescWaits]-1)
			last := descWord(s, c, j, cudamega.DescWait+2*int(s.Lists[c][j][cudamega.DescWaits]-1))
			bad = setWord(setWord(bad, last, 0), last+1, 0)
			words := []int{w}
			for _, k := range []int{last, last + 1} {
				if binary.LittleEndian.Uint32(good[4*k:]) != 0 {
					words = append(words, k)
				}
			}
			slices.Sort(words)
			return p, good, bad, words
		},
		want: "1 waits for 2 dependencies",
	},
	{
		// A placement for two CTAs per SM run on a grid admitted at one per
		// SM: half its lists are never resident while the rest wait on them.
		name: "two CTAs per SM on one",
		build: func(t *testing.T) (*cudamega.Program, []byte, []byte, []int) {
			p, s := perSM(t)
			wide, err := cudamega.PerSM{Tiles: 3}.Place(chainProgram(t, 4, cudamega.WavePolicy))
			if err != nil {
				t.Fatal(err)
			}
			good, bad := s.Bytes(), wide.Bytes()
			if got := binary.LittleEndian.Uint32(bad[4:]); got != 4 {
				t.Fatalf("mutant image has %d lists, want 4", got)
			}
			return p, good, bad, []int{-1}
		},
		want: "schedule has 4 lists, program admits 2 co-resident CTAs",
	},

	// Queues. In perSMClaim, queue 0 is b's (task 2), of 3 tiles.
	{name: "queue of no task", build: queueSet(perSMClaim, 0, 0, 99), want: "queue 0 names task 99 with 3 tiles"},
	{name: "queue of negative tiles", build: queueSet(perSMClaim, 0, 1, -1), want: "queue 0 names task 2 with -1 tiles"},
	{
		name: "second queue for a task",
		build: func(t *testing.T) (*cudamega.Program, []byte, []byte, []int) {
			p := chainProgram(t, 2, cudamega.WavePolicy)
			s, err := cudamega.PerSM{Tiles: 3, Claim: map[string]int{"a": 1, "b": 2}}.Place(p)
			if err != nil {
				t.Fatal(err)
			}
			if err := s.Verify(p); err != nil {
				t.Fatal(err)
			}
			w := cudamega.ScheduleHeader + len(s.Lists) + 1 + 2*1 // queue 1's task
			good := s.Bytes()
			return p, good, setWord(good, w, s.Queues[0].Task), []int{w}
		},
		want: `queue 1 is a second queue for task "a"`,
	},
	// No claimer has work, b never runs, and c reads its unwritten output.
	{name: "zero-tile queue for a consumed task", build: queueSet(perSMClaim, 0, 1, 0), want: `queue 0 holds no tiles of task "b", which other tasks consume`},
	{name: "undrained queue", build: edit(perSMClaim, func(p *cudamega.Program, s *cudamega.Schedule) {
		s.Queues = append(s.Queues, cudamega.Queue{Task: 1, Tiles: 3}) // d keeps its tiles
	}), want: `queue 1 (task "d") is drained by no claimer`},

	// Descriptor framing.
	{name: "task past the program", build: descSet(perSM, "a", 0, cudamega.DescTask, 99), want: "cta 0 descriptor 0: task 99 is not a program step"},
	{name: "negative task", build: descSet(perSM, "a", 0, cudamega.DescTask, -1), want: "cta 0 descriptor 0: task -1 is not a program step"},
	{name: "reserved word", build: descSet(perSM, "a", 0, cudamega.DescWords-1, 1), want: "reserved word is 1"},
	{name: "unknown opcode", build: descSet(perSM, "a", 0, cudamega.DescOp, 3), want: "opcode 3"},
	{name: "tile among claims", build: descSet(perSMClaim, "a", 2, cudamega.DescOp, cudamega.OpClaim), want: `(task "a"): task mixes tile and claim descriptors`},
	{name: "tile past its count", build: descSet(perSM, "a", 2, cudamega.DescTile, 3), want: "tile 3 of 3 with queue -1"},
	{name: "tile with a queue", build: descSet(perSM, "a", 0, cudamega.DescQueue, 0), want: "tile 0 of 3 with queue 0"},
	{name: "inconsistent tile count", build: descSet(perSM, "a", 2, cudamega.DescTiles, 4), want: "tile count 4, another descriptor says 3"},
	{name: "claim with tile words", build: descSet(perSMClaim, "b", -1, cudamega.DescTile, 0), want: "claim of queue 0 with tile words 0, -1"},
	{name: "claim of no queue", build: descSet(perSMClaim, "b", -1, cudamega.DescQueue, 5), want: "claim of queue 5 with tile words -1, -1"},
	{name: "signal of another counter", build: descSet(perSM, "a", 0, cudamega.DescSignal, 3), want: "signals counter 3, not its own task's"},
	{name: "negative wait count", build: descSet(perSM, "a", 0, cudamega.DescWaits, -1), want: `(task "a"): -1 waits`},
	{name: "unused wait word", build: descSet(perSM, "a", 0, cudamega.DescWords-2, 1), want: "unused wait word 30 is 1"},
	// c waits on b (2) and a (0); its second wait names b again.
	{name: "wait on a counter twice", build: descSet(perSM, "c", 0, cudamega.DescWait+2, 2), want: "waits on counter 2 twice"},
	{name: "wait on a non-dependency", build: descSet(perSM, "b", 0, cudamega.DescWait, 1), want: "waits on counter 1, which is not a dependency"},

	// Coverage.
	{name: "task placed nowhere", build: edit(perSM, func(p *cudamega.Program, s *cudamega.Schedule) {
		dropDescs(p, s, "d", func(cudamega.Desc) bool { return true })
	}), want: `task "d" is placed nowhere`},
	{name: "tile dropped", build: edit(perSM, func(p *cudamega.Program, s *cudamega.Schedule) {
		dropDescs(p, s, "d", func(d cudamega.Desc) bool { return d[cudamega.DescTile] == 1 })
	}), want: `task "d" tile 1 of 3 is dropped`},
}

// TestVerifyRefusesMutants writes each defect into a verified image, checks
// that exactly the intended words changed, and requires Verify to refuse the
// parsed result for the stated reason.
func TestVerifyRefusesMutants(t *testing.T) {
	for _, m := range mutants {
		t.Run(m.name, func(t *testing.T) {
			p, good, bad, words := m.build(t)
			if got := changedWords(good, bad); !reflect.DeepEqual(got, words) {
				t.Fatalf("mutation changed words %v, want %v", got, words)
			}
			s, err := cudamega.ParseSchedule(bad)
			if err != nil {
				t.Fatal(err)
			}
			err = s.Verify(p)
			if err == nil || !strings.Contains(err.Error(), m.want) {
				t.Fatalf("Verify = %v, want %q", err, m.want)
			}
			t.Logf("refused: %v", err)
		})
	}
}

// TestVerifyNil checks that Verify refuses a nil schedule or program.
func TestVerifyNil(t *testing.T) {
	p, s := perSM(t)
	if err := (*cudamega.Schedule)(nil).Verify(p); err == nil {
		t.Error("nil schedule verified")
	}
	if err := s.Verify(nil); err == nil {
		t.Error("schedule verified against a nil program")
	}
}

// TestVerifyZeroTileSink checks that a queue of no tiles verifies for a task
// nothing consumes: the host may size a sink's work down to none.
func TestVerifyZeroTileSink(t *testing.T) {
	p := chainProgram(t, 2, cudamega.WavePolicy)
	s, err := cudamega.PerSM{Tiles: 3, Claim: map[string]int{"d": 1}}.Place(p)
	if err != nil {
		t.Fatal(err)
	}
	s.Queues[0].Tiles = 0
	if err := s.Verify(p); err != nil {
		t.Errorf("zero-tile queue for sink d: %v", err)
	}
}

func TestScheduleSourceContract(t *testing.T) {
	p := chainProgram(t, 3, cudamega.WavePolicy)
	src, err := p.ScheduleSource()
	if err != nil {
		t.Fatal(err)
	}
	for _, want := range []string{
		`extern "C" __global__ void schedule_worker(`,
		"gridDim.x != grid_ctas",
		"schedule[1] != (int)grid_ctas",
		fmt.Sprintf("constexpr unsigned long long spin_limit = %dull;", cudamega.DefaultSpinLimit),
		fmt.Sprintf("atomicCAS((unsigned *)abort_code, 0u, %du)", stepdesc.AbortBadLaunch),
		fmt.Sprintf("atomicCAS((unsigned *)abort_code, 0u, %du)", stepdesc.AbortBadExtent),
		fmt.Sprintf("atomicCAS((unsigned *)abort_code, 0u, %du)", stepdesc.AbortBadCompletion),
		fmt.Sprintf("atomicCAS((unsigned *)abort_code, 0u, %du)", stepdesc.AbortSpinExhausted),
		fmt.Sprintf("atomicCAS((unsigned*)abort_code,0u,%du)", stepdesc.AbortStaleCompletion),
		"if (atomicAdd(queue_head+i,0u)!=0)",
		"(signal >= 0 && queue_words[2*queue + 1] == 0)", // a consumed task's empty queue
		"ld.acquire.sys.u32", // c releases at system scope
		"fence.sc.sys;",
		fmt.Sprintf("constexpr int schedule_magic = %#x", cudamega.ScheduleMagic),
	} {
		if !strings.Contains(src, want) {
			t.Errorf("schedule source lacks %q", want)
		}
	}
	if strings.Contains(src, "%!") {
		t.Errorf("schedule source has a formatting error:\n%s", src)
	}
}

// TestCompileScheduleSource compiles the schedule worker with NVRTC. It skips
// where no NVRTC library loads; it never launches the result.
func TestCompileScheduleSource(t *testing.T) {
	arch := os.Getenv("CUDA_MEGA_SCHEDULE_ARCH")
	if arch == "" {
		arch = "sm_80"
	}
	for _, f := range []struct {
		name string
		p    *cudamega.Program
	}{
		{"chain-3cta", chainProgram(t, 3, cudamega.WavePolicy)},
		{"chain-1cta-counted", chainProgram(t, 1, cudamega.CountedPolicy)},
	} {
		src, err := f.p.ScheduleSource()
		if err != nil {
			t.Fatal(err)
		}
		cm, err := nvrtcx.Compile(src, nvrtcx.WithName(f.name+".cu"), nvrtcx.WithPhysicalArchTarget(arch),
			nvrtcx.WithStandard("c++17"), nvrtcx.WithNoCache())
		if err != nil && strings.Contains(err.Error(), "cannot open libnvrtc") {
			t.Skipf("no NVRTC on this host: %v", err)
		}
		if err != nil {
			t.Fatalf("%s: %v\n%s", f.name, err, src)
		}
		if !strings.Contains(cm.PTX(), ".entry schedule_worker") {
			t.Fatalf("%s: PTX has no schedule_worker entry", f.name)
		}
		t.Logf("%s: %d bytes of PTX for %s", f.name, len(cm.PTX()), arch)
	}
}
