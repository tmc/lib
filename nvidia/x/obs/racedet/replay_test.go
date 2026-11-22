package racedet

import (
	"context"
	"errors"
	"reflect"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/nn/hostemu"
)

const litmusBlock = pairedBlock

// tb builds a trace of one or more CTAs of litmusBlock threads.
type tb struct {
	tr   Trace
	line int
}

func newTB(grid int) *tb {
	return &tb{tr: Trace{Grid: Dim3{grid, 1, 1}, Block: Dim3{litmusBlock, 1, 1}}, line: 100}
}

func (b *tb) ev(e Event) *tb {
	b.line++
	if e.PTXLine == 0 {
		e.PTXLine = b.line
	}
	b.tr.Events = append(b.tr.Events, e)
	return b
}

func (b *tb) st(cta, thread, off, size int) *tb {
	return b.ev(Event{Kind: Store, CTA: cta, Thread: thread, Offset: off, Size: size})
}

func (b *tb) ld(cta, thread, off, size int) *tb {
	return b.ev(Event{Kind: Load, CTA: cta, Thread: thread, Offset: off, Size: size})
}

// bar logs every thread of cta returning from bar.sync 0, as the device
// does after the barrier completes.
func (b *tb) bar(cta int) *tb {
	b.line++
	for t := 0; t < litmusBlock; t++ {
		b.tr.Events = append(b.tr.Events, Event{Kind: Bar, CTA: cta, Thread: t, PTXLine: b.line})
	}
	return b
}

// litmus is a hand-written trace, the races Replay must find in it, and
// case hc of hazardLitmusSrc, which makes the same accesses in the same
// order under CheckHazards.
type litmus struct {
	name  string
	tr    *Trace
	want  []Race // Conflict, CTA, Offset, Size, Thread, Peer and sites
	twin  bool   // a fixed twin: clean only because of its barrier
	hc    int
	grid  int
	racy  bool
	hzOff int // CheckHazards' first racing byte
}

func litmusCases() []litmus {
	race := func(c Conflict, cta, off, size, thread, peer, lineA, lineB int) Race {
		return Race{Conflict: c, Space: "shared", CTA: cta, Offset: off, Size: size, Thread: thread, Peer: peer,
			SiteA: Site{PTXLine: lineA}, SiteB: Site{PTXLine: lineB}, Engine: EngineDevice}
	}
	return []litmus{
		{name: "waw", tr: &newTB(1).st(0, 0, 12, 4).st(0, 32, 12, 4).tr, hc: 0, grid: 1,
			want: []Race{race(WAW, 0, 12, 4, 32, 0, 101, 102)}},
		{name: "waw fixed", tr: &newTB(1).st(0, 0, 12, 4).bar(0).st(0, 32, 12, 4).tr, hc: 1, grid: 1, twin: true},
		{name: "raw", tr: &newTB(1).st(0, 0, 12, 4).ld(0, 32, 12, 4).tr, hc: 2, grid: 1,
			want: []Race{race(RAW, 0, 12, 4, 32, 0, 101, 102)}},
		{name: "raw fixed", tr: &newTB(1).st(0, 0, 12, 4).bar(0).ld(0, 32, 12, 4).tr, hc: 3, grid: 1, twin: true},
		{name: "war", tr: &newTB(1).ld(0, 32, 12, 4).st(0, 0, 12, 4).tr, hc: 4, grid: 1,
			want: []Race{race(WAR, 0, 12, 4, 0, 32, 101, 102)}},
		{name: "war fixed", tr: &newTB(1).ld(0, 32, 12, 4).bar(0).st(0, 0, 12, 4).tr, hc: 5, grid: 1, twin: true},
		{name: "adjacent bytes", tr: &newTB(1).st(0, 0, 0, 1).st(0, 32, 1, 1).tr, hc: 6, grid: 1},
		{name: "two ctas", tr: &newTB(2).st(0, 0, 12, 4).st(1, 0, 12, 4).tr, hc: 7, grid: 2},
		{name: "one warp", tr: &newTB(1).st(0, 0, 8, 4).st(0, 1, 8, 4).tr, hc: 8, grid: 1,
			want: []Race{race(WAW, 0, 8, 4, 1, 0, 101, 102)}},
		{name: "cta 1 only, wide", tr: &newTB(2).st(1, 5, 32, 16).ld(1, 40, 40, 8).tr, hc: 9, grid: 2,
			want: []Race{race(RAW, 1, 40, 8, 40, 5, 101, 102)}},
	}
}

// hazardLitmusSrc makes the accesses of each litmus trace under
// CheckHazards, in the trace's order (POST and WAIT from convert_test.go).
// Its shared memory pointers have one-word types: CheckHazards tracks
// only pointers whose declaration it can rewrite.
const hazardLitmusSrc = `
__global__ void k(int* flag, int c) {
    uint8_t* b = (uint8_t*)eg_emu_dynamic_smem();
    unsigned* s = (unsigned*)eg_emu_dynamic_smem();
    uint64_t* d = (uint64_t*)eg_emu_dynamic_smem();
    const int t = threadIdx.x;
    unsigned v = 0;
    switch (c) {
    case 0: if (t == 0) { s[3] = 1; POST(flag, 0); } if (t == 32) { WAIT(flag, 0); s[3] = 2; } break;
    case 1: if (t == 0) s[3] = 1; __syncthreads(); if (t == 32) s[3] = 2; break;
    case 2: if (t == 0) { s[3] = 1; POST(flag, 0); } if (t == 32) { WAIT(flag, 0); v = s[3]; } break;
    case 3: if (t == 0) s[3] = 1; __syncthreads(); if (t == 32) v = s[3]; break;
    case 4: if (t == 32) { v = s[3]; POST(flag, 0); } if (t == 0) { WAIT(flag, 0); s[3] = 1; } break;
    case 5: if (t == 32) v = s[3]; __syncthreads(); if (t == 0) s[3] = 1; break;
    case 6: if (t == 0) b[0] = 1; if (t == 32) b[1] = 2; break;
    case 7: if (t == 0) s[3] = blockIdx.x; break;
    case 8: if (t == 0) { s[2] = 1; POST(flag, 0); } if (t == 1) { WAIT(flag, 0); s[2] = 2; } break;
    case 9:
        if (blockIdx.x != 1) break;
        if (t == 5) { d[4] = 1; d[5] = 2; POST(flag, 0); }
        if (t == 40) { WAIT(flag, 0); v = (unsigned)d[5]; }
        break;
    }
    flag[8 + (t & 7)] = v;
}
`

// Mutants of the replay kernel, which TestReplayLitmus must catch: each
// edits one statement of replay.cu.inc.
var replayMutants = []struct {
	name, old, new string
}{
	{"no __syncthreads", "__syncthreads();", ";"},
	{"no stores", `eg_det_store(p, v, "racedet", site);`, "(void)v;"},
}

// mutate returns src with its one occurrence of old replaced by new.
func mutate(t *testing.T, src, old, new string) string {
	t.Helper()
	if n := strings.Count(src, old); n != 1 {
		t.Fatalf("mutant: %q appears %d times, want once", old, n)
	}
	return strings.Replace(src, old, new, 1)
}

// compileReplayer compiles src as the replay kernel.
func compileReplayer(t *testing.T, src string) *Replayer {
	t.Helper()
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Minute)
	defer cancel()
	r, err := newReplayer(ctx, t.TempDir(), src)
	if errors.Is(err, hostemu.ErrNoCompiler) {
		t.Skip(err)
	}
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { r.Close() })
	return r
}

// replay replays tr and returns its races, sorted.
func replay(t *testing.T, r *Replayer, tr *Trace) []Race {
	t.Helper()
	ctx, cancel := context.WithTimeout(context.Background(), time.Minute)
	defer cancel()
	got, err := r.Replay(ctx, tr)
	if err != nil {
		t.Fatal(err)
	}
	sortRaces(got)
	return got
}

func sortRaces(rs []Race) {
	slices.SortFunc(rs, func(a, b Race) int {
		return cmpKey(raceKey{a.Conflict, a.CTA, a.Thread, a.Peer}) - cmpKey(raceKey{b.Conflict, b.CTA, b.Thread, b.Peer})
	})
}

// TestReplayLitmus replays each litmus trace and checks its races; then that the replay detector's self-mutations flip them:
// without __syncthreads every fixed twin races, and without stores no
// seeded race is left.
func TestReplayLitmus(t *testing.T) {
	hostCompile(t)
	cases := litmusCases()
	r := compileReplayer(t, replaySrc)
	for _, tt := range cases {
		t.Run(tt.name, func(t *testing.T) {
			got := replay(t, r, tt.tr)
			for i := range got {
				got[i].Detail = ""
			}
			if !reflect.DeepEqual(got, tt.want) {
				t.Errorf("races\n got %v\nwant %v", got, tt.want)
			}
		})
	}
	for _, mut := range replayMutants {
		t.Run(mut.name, func(t *testing.T) {
			t.Parallel()
			m := compileReplayer(t, mutate(t, replaySrc, mut.old, mut.new))
			for _, tt := range cases {
				got := replay(t, m, tt.tr)
				switch {
				case mut.name == "no __syncthreads" && tt.twin && len(got) == 0:
					t.Errorf("%s: fixed twin is still clean without __syncthreads", tt.name)
				case mut.name == "no stores" && len(tt.want) > 0 && len(got) != 0:
					t.Errorf("%s: races %v without stores", tt.name, got)
				}
			}
		})
	}
}

// TestReplayMatchesHazard runs each litmus as a paired-source kernel
// under CheckHazards and requires FromHazard's races to equal Replay's,
// in the fields both report.
func TestReplayMatchesHazard(t *testing.T) {
	hostCompile(t)
	r := compileReplayer(t, replaySrc)
	type key struct {
		raceKey
		off int
	}
	for _, tt := range litmusCases() {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			hz := checkHazardRaces(t, hazardShim+hazardLitmusSrc, tt.grid,
				hostemu.ZeroBufferArg("flag", "int", 64), hostemu.IntArg(tt.hc))
			rp := replay(t, r, tt.tr)
			var a, b []key
			for _, x := range hz {
				a = append(a, key{raceKey{x.Conflict, x.CTA, x.Thread, x.Peer}, x.Offset})
			}
			for _, x := range rp {
				b = append(b, key{raceKey{x.Conflict, x.CTA, x.Thread, x.Peer}, x.Offset})
			}
			if !reflect.DeepEqual(a, b) {
				t.Errorf("CheckHazards %v, Replay %v", a, b)
			}
		})
	}
}

func TestReplayRefuses(t *testing.T) {
	hostCompile(t)
	r := compileReplayer(t, replaySrc)
	tests := []struct {
		name string
		tr   *Trace
	}{
		{"named barrier", &newTB(1).ev(Event{Kind: Bar, BarID: 1}).tr},
		{"partial count", &newTB(1).ev(Event{Kind: Bar, Count: 32}).tr},
		{"unknown kind", &newTB(1).ev(Event{Kind: 7}).tr},
		{"3-byte access", &newTB(1).st(0, 0, 0, 3).tr},
		{"32-byte access", &newTB(1).st(0, 0, 0, 32).tr},
		{"misaligned", &newTB(1).st(0, 0, 2, 4).tr},
		{"thread outside block", &newTB(1).st(0, litmusBlock, 0, 4).tr},
		{"cta outside grid", &newTB(1).st(1, 0, 0, 4).tr},
		{"dropped", &Trace{Grid: Dim3{1, 1, 1}, Block: Dim3{32, 1, 1}, Dropped: 1}},
		{"empty block", &Trace{Grid: Dim3{1, 1, 1}}},
		{"big block", &Trace{Grid: Dim3{1, 1, 1}, Block: Dim3{2048, 1, 1}}},
		// Thread 0 leaves the barrier before thread 1, which has an
		// access logged after thread 0's, reaches it: no device run
		// logs that, and its replay cannot complete.
		{"inconsistent barrier", &newTB(1).ev(Event{Kind: Bar, Thread: 0}).st(0, 0, 0, 4).st(0, 1, 4, 4).
			ev(Event{Kind: Bar, Thread: 1}).tr},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			ctx, cancel := context.WithTimeout(context.Background(), time.Minute)
			defer cancel()
			if got, err := r.Replay(ctx, tt.tr); err == nil {
				t.Errorf("Replay = %v, want error", got)
			}
		})
	}
	ctx, cancel := context.WithTimeout(context.Background(), time.Minute)
	defer cancel()
	if _, err := r.Replay(ctx, &newTB(1).st(0, 0, 0, 4).tr); err != nil {
		t.Fatalf("control: %v", err)
	}
}

func TestReplaySiteInverse(t *testing.T) {
	if fnvPrime*fnvPrimeInv != 1 {
		t.Fatalf("inverse %#x of %#x is wrong", fnvPrimeInv, fnvPrime)
	}
	for _, line := range []uint32{1, 2, 100, 1 << 20, 1<<31 + 5} {
		i, err := replayEvent(siteID(line), int(line))
		if err != nil || i != int(line)-1 {
			t.Errorf("line %d: event %d, %v", line, i, err)
		}
	}
	if _, err := replayEvent(siteID(10), 5); err == nil {
		t.Error("site of event 10 found in a trace of 5")
	}
}
