package cudaptx

import (
	"errors"
	"os"
	"strings"
	"testing"
)

// volatileLoads stops at every ld.volatile in k whose address comes from
// parameter 3, the yield flag of the yield.cu fixtures. tile_clock_wait
// also polls another word, which is not a stop.
func volatileLoads(k *Kernel) func(int) bool {
	flag := map[int]bool{}
	accesses, err := AddressOrigins(k)
	if err != nil {
		panic(err)
	}
	for _, a := range accesses {
		if a.Param == 3 || len(k.Params) == 1 && a.Param == 0 {
			flag[a.Inst] = true
		}
	}
	return func(i int) bool { return flag[i] && strings.HasPrefix(k.Instructions[i].Opcode, "ld.volatile") }
}

func yieldKernel(t *testing.T, name string) *Kernel {
	t.Helper()
	data, err := os.ReadFile("testdata/yield.sm121a.ptx")
	if err != nil {
		t.Fatal(err)
	}
	m, err := ParseBytes(data)
	if err != nil {
		t.Fatal(err)
	}
	k := m.Kernel(name)
	if k == nil {
		t.Fatalf("no kernel %s in yield.sm121a.ptx", name)
	}
	return k
}

func TestStopRunsFixtures(t *testing.T) {
	for _, tt := range []struct {
		name   string
		stops  int
		maxRun int64 // 0: check only that it is bounded
	}{
		// From the entry: 4 ld.param, 3 cvta, 2 mov; 2 mov before the
		// inner loop; 1000 trips of its 10-instruction body; setp, bra,
		// atom and the flag read. The .pragma is not an instruction.
		{"tile_counted", 1, 9 + 2 + 1000*10 + 4},
		// As tile_counted, with 100 trips of a 12-instruction body that
		// steps its counter through a copy.
		{"tile_down", 1, 9 + 2 + 100*12 + 4},
		{"tile_unrolled", 1, 0},
		{"tile_two_stops", 2, 0},
	} {
		t.Run(tt.name, func(t *testing.T) {
			k := yieldKernel(t, tt.name)
			rb, err := StopRuns(k, volatileLoads(k))
			if err != nil {
				t.Fatal(err)
			}
			if len(rb.Stops) != tt.stops {
				t.Errorf("stops %v, want %d", rb.Stops, tt.stops)
			}
			if tt.maxRun != 0 && rb.MaxRun != tt.maxRun {
				t.Errorf("MaxRun = %d, want %d", rb.MaxRun, tt.maxRun)
			}
			if rb.MaxRun <= 0 {
				t.Errorf("MaxRun = %d, want positive", rb.MaxRun)
			}
		})
	}
	// Two flag reads halve the longest run of the same work.
	one, _ := StopRuns(yieldKernel(t, "tile_counted"), volatileLoads(yieldKernel(t, "tile_counted")))
	k := yieldKernel(t, "tile_two_stops")
	two, _ := StopRuns(k, volatileLoads(k))
	if two.MaxRun >= one.MaxRun || two.MaxRun < 500*10 {
		t.Errorf("two stops: MaxRun %d, want between 5000 and %d", two.MaxRun, one.MaxRun)
	}
}

func TestStopRunsRefusesFixtures(t *testing.T) {
	for _, tt := range []struct {
		name, want string
	}{
		{"tile_no_flag", "back edges"},
		{"tile_weak_flag", "no proven trip count"},
		{"tile_runtime", "not a mov of an immediate"},
		// Bounded by %globaltimer, as a stepwait wait is: its time is
		// bounded, its instructions are not.
		{"tile_clock_wait", "no proven trip count"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			k := yieldKernel(t, tt.name)
			_, err := StopRuns(k, volatileLoads(k))
			if !errors.Is(err, ErrUnboundedRun) || !strings.Contains(err.Error(), tt.want) {
				t.Fatalf("StopRuns = %v, want ErrUnboundedRun containing %q", err, tt.want)
			}
		})
	}
	// With no stop points at all, the tile loop of tile_counted never
	// ends a run.
	k := yieldKernel(t, "tile_counted")
	if _, err := StopRuns(k, func(int) bool { return false }); !errors.Is(err, ErrUnboundedRun) {
		t.Fatalf("tile_counted with no stops: %v, want ErrUnboundedRun", err)
	}
}

// loopKernel returns a kernel whose body is pre, then a loop labeled L
// whose body is loop, then ret.
func loopKernel(t *testing.T, pre, loop string) *Kernel {
	t.Helper()
	src := `.version 9.5
.target sm_121a
.address_size 64
.visible .entry k(.param .u64 k_param_0)
{
	.reg .pred %p<4>;
	.reg .b32 %r<16>;
	.reg .b64 %rd<4>;
` + pre + `
L:
` + loop + `
	ret;
}
`
	m, err := ParseString(src)
	if err != nil {
		t.Fatal(err)
	}
	return m.Kernel("k")
}

func TestStopRunsCountedLoops(t *testing.T) {
	const body = 2 // the add and the setp, beside the branch
	for _, tt := range []struct {
		name      string
		pre, loop string
		trips     int64 // 0: refused
		want      string
	}{
		{"up ne", "mov.b32 %r1, 0;", "add.s32 %r1, %r1, 1;\nsetp.ne.s32 %p1, %r1, 64;\n@%p1 bra L;", 64, ""},
		{"up lt signed", "mov.b32 %r1, -10;", "add.s32 %r1, %r1, 4;\nsetp.lt.s32 %p1, %r1, 10;\n@%p1 bra L;", 5, ""},
		{"compare before step", "mov.b32 %r1, 0;", "setp.lt.u32 %p1, %r1, 9;\nadd.s32 %r1, %r1, 1;\n@%p1 bra L;", 10, ""},
		{"down sub", "mov.b32 %r1, 100;", "sub.s32 %r1, %r1, 10;\nsetp.gt.s32 %p1, %r1, 0;\n@%p1 bra L;", 10, ""},
		{"negated eq", "mov.b32 %r1, 0;", "add.s32 %r1, %r1, 2;\nsetp.eq.s32 %p1, %r1, 32;\n@!%p1 bra L;", 16, ""},
		{"64-bit", "mov.b64 %rd1, 0;", "add.s64 %rd1, %rd1, 1;\nsetp.lo.u64 %p1, %rd1, 7;\n@%p1 bra L;", 7, ""},
		// 3 never lands on 1000 before wrapping 2^32.
		{"ne never met", "mov.b32 %r1, 0;", "add.s32 %r1, %r1, 3;\nsetp.ne.s32 %p1, %r1, 1000;\n@%p1 bra L;", 0, "trips"},
		{"limit in a register", "mov.b32 %r1, 0;\nld.param.b32 %r2, [k_param_0];", "add.s32 %r1, %r1, 1;\nsetp.ne.s32 %p1, %r1, %r2;\n@%p1 bra L;", 0, "immediate"},
		{"guarded step", "mov.b32 %r1, 0;\nsetp.eq.s32 %p2, %r1, 0;", "@%p2 add.s32 %r1, %r1, 1;\nsetp.ne.s32 %p1, %r1, 64;\n@%p1 bra L;", 0, "not an add"},
		{"two steps", "mov.b32 %r1, 0;", "add.s32 %r1, %r1, 1;\nadd.s32 %r1, %r1, 1;\nsetp.ne.s32 %p1, %r1, 64;\n@%p1 bra L;", 0, "not defined once"},
		{"initialized twice", "mov.b32 %r1, 0;\nmov.b32 %r1, 5;", "add.s32 %r1, %r1, 1;\nsetp.ne.s32 %p1, %r1, 64;\n@%p1 bra L;", 0, "more than once"},
		{"not initialized", "", "add.s32 %r1, %r1, 1;\nsetp.ne.s32 %p1, %r1, 64;\n@%p1 bra L;", 0, "not initialized"},
		{"unconditional", "mov.b32 %r1, 0;", "add.s32 %r1, %r1, 1;\nbra L;", 0, "back edge"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			k := loopKernel(t, tt.pre, tt.loop)
			rb, err := StopRuns(k, func(int) bool { return false })
			if tt.trips == 0 {
				if !errors.Is(err, ErrUnboundedRun) || !strings.Contains(err.Error(), tt.want) {
					t.Fatalf("StopRuns = %+v, %v; want ErrUnboundedRun containing %q", rb, err, tt.want)
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			pre := int64(strings.Count(tt.pre, ";"))
			if want := pre + tt.trips*(body+1) + 1; rb.MaxRun != want {
				t.Fatalf("MaxRun = %d, want %d (%d trips)", rb.MaxRun, want, tt.trips)
			}
		})
	}
}

// TestStopRunsReentry checks that a counted loop inside an outer loop is
// refused when its counter is initialized once before the outer loop: the
// second entry starts from where the first left off.
func TestStopRunsReentry(t *testing.T) {
	const tmpl = `.version 9.5
.target sm_121a
.address_size 64
.visible .entry k(.param .u64 k_param_0)
{
	.reg .pred %p<4>;
	.reg .b32 %r<16>;
	.reg .b64 %rd<4>;
	ld.param.u64 %rd1, [k_param_0];
	cvta.to.global.u64 %rd2, %rd1;
	INIT_OUTSIDE
OUTER:
	INIT_INSIDE
INNER:
	add.s32 %r1, %r1, 1;
	setp.ne.s32 %p1, %r1, 8;
	@%p1 bra INNER;
	ld.volatile.global.u32 %r2, [%rd2];
	setp.eq.s32 %p2, %r2, 0;
	@%p2 bra OUTER;
	ret;
}
`
	for _, tt := range []struct {
		name            string
		outside, inside string
		ok              bool
	}{
		{"reset each tile", "", "mov.b32 %r1, 0;", true},
		{"reset once", "mov.b32 %r1, 0;", "", false},
	} {
		t.Run(tt.name, func(t *testing.T) {
			src := strings.NewReplacer("INIT_OUTSIDE", tt.outside, "INIT_INSIDE", tt.inside).Replace(tmpl)
			m, err := ParseString(src)
			if err != nil {
				t.Fatal(err)
			}
			k := m.Kernel("k")
			_, err = StopRuns(k, volatileLoads(k))
			if (err == nil) != tt.ok {
				t.Fatalf("StopRuns = %v, want ok %v", err, tt.ok)
			}
			if !tt.ok && !strings.Contains(err.Error(), "without passing") {
				t.Fatalf("StopRuns = %v, want a re-entry refusal", err)
			}
		})
	}
}

// TestStopRunsLoopBetweenStops checks a loop that sits between two flag
// reads: with a back edge and no flag read in it, the run from the first
// read to the second is unbounded and must be refused, though the kernel
// has stop points; with the read inside the loop, every cycle passes a
// stop point and the run is bounded.
func TestStopRunsLoopBetweenStops(t *testing.T) {
	const tmpl = `.version 9.5
.target sm_121a
.address_size 64
.visible .entry k(.param .u64 k_param_0, .param .u32 k_param_1)
{
	.reg .pred %p<4>;
	.reg .b32 %r<16>;
	.reg .b64 %rd<4>;
	ld.param.u64 %rd1, [k_param_0];
	ld.param.u32 %r1, [k_param_1];
	cvta.to.global.u64 %rd2, %rd1;
	ld.volatile.global.u32 %r2, [%rd2];
L:
	add.s32 %r1, %r1, -1;
	READ_IN_LOOP
	setp.ne.s32 %p1, %r1, 0;
	@%p1 bra L;
	ld.volatile.global.u32 %r4, [%rd2];
	ret;
}
`
	for _, tt := range []struct {
		name   string
		inLoop string
		ok     bool
	}{
		{"no read in loop", "ld.global.u32 %r3, [%rd2+4];", false},
		{"read in loop", "ld.volatile.global.u32 %r3, [%rd2];", true},
	} {
		t.Run(tt.name, func(t *testing.T) {
			m, err := ParseString(strings.Replace(tmpl, "READ_IN_LOOP", tt.inLoop, 1))
			if err != nil {
				t.Fatal(err)
			}
			k := m.Kernel("k")
			flagReads := 0
			stop := func(i int) bool {
				return strings.HasPrefix(k.Instructions[i].Opcode, "ld.volatile")
			}
			for i := range k.Instructions {
				if stop(i) {
					flagReads++
				}
			}
			rb, err := StopRuns(k, stop)
			if tt.ok {
				if err != nil {
					t.Fatal(err)
				}
				if len(rb.Stops) != 3 {
					t.Errorf("stops %v, want 3", rb.Stops)
				}
				// The longest run is the entry to the first stop: 3
				// params and cvta, the read; or a cycle: setp, bra,
				// add, the read.
				if want := int64(4); rb.MaxRun != want {
					t.Errorf("MaxRun = %d, want %d", rb.MaxRun, want)
				}
				return
			}
			if len(rb.Stops) != 0 {
				t.Errorf("refused, but returned stops %v", rb.Stops)
			}
			if !errors.Is(err, ErrUnboundedRun) || !strings.Contains(err.Error(), "loop at line 14") {
				t.Fatalf("StopRuns = %v, want ErrUnboundedRun naming the loop at line 14", err)
			}
			// The kernel has two stop points; the loop between them
			// is what is refused.
			if flagReads != 2 {
				t.Fatalf("fixture has %d flag reads, want 2", flagReads)
			}
		})
	}
}
