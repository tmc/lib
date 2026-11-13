package cudalower

import (
	"bytes"
	"errors"
	"fmt"
	"math/rand/v2"
	"slices"
	"strings"
	"testing"
)

// stagingTestPlan is a four-step plan over 4 tokens: a row norm writing
// normalized rows and a per-row scale, a split-K projection, a per-head
// norm and gate over 4 heads of 64, and a projection whose epilogue reads
// the scale per row and the input as a residual.
func stagingTestPlan(t testing.TB) *Plan {
	const tokens, d, n = 4, 512, 256
	norm := RowKernel{
		Name:   "st_norm",
		D:      d,
		Inputs: []RowTensor{{Name: "x", DType: F32, Kind: RowData}},
		Values: []RowValue{
			{Name: "ss", Reduce: "sum", Body: MustLambda("(mul $0 $0)"), Args: []string{"x"}},
			{Name: "inv", Body: MustLambda("(rsqrt (add (div $0 512) 1e-5))"), Args: []string{"ss"}},
			{Name: "y", Body: MustLambda("(mul $0 $1)"), Args: []string{"x", "inv"}},
		},
		Outputs: []RowTensor{
			{Name: "xn", DType: BF16, Kind: RowData, Value: "y"},
			{Name: "inv_out", DType: F32, Kind: RowScalar, Value: "inv"},
		},
	}
	up := SkinnyGEMM{Name: "st_up", N: n, K: d, MaxM: tokens, Weight: WeightBF16, Out: F32, SplitK: 2, RowsPerBlock: 4, Warps: 4}
	gate := RowKernel{
		Name:   "st_gate",
		D:      64,
		Inputs: []RowTensor{{Name: "h", DType: F32, Kind: RowData, Group: 4}},
		Values: []RowValue{
			{Name: "ss", Reduce: "sum", Body: MustLambda("(mul $0 $0)"), Args: []string{"h"}},
			{Name: "gv", Body: MustLambda("(silu (mul $0 (rsqrt (add (div $1 64) 1e-5))))"), Args: []string{"h", "ss"}},
		},
		Outputs: []RowTensor{{Name: "out", DType: BF16, Kind: RowData, Value: "gv", Group: 4}},
	}
	down := SkinnyGEMM{Name: "st_down", N: d, K: n, MaxM: tokens, Weight: WeightBF16, Out: F32, RowsPerBlock: 4, Warps: 4,
		Epilogue: MustLambda("(add (mul $0 $1) $2)"),
		Extras:   []Operand{{Name: "scale", DType: F32, Broadcast: PerRow}, {Name: "resid", DType: F32, Broadcast: Full}}}
	ws := up.WorkspaceBytes()
	if ws == 0 {
		t.Fatal("split-K gemm has no workspace")
	}
	return &Plan{
		Name: "st",
		Inputs: []Tensor{
			{"x", F32, []int{tokens, d}},
			{"w_up", BF16, []int{n, d}},
			{"w_down", BF16, []int{d, n}},
		},
		Temps: []Tensor{
			{"xn", BF16, []int{tokens, d}},
			{"inv", F32, []int{tokens}},
			{"h", F32, []int{tokens, n}},
			{"up_ws", F32, []int{ws / 4}},
			{"g", BF16, []int{tokens, n}},
		},
		Output: Tensor{"st_out", F32, []int{tokens, d}},
		Kernels: []PlanKernel{
			{Row: &norm, Rows: tokens, Args: []string{"x", "xn", "inv"}},
			{GEMM: &up, M: tokens, Args: []string{"xn", "w_up", "h", "up_ws"}},
			{Row: &gate, Rows: tokens * 4, Args: []string{"h", "g"}},
			{GEMM: &down, M: tokens, Args: []string{"g", "w_down", "inv", "x", "st_out"}},
		},
	}
}

func seg(groups int, steps ...int) Segment { return Segment{Steps: steps, Groups: groups} }

func TestCheckStaging(t *testing.T) {
	p := stagingTestPlan(t)
	tests := []struct {
		name   string
		s      Staging
		groups int
		edit   func(p *Plan)
		want   error // nil means legal
	}{
		{name: "zero", s: Staging{}, groups: 4},
		{name: "two segments", s: Staging{Segments: []Segment{seg(2, 0, 1), seg(2, 2, 3)}, Microbatches: 2}, groups: 4},
		{name: "three segments by row", s: Staging{Segments: []Segment{seg(1, 0), seg(2, 1, 2), seg(1, 3)}, Microbatches: 4}, groups: 4},
		{name: "subregion", s: Staging{Segments: []Segment{seg(1, 1), seg(1, 2)}, Microbatches: 2}, groups: 2},
		{name: "uneven segments", s: Staging{Segments: []Segment{seg(1, 0), seg(1, 1, 2, 3)}, Microbatches: 1}, groups: 2},
		{name: "ends shared", s: Staging{Segments: []Segment{seg(1, 0), seg(2, 1, 2), seg(1, 3)}, Microbatches: 2, ShareEnds: true}, groups: 3},

		{name: "one segment", s: Staging{Segments: []Segment{seg(4, 0, 1, 2, 3)}, Microbatches: 2}, groups: 4, want: ErrStagingShape},
		{name: "no microbatches", s: Staging{Segments: []Segment{seg(2, 0, 1), seg(2, 2, 3)}}, groups: 4, want: ErrStagingShape},
		{name: "step twice", s: Staging{Segments: []Segment{seg(2, 0, 1), seg(2, 1, 2, 3)}, Microbatches: 1}, groups: 4, want: ErrStagingShape},
		{name: "gap", s: Staging{Segments: []Segment{seg(2, 0, 1), seg(2, 3)}, Microbatches: 1}, groups: 4, want: ErrStagingShape},
		{name: "step out of range", s: Staging{Segments: []Segment{seg(2, 3), seg(2, 4)}, Microbatches: 1}, groups: 4, want: ErrStagingShape},

		// The gemm reading xn runs in a segment before the norm writing it.
		{name: "consumer before producer", s: Staging{Segments: []Segment{seg(2, 1), seg(2, 0, 2, 3)}, Microbatches: 2}, groups: 4, want: ErrStagingDependency},
		{name: "consumer first in segment", s: Staging{Segments: []Segment{seg(2, 0, 2, 1), seg(2, 3)}, Microbatches: 2}, groups: 4, want: ErrStagingDependency},

		{name: "share zero", s: Staging{Segments: []Segment{seg(0, 0, 1), seg(2, 2, 3)}, Microbatches: 2}, groups: 4, want: ErrStagingShares},
		{name: "shares exceed groups", s: Staging{Segments: []Segment{seg(3, 0, 1), seg(2, 2, 3)}, Microbatches: 2}, groups: 4, want: ErrStagingShares},
		{name: "no groups", s: Staging{Segments: []Segment{seg(1, 0, 1), seg(1, 2, 3)}, Microbatches: 2}, groups: 0, want: ErrStagingShares},
		{name: "ends shared counted once", s: Staging{Segments: []Segment{seg(2, 0), seg(2, 1, 2), seg(2, 3)}, Microbatches: 2, ShareEnds: true}, groups: 4},
		{name: "ends shared over budget", s: Staging{Segments: []Segment{seg(2, 0), seg(3, 1, 2), seg(2, 3)}, Microbatches: 2, ShareEnds: true}, groups: 4, want: ErrStagingShares},

		{name: "ends shared two segments", s: Staging{Segments: []Segment{seg(2, 0, 1), seg(2, 2, 3)}, Microbatches: 2, ShareEnds: true}, groups: 4, want: ErrStagingShareEnds},
		{name: "ends shared unequal", s: Staging{Segments: []Segment{seg(1, 0), seg(1, 1, 2), seg(2, 3)}, Microbatches: 2, ShareEnds: true}, groups: 4, want: ErrStagingShareEnds},

		{name: "rows not divisible", s: Staging{Segments: []Segment{seg(2, 0), seg(2, 1)}, Microbatches: 3}, groups: 4, want: ErrStagingSplit},
		{name: "head rows not divisible", s: Staging{Segments: []Segment{seg(2, 0, 1), seg(2, 2, 3)}, Microbatches: 3}, groups: 4, want: ErrStagingSplit},
		{name: "microbatch splits a head group", s: Staging{Segments: []Segment{seg(1, 1), seg(1, 2)}, Microbatches: 2}, groups: 2,
			edit: func(p *Plan) {
				p.Kernels[2].Rows = 6
				p.Kernels[2].Row.Inputs[0].Group = 6
				p.Kernels[2].Row.Outputs[0].Group = 6
			}, want: ErrStagingSplit},
		{name: "extents differ", s: Staging{Segments: []Segment{seg(2, 0, 1), seg(2, 2, 3)}, Microbatches: 2}, groups: 4,
			edit: func(p *Plan) { p.Kernels[2].Row.Inputs[0].GroupStride = 512 }, want: ErrStagingSplit},

		{name: "grouped tile gemm", s: Staging{Segments: []Segment{seg(2, 0), seg(2, 1)}, Microbatches: 1}, groups: 4,
			edit: func(p *Plan) { p.Kernels[1] = PlanKernel{Tile: &TileGEMM{Name: "t", Grouped: true}, M: 4} }, want: ErrStagingRowCoupled},
		{name: "expert align", s: Staging{Segments: []Segment{seg(2, 0), seg(2, 1)}, Microbatches: 1}, groups: 4,
			edit: func(p *Plan) { p.Kernels[1] = PlanKernel{Align: &ExpertAlign{Name: "a"}, Rows: 4} }, want: ErrStagingRowCoupled},
		{name: "reducing store", s: Staging{Segments: []Segment{seg(2, 0), seg(2, 1)}, Microbatches: 2}, groups: 4,
			edit: func(p *Plan) { p.Kernels[1].GEMM.Store = StoreReduceAdd }, want: ErrStagingRowCoupled},
		{name: "scatter output", s: Staging{Segments: []Segment{seg(2, 0), seg(2, 1)}, Microbatches: 2}, groups: 4,
			edit: func(p *Plan) {
				p.Kernels[0].Row.Outputs[0].Index, p.Kernels[0].Row.Outputs[0].IndexDType = "idx", I32
				p.Kernels[0].Args = []string{"x", "xn", "idx", "inv"}
			}, want: ErrStagingRowCoupled},
		{name: "written buffer read whole", s: Staging{Segments: []Segment{seg(2, 0, 1), seg(2, 2, 3)}, Microbatches: 2}, groups: 4,
			edit: func(p *Plan) { p.Kernels[3].GEMM.Extras[0].Broadcast = PerCol }, want: ErrStagingRowCoupled},
		{name: "workspace shared", s: Staging{Segments: []Segment{seg(2, 0, 1), seg(2, 2, 3)}, Microbatches: 2}, groups: 4,
			edit: func(p *Plan) { p.Kernels[2].Args[1] = "up_ws" }, want: ErrStagingRowCoupled},
		{name: "row unit overlaps the next", s: Staging{Segments: []Segment{seg(2, 0, 1), seg(2, 2, 3)}, Microbatches: 2}, groups: 4,
			edit: func(p *Plan) { p.Kernels[2].Row.Inputs[0].Offset = 64 }, want: ErrStagingRowCoupled},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			p := clonePlanDeep(p)
			if tt.edit != nil {
				tt.edit(p)
			}
			err := p.CheckStaging(tt.s, tt.groups)
			switch {
			case tt.want == nil && err != nil:
				t.Fatalf("CheckStaging(%v) = %v, want legal", tt.s, err)
			case tt.want != nil && !errors.Is(err, tt.want):
				t.Fatalf("CheckStaging(%v) = %v, want %v", tt.s, err, tt.want)
			}
			if err != nil {
				t.Log(err)
			}
		})
	}
}

// clonePlanDeep copies p so that a test may edit its kernels.
func clonePlanDeep(p *Plan) *Plan {
	cp := *p
	cp.Kernels = slices.Clone(p.Kernels)
	for i, k := range cp.Kernels {
		k.Args = slices.Clone(k.Args)
		if k.GEMM != nil {
			g := *k.GEMM
			g.Extras = slices.Clone(g.Extras)
			k.GEMM = &g
		}
		if k.Row != nil {
			r := *k.Row
			r.Inputs = slices.Clone(r.Inputs)
			r.Outputs = slices.Clone(r.Outputs)
			k.Row = &r
		}
		cp.Kernels[i] = k
	}
	return &cp
}

func TestStagingsCount(t *testing.T) {
	p := stagingTestPlan(t)
	space := StagingSpace{Groups: 4, MaxSegments: 3, Microbatches: []int{1, 2, 4}, Limit: 1000}
	got, err := p.Stagings(0, 4, space)
	if err != nil {
		t.Fatal(err)
	}
	// k=2: 3 cuts · C(4,2) shares; k=3: 3 cuts · (C(4,3) + C(4,2)); three
	// microbatch counts, every one of which splits every step.
	const want = (3*6 + 3*(4+6)) * 3
	if c := space.Count(4); c != want {
		t.Errorf("Count(4) = %d, want %d", c, want)
	}
	if len(got) != want {
		t.Errorf("Stagings returned %d, want %d", len(got), want)
	}
	seen := make(map[string]bool)
	for _, s := range got {
		if seen[s.String()] {
			t.Errorf("staging %v enumerated twice", s)
		}
		seen[s.String()] = true
		if s.Pools() > 0 && s.ShareEnds && s.Segments[0].Groups != s.Segments[len(s.Segments)-1].Groups {
			t.Errorf("staging %v shares ends with unequal shares", s)
		}
	}

	// A microbatch count that splits no step yields nothing legal.
	if _, err := p.Stagings(0, 4, StagingSpace{Groups: 4, MaxSegments: 2, Microbatches: []int{3}, Limit: 100}); !errors.Is(err, ErrStagingSplit) {
		t.Errorf("Stagings with 3 microbatches: %v, want %v", err, ErrStagingSplit)
	}
	// The bound is checked before any staging is built.
	if _, err := p.Stagings(0, 4, StagingSpace{Groups: 4, MaxSegments: 3, Microbatches: []int{1, 2, 4}, Limit: want - 1}); err == nil {
		t.Errorf("Stagings over its limit: no error")
	}
	if _, err := p.Stagings(0, 4, StagingSpace{Groups: 4, MaxSegments: 3, Microbatches: []int{1}}); !errors.Is(err, ErrStagingShape) {
		t.Errorf("Stagings without a limit: %v, want %v", err, ErrStagingShape)
	}
}

func TestMicrobatchOffsets(t *testing.T) {
	p := stagingTestPlan(t)
	tests := []struct {
		step, b, count int
		rows           int
		offsets        []int
	}{
		// x [4,512] F32, xn [4,512] BF16, inv [4] F32.
		{0, 1, 2, 2, []int{2 * 512 * 4, 2 * 512 * 2, 2 * 4}},
		// xn, w_up whole, h [4,256] F32, workspace whole.
		{1, 3, 4, 1, []int{3 * 512 * 2, 0, 3 * 256 * 4, 0}},
		// 16 head rows in groups of 4: microbatch 1 of 2 starts at token 2.
		{2, 1, 2, 8, []int{2 * 256 * 4, 2 * 256 * 2}},
		// g, w_down, inv per row, x as a full [4,512] operand, out.
		{3, 1, 4, 1, []int{256 * 2, 0, 4, 512 * 4, 512 * 4}},
	}
	for _, tt := range tests {
		rows, offs, err := p.MicrobatchOffsets(tt.step, tt.b, tt.count)
		if err != nil {
			t.Fatal(err)
		}
		if rows != tt.rows || !slices.Equal(offs, tt.offsets) {
			t.Errorf("MicrobatchOffsets(%d, %d, %d) = %d, %v; want %d, %v", tt.step, tt.b, tt.count, rows, offs, tt.rows, tt.offsets)
		}
	}
	if _, _, err := p.MicrobatchOffsets(2, 0, 8); !errors.Is(err, ErrStagingSplit) {
		t.Errorf("MicrobatchOffsets splitting a head group: %v, want %v", err, ErrStagingSplit)
	}
}

// stagedLaunch returns the emulator call that launches step k of p over
// rows rows with offs added to its arguments.
func stagedLaunch(t *testing.T, k PlanKernel, rows int, offs []int) string {
	t.Helper()
	args := make([]string, len(k.Args))
	for j, a := range k.Args {
		args[j] = fmt.Sprintf("(decltype(%[1]s))((char*)%[1]s + %[2]d)", a, offs[j])
	}
	switch {
	case k.GEMM != nil:
		grid, block, err := k.GEMM.Grid()
		if err != nil {
			t.Fatal(err)
		}
		return fmt.Sprintf("eg_emu_launch(dim3(%d, %d), dim3(%d), 0, %s<%d>, %s);", grid[0], grid[1], block[0], k.GEMM.Name, rows, strings.Join(args, ", "))
	case k.Row != nil:
		grid, block := k.Row.Grid(rows)
		return fmt.Sprintf("eg_emu_launch(dim3(%d), dim3(%d), 0, %s, %d, %s);", grid[0], block[0], k.Row.Name, rows, strings.Join(args, ", "))
	}
	t.Fatalf("no staged launch for %s kernel", k.kind())
	return ""
}

// stagedOrder returns the launches of s over p's steps [lo, hi) as (step,
// microbatch) pairs. Wavefront order issues, at each tick, the segments
// from last to first, each on the microbatch it has reached; otherwise the
// segments run one after another, each over every microbatch.
func stagedOrder(s Staging, wavefront bool) [][2]int {
	var out [][2]int
	k, b := len(s.Segments), s.Microbatches
	if wavefront {
		for tick := 0; tick < b+k-1; tick++ {
			for i := k - 1; i >= 0; i-- {
				if mb := tick - i; mb >= 0 && mb < b {
					for _, st := range s.Segments[i].Steps {
						out = append(out, [2]int{st, mb})
					}
				}
			}
		}
		return out
	}
	for _, sg := range s.Segments {
		for mb := range b {
			for _, st := range sg.Steps {
				out = append(out, [2]int{st, mb})
			}
		}
	}
	return out
}

// TestStagingsEmulated runs, under cudahostemu, the plan unstaged and
// every staging Stagings enumerates for it, each in two orders the
// staging allows, and requires the output bit for bit. Pool shares and
// whether the ends share a pool change neither the launches nor their
// order here, so stagings that differ only in them run once. The
// emulator runs launches one at a time: this checks the row split and the
// interleaving of microbatches across segments, not concurrent execution.
// A staging that breaks a dependency is refused, and, run anyway, it
// changes the output.
func TestStagingsEmulated(t *testing.T) {
	parallelTest(t)
	p := stagingTestPlan(t)
	stagings, err := p.Stagings(0, len(p.Kernels), StagingSpace{Groups: 4, MaxSegments: 3, Microbatches: []int{1, 2, 4}, Limit: 1000})
	if err != nil {
		t.Fatal(err)
	}
	illegal := Staging{Segments: []Segment{seg(2, 0, 2), seg(2, 1, 3)}, Microbatches: 2}
	if err := p.CheckStaging(illegal, 4); !errors.Is(err, ErrStagingDependency) {
		t.Fatalf("CheckStaging(%v) = %v, want %v", illegal, err, ErrStagingDependency)
	}

	var src strings.Builder
	for _, k := range p.Kernels {
		var s string
		switch {
		case k.GEMM != nil:
			s, err = k.GEMM.CUDA()
		case k.Row != nil:
			s, err = k.Row.CUDA()
		}
		if err != nil {
			t.Fatal(err)
		}
		src.WriteString(s)
	}

	r := rand.New(rand.NewPCG(41, 42))
	var bufs []emuBuf
	for _, in := range p.Inputs {
		env := randEnv(r, in)
		bufs = append(bufs, emuBuf{in.Name, in.DType.cType(), typed{in.DType, env[in.Name].Data}.bytes()})
	}
	var reset strings.Builder // poison every temporary but the workspace, and the output
	for _, tmp := range append(slices.Clone(p.Temps), p.Output) {
		n := size(tmp.Shape) * tmp.DType.Bits() / 8
		if tmp.Name == "up_ws" {
			bufs = append(bufs, emuBuf{tmp.Name, tmp.DType.cType(), make([]byte, n)})
			continue
		}
		bufs = append(bufs, emuBuf{tmp.Name, tmp.DType.cType(), poison(n)})
		fmt.Fprintf(&reset, "for (size_t i = 0; i < %d; i++) ((unsigned char*)%s)[i] = 0xff;\n", n, tmp.Name)
	}
	outBytes := size(p.Output.Shape) * p.Output.DType.Bits() / 8

	var launch strings.Builder
	runs := make(map[string]string) // launch sequence -> result buffer
	addRun := func(order [][2]int, count int) string {
		var seq strings.Builder
		for _, sm := range order {
			rows, offs, err := p.MicrobatchOffsets(sm[0], sm[1], count)
			if err != nil {
				t.Fatal(err)
			}
			seq.WriteString(stagedLaunch(t, p.Kernels[sm[0]], rows, offs) + "\n")
		}
		if name, ok := runs[seq.String()]; ok {
			return name
		}
		name := fmt.Sprintf("run%d", len(runs))
		runs[seq.String()] = name
		bufs = append(bufs, emuBuf{name, "uint8_t", make([]byte, outBytes)})
		fmt.Fprintf(&launch, "{\n%s%sfor (size_t i = 0; i < %d; i++) %s[i] = ((unsigned char*)%s)[i];\n}\n", reset.String(), seq.String(), outBytes, name, p.Output.Name)
		return name
	}
	var plain [][2]int
	for i := range p.Kernels {
		plain = append(plain, [2]int{i, 0})
	}
	ref := addRun(plain, 1)
	type check struct {
		s    Staging
		runs [2]string
	}
	var checks []check
	for _, s := range stagings {
		checks = append(checks, check{s, [2]string{addRun(stagedOrder(s, true), s.Microbatches), addRun(stagedOrder(s, false), s.Microbatches)}})
	}
	bad := addRun(stagedOrder(illegal, true), illegal.Microbatches)
	t.Logf("%d stagings, %d distinct launch sequences", len(stagings), len(runs))

	res := runEmu(t, src.String(), launch.String(), bufs...)
	want := res[ref]
	if bytes.Equal(want, poison(outBytes)) || len(want) != outBytes {
		t.Fatalf("unstaged run left the output unwritten")
	}
	for _, c := range checks {
		for i, run := range c.runs {
			if !bytes.Equal(res[run], want) {
				t.Errorf("staging %v (order %d) differs from the unstaged plan", c.s, i)
			}
		}
	}
	if bytes.Equal(res[bad], want) {
		t.Errorf("illegal staging %v matches the unstaged plan: the emulation cannot see the dependency it breaks", illegal)
	}
}
