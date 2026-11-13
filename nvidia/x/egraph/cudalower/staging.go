package cudalower

import (
	"errors"
	"fmt"
	"maps"
	"slices"
	"strings"
)

// A Staging runs a region of a [Plan] as a pipeline. The region, a
// contiguous range of the plan's kernels, is cut into Segments, each run on
// a pool of SMs of its own; the rows every step of the region launches are
// split into Microbatches equal parts, which pass through the segments in
// order. The zero Staging is the unstaged plan.
//
// A staged region is run under these orderings and no others: for each
// microbatch, the segments run in order and each segment's steps run in the
// order listed; on each pool, the microbatches run in order. Segment i of
// one microbatch may therefore run while segment j of another runs on its
// own pool. [Plan.CheckStaging] states when that computes the same buffers
// as the unstaged plan.
//
// A pool's share is counted in groups of SMs, not SMs. How many SMs make a
// group and which SMs they are is the device's to say and the caller's to
// supply: a Staging names no device.
type Staging struct {
	Segments     []Segment
	Microbatches int

	// ShareEnds runs the first and last segments on one pool, whose share
	// both state and which counts once against the groups available. The
	// pool runs the two segments' launches in microbatch order, so the last
	// segment of one microbatch can fill the time the first segment of the
	// next leaves idle.
	ShareEnds bool
}

// A Segment is one stage of a [Staging].
type Segment struct {
	Steps  []int // indices into Plan.Kernels, in the order they run
	Groups int   // the share of the segment's pool, in SM groups
}

// IsZero reports whether s is the zero Staging, the unstaged plan.
func (s Staging) IsZero() bool {
	return len(s.Segments) == 0 && s.Microbatches == 0 && !s.ShareEnds
}

// Pools returns the number of distinct pools s runs on.
func (s Staging) Pools() int {
	if s.ShareEnds {
		return len(s.Segments) - 1
	}
	return len(s.Segments)
}

// Region returns the range of plan kernels [lo, hi) that s stages.
func (s Staging) Region() (lo, hi int) {
	lo, hi = -1, -1
	for _, seg := range s.Segments {
		for _, i := range seg.Steps {
			if lo < 0 || i < lo {
				lo = i
			}
			hi = max(hi, i+1)
		}
	}
	if lo < 0 {
		return 0, 0
	}
	return lo, hi
}

func (s Staging) String() string {
	if s.IsZero() {
		return "unstaged"
	}
	var b strings.Builder
	for i, seg := range s.Segments {
		if i > 0 {
			b.WriteString(" | ")
		}
		fmt.Fprintf(&b, "%v@%d", seg.Steps, seg.Groups)
	}
	fmt.Fprintf(&b, " x%d", s.Microbatches)
	if s.ShareEnds {
		b.WriteString(" ends-shared")
	}
	return b.String()
}

// The reasons [Plan.CheckStaging] refuses a [Staging]. Each refusal wraps
// exactly one of them.
var (
	// ErrStagingShape: fewer than two segments, a microbatch count below
	// one, a step out of range or listed twice, or steps that are not one
	// contiguous range of the plan.
	ErrStagingShape = errors.New("malformed staging")

	// ErrStagingDependency: a step would run before a step it depends on.
	// Step t depends on an earlier step s of the plan when t reads a buffer
	// s writes, writes a buffer s reads, or writes a buffer s writes.
	ErrStagingDependency = errors.New("staging cut breaks a dependency")

	// ErrStagingRowCoupled: a step's result for one row may depend on
	// another row, or a buffer written in the region is read other than
	// row by row.
	ErrStagingRowCoupled = errors.New("step is not independent across rows")

	// ErrStagingSplit: a step's rows do not split into equal microbatches
	// that touch the same part of every buffer written in the region.
	ErrStagingSplit = errors.New("rows do not split into equal microbatches")

	// ErrStagingShares: a share is not positive, or the pools' shares sum
	// to more groups than are available.
	ErrStagingShares = errors.New("pool shares do not fit")

	// ErrStagingShareEnds: ShareEnds with fewer than three segments, where
	// one pool would run the whole region, or with unequal shares.
	ErrStagingShareEnds = errors.New("first and last segments cannot share a pool")
)

// CheckStaging reports whether s is a legal staging of p on groups SM
// groups: whether every interleaving the orderings of [Staging] allow
// computes the buffers p computes. The zero Staging is legal. A refusal
// wraps one of the ErrStaging errors.
//
// Row independence is read from each step's kernel descriptor, never from
// names: a [SkinnyGEMM] computes out row m from x row m (and from PerRow
// and Full epilogue operands at row m) and reads its weights and PerCol
// operands whole; a [RowKernel] computes row r from row r of its RowData
// and RowScalar tensors, by its addressing, and reads ColVector and Scalar
// tensors whole. A gemm with a reducing store or a fused tail, and a row
// kernel with an Index output, Slots or Cluster, are refused, as is every
// other kind of kernel: their independence across rows is not established
// here. A buffer written in the region must be touched row by row, by
// every step of the region that touches it, over the same extent, so each
// microbatch's part of it is the same bytes for every step; a split-K
// workspace is the one exception, private to its gemm, whose microbatches
// run in order on one pool.
func (p *Plan) CheckStaging(s Staging, groups int) error {
	if s.IsZero() {
		return nil
	}
	if p == nil {
		return fmt.Errorf("check staging: nil plan: %w", ErrStagingShape)
	}
	seg, err := s.segmentOf(len(p.Kernels))
	if err != nil {
		return fmt.Errorf("check staging %s: %w", p.Name, err)
	}
	if err := s.checkShares(groups); err != nil {
		return fmt.Errorf("check staging %s: %w", p.Name, err)
	}
	lo, hi := s.Region()
	steps := make(map[int]stepAccess, hi-lo)
	for i := lo; i < hi; i++ {
		a, err := p.Kernels[i].rowAccesses()
		if err != nil {
			return fmt.Errorf("check staging %s: step %d: %w", p.Name, i, err)
		}
		steps[i] = a
	}
	if err := checkSplit(steps, lo, hi, s.Microbatches); err != nil {
		return fmt.Errorf("check staging %s: %w", p.Name, err)
	}
	if err := checkOrder(steps, seg, s, lo, hi); err != nil {
		return fmt.Errorf("check staging %s: %w", p.Name, err)
	}
	return nil
}

// segmentOf checks the shape of s over a plan of n kernels and returns the
// segment of each step in its region.
func (s Staging) segmentOf(n int) (map[int]int, error) {
	if len(s.Segments) < 2 {
		return nil, fmt.Errorf("%d segments: %w", len(s.Segments), ErrStagingShape)
	}
	if s.Microbatches < 1 {
		return nil, fmt.Errorf("%d microbatches: %w", s.Microbatches, ErrStagingShape)
	}
	seg := make(map[int]int)
	for i, sg := range s.Segments {
		if len(sg.Steps) == 0 {
			return nil, fmt.Errorf("segment %d has no steps: %w", i, ErrStagingShape)
		}
		for _, st := range sg.Steps {
			if st < 0 || st >= n {
				return nil, fmt.Errorf("segment %d: step %d outside 0..%d: %w", i, st, n-1, ErrStagingShape)
			}
			if j, ok := seg[st]; ok {
				return nil, fmt.Errorf("step %d in segments %d and %d: %w", st, j, i, ErrStagingShape)
			}
			seg[st] = i
		}
	}
	lo, hi := s.Region()
	if hi-lo != len(seg) {
		return nil, fmt.Errorf("steps %d..%d are not all staged: %w", lo, hi-1, ErrStagingShape)
	}
	return seg, nil
}

func (s Staging) checkShares(groups int) error {
	if groups < 1 {
		return fmt.Errorf("%d groups available: %w", groups, ErrStagingShares)
	}
	sum := 0
	for i, sg := range s.Segments {
		if sg.Groups < 1 {
			return fmt.Errorf("segment %d share %d: %w", i, sg.Groups, ErrStagingShares)
		}
		if !s.ShareEnds || i < len(s.Segments)-1 {
			sum += sg.Groups
		}
	}
	if s.ShareEnds {
		k := len(s.Segments)
		if k < 3 {
			return fmt.Errorf("%d segments: %w", k, ErrStagingShareEnds)
		}
		if first, last := s.Segments[0].Groups, s.Segments[k-1].Groups; first != last {
			return fmt.Errorf("shares %d and %d: %w", first, last, ErrStagingShareEnds)
		}
	}
	if sum > groups {
		return fmt.Errorf("shares sum to %d of %d groups: %w", sum, groups, ErrStagingShares)
	}
	return nil
}

// A stepAccess is how one launch of a step touches its arguments.
type stepAccess struct {
	rows int         // rows the step launches
	args []argAccess // one per PlanKernel.Args
}

// An argAccess is how a step touches one argument buffer.
type argAccess struct {
	buf   string
	write bool

	// scratch marks a workspace private to the step, such as a split-K
	// gemm's partial sums. A buffer neither scratch nor in views is read
	// whole by every row, as weights are.
	scratch bool

	// views are the row-indexed views of the buffer. Each view addresses
	// unit u = r / group of the step's rows at bytes [u·pitch + lo, u·pitch + hi).
	views []rowView
}

type rowView struct {
	group, pitch, lo, hi int
}

// rowAccesses returns how k touches its arguments, refusing a kernel whose
// rows are not independent; see [Plan.CheckStaging].
func (k PlanKernel) rowAccesses() (stepAccess, error) {
	switch {
	case k.GEMM != nil:
		return k.gemmAccesses()
	case k.Row != nil:
		return k.rowKernelAccesses()
	}
	return stepAccess{}, fmt.Errorf("%s kernel: row independence not established: %w", k.kind(), ErrStagingRowCoupled)
}

func (k PlanKernel) kind() string {
	switch {
	case k.Tile != nil:
		if k.Tile.Grouped {
			return "grouped tile gemm"
		}
		return "tile gemm"
	case k.MMA != nil:
		return "skinny mma"
	case k.UMMA != nil:
		return "umma gemm"
	case k.Quant != nil:
		return "nvfp4 quant"
	case k.RoPE != nil:
		return "rope kv append"
	case k.Attention != nil:
		return "paged attention"
	case k.TopK != nil:
		return "row topk"
	case k.Align != nil:
		return "expert align"
	case k.ExpertSum != nil:
		return "expert sum"
	case k.GEMM != nil:
		return "skinny gemm"
	case k.Row != nil:
		return "row"
	}
	return "empty"
}

func (k PlanKernel) gemmAccesses() (stepAccess, error) {
	g, err := k.GEMM.norm()
	if err != nil {
		return stepAccess{}, fmt.Errorf("%w: %w", err, ErrStagingShape)
	}
	switch {
	case g.Store != StoreWrite:
		return stepAccess{}, fmt.Errorf("skinny gemm %s: %s store adds rows of other launches: %w", g.Name, g.Store, ErrStagingRowCoupled)
	case g.Tail != nil:
		return stepAccess{}, fmt.Errorf("skinny gemm %s: fused tail: row independence not established: %w", g.Name, ErrStagingRowCoupled)
	case k.M < 1:
		return stepAccess{}, fmt.Errorf("skinny gemm %s: M %d: %w", g.Name, k.M, ErrStagingShape)
	}
	params := g.params()
	if len(params) != len(k.Args) {
		return stepAccess{}, fmt.Errorf("skinny gemm %s: %d args for %d parameters: %w", g.Name, len(k.Args), len(params), ErrStagingShape)
	}
	cols := g.N
	if g.GLU {
		cols = g.N / 2
	}
	x := g.X
	if x == 0 {
		x = BF16
	}
	row := func(elems int, d DType) []rowView {
		b := elems * d.Bits() / 8
		return []rowView{{group: 1, pitch: b, hi: b}}
	}
	weights := len(params) - 2 - len(g.Extras) // x, extras, out
	if g.SplitK > 1 {
		weights--
	}
	a := stepAccess{rows: k.M, args: make([]argAccess, len(k.Args))}
	for j, buf := range k.Args {
		acc := argAccess{buf: buf}
		switch e := j - 1 - weights; {
		case j == 0:
			acc.views = row(g.K, x)
		case j <= weights:
			// weights, read whole
		case e < len(g.Extras):
			switch op := g.Extras[e]; op.Broadcast {
			case PerRow:
				acc.views = row(1, op.DType)
			case Full:
				acc.views = row(cols, op.DType)
			}
		case e == len(g.Extras):
			acc.write = true
			acc.views = row(cols, g.Out)
		default:
			acc.write, acc.scratch = true, true
		}
		a.args[j] = acc
	}
	return a, nil
}

func (k PlanKernel) rowKernelAccesses() (stepAccess, error) {
	rk := *k.Row
	switch {
	case rk.Cluster:
		return stepAccess{}, fmt.Errorf("row kernel %s: cluster form depends on the rows launched: %w", rk.Name, ErrStagingRowCoupled)
	case rk.Slots > 0:
		return stepAccess{}, fmt.Errorf("row kernel %s: each row accumulates %d input rows: %w", rk.Name, rk.Slots, ErrStagingRowCoupled)
	case k.Rows < 1:
		return stepAccess{}, fmt.Errorf("row kernel %s: Rows %d: %w", rk.Name, k.Rows, ErrStagingShape)
	}
	if _, err := rk.check(); err != nil {
		return stepAccess{}, fmt.Errorf("%w: %w", err, ErrStagingShape)
	}
	params := rk.params()[1:]
	if len(params) != len(k.Args) {
		return stepAccess{}, fmt.Errorf("row kernel %s: %d args for %d parameters: %w", rk.Name, len(k.Args), len(params), ErrStagingShape)
	}
	view := func(t RowTensor) rowView {
		eb := t.DType.Bits() / 8
		if t.Kind == RowScalar {
			return rowView{group: t.group(), pitch: eb, lo: t.Offset * eb, hi: (t.Offset + 1) * eb}
		}
		gs, rs := t.strides(rk.D)
		width := rk.D
		if t.Padded > 0 {
			width = t.Padded
		}
		return rowView{group: t.group(), pitch: gs * eb, lo: t.Offset * eb, hi: (t.Offset + (t.group()-1)*rs + width) * eb}
	}
	a := stepAccess{rows: k.Rows, args: make([]argAccess, len(k.Args))}
	for j, decl := range params {
		acc := argAccess{buf: k.Args[j], write: !strings.HasPrefix(decl, "const ")}
		name := paramName(decl)
		for _, in := range rk.Inputs {
			if in.buffer() != name {
				continue
			}
			switch in.Kind {
			case RowData, RowScalar:
				acc.views = append(acc.views, view(in))
			case ColVector, Scalar:
				if len(acc.views) > 0 {
					return stepAccess{}, fmt.Errorf("row kernel %s: %s read both whole and by row: %w", rk.Name, name, ErrStagingRowCoupled)
				}
			}
		}
		for _, o := range rk.Outputs {
			if o.Index == name {
				return stepAccess{}, fmt.Errorf("row kernel %s: output %s scatters rows through %s: %w", rk.Name, o.Name, name, ErrStagingRowCoupled)
			}
			if o.Name != name {
				continue
			}
			if o.Kind == RowScalar {
				// A row scalar output is stored at T[Offset + r].
				eb := o.DType.Bits() / 8
				acc.views = append(acc.views, rowView{group: 1, pitch: eb, lo: o.Offset * eb, hi: (o.Offset + 1) * eb})
				continue
			}
			acc.views = append(acc.views, view(o))
		}
		a.args[j] = acc
	}
	return a, nil
}

// shift returns the byte offset of microbatch b's part of v when each
// microbatch launches per rows.
func (v rowView) shift(b, per int) int {
	return b * per / v.group * v.pitch
}

// checkSplit checks that every step of [lo, hi) splits into b equal
// microbatches and that every buffer the region writes is split the same
// way by every step that touches it.
func checkSplit(steps map[int]stepAccess, lo, hi, b int) error {
	type extent struct {
		step, bytes int
	}
	written := make(map[string]int) // buffer -> a step writing it
	for i := lo; i < hi; i++ {
		for _, a := range steps[i].args {
			if a.write {
				if _, ok := written[a.buf]; !ok {
					written[a.buf] = i
				}
			}
		}
	}
	extents := make(map[string]extent)
	scratch := make(map[string]int)
	for i := lo; i < hi; i++ {
		st := steps[i]
		if st.rows%b != 0 {
			return fmt.Errorf("step %d: %d rows into %d microbatches: %w", i, st.rows, b, ErrStagingSplit)
		}
		per := st.rows / b
		for _, a := range st.args {
			for _, v := range a.views {
				if per%v.group != 0 {
					return fmt.Errorf("step %d: %s: %d rows per microbatch split a group of %d: %w", i, a.buf, per, v.group, ErrStagingSplit)
				}
				if v.shift(1, per) != a.views[0].shift(1, per) {
					return fmt.Errorf("step %d: %s: views shift by %d and %d bytes per microbatch: %w", i, a.buf, a.views[0].shift(1, per), v.shift(1, per), ErrStagingSplit)
				}
			}
			w, isWritten := written[a.buf]
			if !isWritten {
				continue
			}
			if a.scratch {
				scratch[a.buf] = i
				continue
			}
			if len(a.views) == 0 {
				return fmt.Errorf("step %d reads all of %s, which step %d writes: %w", i, a.buf, w, ErrStagingRowCoupled)
			}
			for _, v := range a.views {
				if v.lo < 0 || v.hi > v.pitch {
					return fmt.Errorf("step %d: %s: a row unit touches bytes %d..%d of a %d-byte pitch: %w", i, a.buf, v.lo, v.hi, v.pitch, ErrStagingRowCoupled)
				}
				e := extent{i, st.rows / v.group * v.pitch}
				if prev, ok := extents[a.buf]; !ok {
					extents[a.buf] = e
				} else if prev.bytes != e.bytes {
					return fmt.Errorf("%s: step %d spans %d bytes and step %d spans %d: %w", a.buf, prev.step, prev.bytes, i, e.bytes, ErrStagingSplit)
				}
			}
		}
	}
	for buf, i := range scratch {
		for j := lo; j < hi; j++ {
			if j == i {
				continue
			}
			for _, a := range steps[j].args {
				if a.buf == buf {
					return fmt.Errorf("step %d touches %s, the workspace of step %d: %w", j, buf, i, ErrStagingRowCoupled)
				}
			}
		}
	}
	return nil
}

// checkOrder checks that the staged order keeps every dependency of the
// plan's order within one microbatch.
func checkOrder(steps map[int]stepAccess, seg map[int]int, s Staging, lo, hi int) error {
	pos := make(map[int]int) // position of a step within its segment
	for _, sg := range s.Segments {
		for j, st := range sg.Steps {
			pos[st] = j
		}
	}
	before := func(a, b int) bool { // a runs before b in one microbatch
		if seg[a] != seg[b] {
			return seg[a] < seg[b]
		}
		return pos[a] < pos[b]
	}
	touches := func(i int) (reads, writes map[string]bool) {
		reads, writes = make(map[string]bool), make(map[string]bool)
		for _, a := range steps[i].args {
			if a.write {
				writes[a.buf] = true
			} else {
				reads[a.buf] = true
			}
		}
		return reads, writes
	}
	for t := lo; t < hi; t++ {
		rt, wt := touches(t)
		for u := lo; u < t; u++ {
			if before(u, t) {
				continue
			}
			ru, wu := touches(u)
			for _, c := range []struct {
				a, b map[string]bool
				how  string
			}{{wu, rt, "reads"}, {ru, wt, "overwrites"}, {wu, wt, "overwrites"}} {
				for _, buf := range slices.Sorted(maps.Keys(c.a)) {
					if c.b[buf] {
						return fmt.Errorf("step %d in segment %d %s %s of step %d in segment %d: %w", t, seg[t], c.how, buf, u, seg[u], ErrStagingDependency)
					}
				}
			}
		}
	}
	return nil
}

// MicrobatchOffsets returns how to launch step i of p for microbatch b of
// count: the rows to launch, and the byte offset to add to each of the
// step's Args (zero for buffers read whole and for workspaces). It applies
// only to a step that [Plan.CheckStaging] accepts in a region split into
// count microbatches.
func (p *Plan) MicrobatchOffsets(i, b, count int) (rows int, offsets []int, err error) {
	if p == nil || i < 0 || i >= len(p.Kernels) {
		return 0, nil, fmt.Errorf("microbatch offsets: no step %d: %w", i, ErrStagingShape)
	}
	if count < 1 || b < 0 || b >= count {
		return 0, nil, fmt.Errorf("microbatch offsets: microbatch %d of %d: %w", b, count, ErrStagingShape)
	}
	a, err := p.Kernels[i].rowAccesses()
	if err != nil {
		return 0, nil, fmt.Errorf("microbatch offsets: step %d: %w", i, err)
	}
	if err := checkSplit(map[int]stepAccess{i: a}, i, i+1, count); err != nil {
		return 0, nil, fmt.Errorf("microbatch offsets: %w", err)
	}
	per := a.rows / count
	offsets = make([]int, len(a.args))
	for j, arg := range a.args {
		if len(arg.views) > 0 {
			offsets[j] = arg.views[0].shift(b, per)
		}
	}
	return per, offsets, nil
}

// A StagingSpace bounds the stagings [Plan.Stagings] enumerates.
type StagingSpace struct {
	Groups       int   // SM groups available; the pools' shares sum to at most this
	MaxSegments  int   // the most segments a staging has; at least 2
	Microbatches []int // the microbatch counts to try
	Limit        int   // the most stagings to consider; positive
}

// Count returns the number of stagings of a region of n steps that s
// spans, legal or not:
//
//	Σ_{k=2}^{min(MaxSegments, n)} C(n-1, k-1) · (C(Groups, k) + [k ≥ 3]·C(Groups, k-1)) · len(Microbatches)
//
// C(n-1, k-1) contiguous cuts into k segments; C(Groups, k) ways to give k
// pools positive shares summing to at most Groups; C(Groups, k-1) the same
// for k-1 pools when the first and last segments share one.
func (s StagingSpace) Count(n int) int {
	total := 0
	for k := 2; k <= min(s.MaxSegments, n); k++ {
		shares := binomial(s.Groups, k)
		if k >= 3 {
			shares += binomial(s.Groups, k-1)
		}
		total += binomial(n-1, k-1) * shares * len(s.Microbatches)
	}
	return total
}

func binomial(n, k int) int {
	if k < 0 || k > n {
		return 0
	}
	r := 1
	for i := 1; i <= k; i++ {
		r = r * (n - k + i) / i
	}
	return r
}

// Stagings returns the legal stagings of steps [lo, hi) of p in space:
// every cut of the region, in plan order, into contiguous segments; every
// share of space.Groups among their pools at group granularity, with the
// first and last segments on separate pools and, from three segments, on
// one; and every microbatch count in space. It refuses a space whose
// [StagingSpace.Count] exceeds space.Limit.
//
// Cuts follow the plan's order and are not chosen to make segments alike
// in their work. [PlanKernel.Workload] estimates a step's bytes and FLOPs
// for a [CostConfig], but nothing in a plan states a step's working set,
// which such a choice would also compare.
func (p *Plan) Stagings(lo, hi int, space StagingSpace) ([]Staging, error) {
	if p == nil || lo < 0 || hi > len(p.Kernels) || hi-lo < 2 {
		return nil, fmt.Errorf("stagings: region %d..%d: %w", lo, hi, ErrStagingShape)
	}
	if space.MaxSegments < 2 || space.Limit < 1 || len(space.Microbatches) == 0 {
		return nil, fmt.Errorf("stagings: space %+v: %w", space, ErrStagingShape)
	}
	n := hi - lo
	if c := space.Count(n); c > space.Limit {
		return nil, fmt.Errorf("stagings: %d candidates exceed the limit of %d", c, space.Limit)
	}
	var (
		out     []Staging
		lastErr error
	)
	try := func(s Staging) {
		if err := p.CheckStaging(s, space.Groups); err != nil {
			lastErr = err
			return
		}
		out = append(out, s)
	}
	for k := 2; k <= min(space.MaxSegments, n); k++ {
		for _, cut := range cuts(lo, hi, k) {
			for _, ends := range []bool{false, true} {
				pools := k
				if ends {
					if k < 3 {
						continue
					}
					pools = k - 1
				}
				for _, share := range shares(pools, space.Groups) {
					for _, b := range space.Microbatches {
						s := Staging{Segments: make([]Segment, k), Microbatches: b, ShareEnds: ends}
						for i := range k {
							s.Segments[i] = Segment{Steps: cut[i], Groups: share[min(i, pools-1)]}
						}
						if ends {
							s.Segments[k-1].Groups = share[0]
						}
						try(s)
					}
				}
			}
		}
	}
	if len(out) == 0 && lastErr != nil {
		return nil, fmt.Errorf("stagings: none legal: %w", lastErr)
	}
	return out, nil
}

// cuts returns every cut of [lo, hi) into k contiguous segments.
func cuts(lo, hi, k int) [][][]int {
	if k == 1 {
		seg := make([]int, 0, hi-lo)
		for i := lo; i < hi; i++ {
			seg = append(seg, i)
		}
		return [][][]int{{seg}}
	}
	var out [][][]int
	for end := lo + 1; end <= hi-(k-1); end++ {
		first := make([]int, 0, end-lo)
		for i := lo; i < end; i++ {
			first = append(first, i)
		}
		for _, rest := range cuts(end, hi, k-1) {
			out = append(out, append([][]int{first}, rest...))
		}
	}
	return out
}

// shares returns every assignment of positive shares to k pools summing
// to at most groups.
func shares(k, groups int) [][]int {
	if k == 0 {
		return [][]int{nil}
	}
	var out [][]int
	for g := 1; g <= groups-(k-1); g++ {
		for _, rest := range shares(k-1, groups-g) {
			out = append(out, append([]int{g}, rest...))
		}
	}
	return out
}
