package cudalower

import (
	"bytes"
	"cmp"
	"debug/elf"
	"errors"
	"fmt"
	"slices"
	"strings"

	"github.com/ianlancetaylor/demangle"
	"github.com/tmc/lib/nvidia/x/egraph/kernelrank"
	"github.com/tmc/lib/nvidia/x/elfinspect"
)

// ErrNotDescribed is why a plan step has no description: its kernel's work
// is not derived here, or the cubin given does not hold its kernel.
var ErrNotDescribed = errors.New("kernel not described")

// A KernelLaunch is the launch a plan step makes: the entry point it runs
// and its shape.
type KernelLaunch struct {
	// Kernel is the entry point's source name. A skinny gemm's is its
	// template instantiation, such as "proj<4>".
	Kernel        string
	Grid, Block   [3]int
	DynamicShared int // bytes
}

// Launch returns the launch k's launcher makes for k's rows.
func (k PlanKernel) Launch() (KernelLaunch, error) {
	l, err := k.launch()
	if err != nil {
		return KernelLaunch{}, fmt.Errorf("launch of %s %s: %w", k.kind(), planKernelName(k), err)
	}
	if slices.Contains(l.Grid[:], 0) || slices.Contains(l.Block[:], 0) {
		return KernelLaunch{}, fmt.Errorf("launch of %s %s: grid %v block %v launches nothing", k.kind(), planKernelName(k), l.Grid, l.Block)
	}
	return l, nil
}

func (k PlanKernel) launch() (KernelLaunch, error) {
	switch {
	case k.GEMM != nil:
		g, err := k.GEMM.norm()
		if err != nil {
			return KernelLaunch{}, err
		}
		if k.M < 1 || k.M > g.MaxM {
			return KernelLaunch{}, fmt.Errorf("M %d outside 1..%d", k.M, g.MaxM)
		}
		grid, block, _ := g.Grid()
		return KernelLaunch{Kernel: fmt.Sprintf("%s<%d>", g.Name, k.M), Grid: grid, Block: block}, nil
	case k.MMA != nil:
		grid, block, err := k.MMA.Grid()
		if err != nil {
			return KernelLaunch{}, err
		}
		return KernelLaunch{Kernel: k.MMA.Name, Grid: grid, Block: block, DynamicShared: k.MMA.SharedBytes()}, nil
	case k.Tile != nil:
		t, err := k.Tile.norm()
		if err != nil {
			return KernelLaunch{}, err
		}
		rows, experts := k.M, 1
		if t.Grouped {
			rows, experts = k.MaxRows, k.Experts
		}
		grid, block := t.Grid(rows, experts)
		return KernelLaunch{Kernel: t.Name, Grid: grid, Block: block, DynamicShared: t.SharedBytes()}, nil
	case k.UMMA != nil:
		grid, block := k.UMMA.Grid(k.M)
		return KernelLaunch{Kernel: k.UMMA.Name, Grid: grid, Block: block, DynamicShared: k.UMMA.SharedBytes()}, nil
	case k.Quant != nil:
		grid, block := k.Quant.Grid(k.M)
		return KernelLaunch{Kernel: k.Quant.Name, Grid: grid, Block: block}, nil
	case k.RoPE != nil:
		grid, block := k.RoPE.Grid(k.M)
		return KernelLaunch{Kernel: k.RoPE.Name, Grid: grid, Block: block}, nil
	case k.Attention != nil:
		a, g, err := k.Attention.norm()
		if err != nil {
			return KernelLaunch{}, err
		}
		if a.DeviceSplits || a.ClusterCombine {
			return KernelLaunch{}, errors.New("the launcher sizes the grid on the device")
		}
		grid, block := a.Grid(k.Batch, k.MaxKeys)
		l := KernelLaunch{Kernel: a.Name, Grid: grid, Block: block}
		if a.WGMMA {
			sq := 64 * 64
			if a.Swizzle {
				sq = 64 * 128
			}
			l.DynamicShared = sq + max(a.Stages*g.stageBytes(a.Depth), 4*64*HeadDim)
		}
		return l, nil
	case k.TopK != nil:
		grid, block := k.TopK.Grid(k.Rows)
		return KernelLaunch{Kernel: k.TopK.Name, Grid: grid, Block: block}, nil
	case k.Align != nil:
		a, err := k.Align.norm()
		if err != nil {
			return KernelLaunch{}, err
		}
		if k.Rows < 1 {
			return KernelLaunch{}, fmt.Errorf("%d tokens", k.Rows)
		}
		return KernelLaunch{Kernel: a.Name, Grid: [3]int{1, 1, 1}, Block: [3]int{32 * a.Warps, 1, 1}}, nil
	case k.ExpertSum != nil:
		grid, block := k.ExpertSum.Grid(k.Rows)
		return KernelLaunch{Kernel: k.ExpertSum.Name, Grid: grid, Block: block}, nil
	case k.Row != nil:
		if _, err := k.Row.check(); err != nil {
			return KernelLaunch{}, err
		}
		l := k.Row.Launch(k.Rows)
		return KernelLaunch{Kernel: l.Kernel, Grid: l.Grid, Block: l.Block}, nil
	}
	return KernelLaunch{}, errors.New("no kernel")
}

// Resources are what a compiled kernel holds per thread and per block,
// as its cubin records them.
type Resources struct {
	Registers    int // per thread (EIATTR_REGCOUNT)
	StaticShared int // bytes of .nv.shared.<kernel>, the driver's reservation included
	FrameBytes   int // per-thread stack frame (EIATTR_FRAME_SIZE)
	CodeBytes    int // sh_size of .text.<kernel>
}

// CubinResources returns the resources of each entry point of the cubin
// in data, keyed by source name: an extern "C" entry's symbol, and a C++
// entry's demangled name without its parameters, such as "proj<4>". An
// entry whose cubin omits its register count or frame size is left out:
// its resources are not known, and are not guessed.
func CubinResources(data []byte) (map[string]Resources, error) {
	f, err := elfinspect.OpenCubin(bytes.NewReader(data))
	if err != nil {
		return nil, fmt.Errorf("cubin resources: %w", err)
	}
	return cubinResources(f)
}

func cubinResources(f *elf.File) (map[string]Resources, error) {
	ks, err := elfinspect.Kernels(f)
	if err != nil {
		return nil, fmt.Errorf("cubin resources: %w", err)
	}
	rs := make(map[string]Resources, len(ks))
	for _, k := range ks {
		if k.Registers == 0 || k.FrameBytes < 0 {
			continue
		}
		name := entrySourceName(k.Name)
		if _, dup := rs[name]; dup {
			return nil, fmt.Errorf("cubin resources: two entry points named %s", name)
		}
		text := f.Section(".text." + k.Name)
		if text == nil {
			continue
		}
		rs[name] = Resources{Registers: k.Registers, StaticShared: k.SharedBytes, FrameBytes: k.FrameBytes, CodeBytes: int(text.Size)}
	}
	return rs, nil
}

// entrySourceName returns the source name of an entry point's symbol.
func entrySourceName(sym string) string {
	if !strings.HasPrefix(sym, "_Z") {
		return sym
	}
	s, err := demangle.ToString(sym, demangle.NoParams)
	if err != nil {
		return sym
	}
	return s
}

// Describe returns the launches of p's steps as a kernelrank candidate
// states them, one per step in plan order: each step's kernel and launch
// shape, its compiled resources and text size from res (as
// [CubinResources] reads them from the cubin the plan was compiled to),
// and its work. A step that s
// stages is launched once per microbatch, over that microbatch's rows;
// its launch is one microbatch's and its Work covers them all. Count,
// SMs, Overlap and Follows are left zero, for the caller to set from how
// the plan runs.
//
// A step whose work this package does not derive, or whose kernel res
// does not hold, is an error naming it that wraps [ErrNotDescribed].
func (p *Plan) Describe(s Staging, res map[string]Resources) ([]kernelrank.Launch, error) {
	count := make([]int, len(p.Kernels))
	for i := range count {
		count[i] = 1
	}
	if !s.IsZero() {
		lo, hi := s.Region()
		if lo < 0 || hi > len(p.Kernels) || s.Microbatches < 1 {
			return nil, fmt.Errorf("describe %s: staging %v of %d steps: %w", p.Name, s, len(p.Kernels), ErrStagingShape)
		}
		for i := lo; i < hi; i++ {
			count[i] = s.Microbatches
		}
	}
	ls := make([]kernelrank.Launch, len(p.Kernels))
	for i, k := range p.Kernels {
		l, err := k.describe(count[i], res)
		if err != nil {
			return nil, fmt.Errorf("describe %s: step %d: %w", p.Name, i, err)
		}
		ls[i] = l
	}
	return ls, nil
}

// describe returns k launched count times, each over 1/count of its rows.
func (k PlanKernel) describe(count int, res map[string]Resources) (kernelrank.Launch, error) {
	name := fmt.Sprintf("%s %s", k.kind(), planKernelName(k))
	w, err := k.work(count)
	if err != nil {
		return kernelrank.Launch{}, fmt.Errorf("%s: %w", name, err)
	}
	mb, err := k.withRows(k.rows() / count)
	if err != nil {
		return kernelrank.Launch{}, fmt.Errorf("%s: %w", name, err)
	}
	l, err := mb.Launch()
	if err != nil {
		return kernelrank.Launch{}, err
	}
	r, ok := res[l.Kernel]
	if !ok {
		return kernelrank.Launch{}, fmt.Errorf("%s: entry %s is not in the cubin: %w", name, l.Kernel, ErrNotDescribed)
	}
	return kernelrank.Launch{
		Kernel:        l.Kernel,
		Grid:          [3]uint32{uint32(l.Grid[0]), uint32(l.Grid[1]), uint32(l.Grid[2])},
		Block:         [3]uint32{uint32(l.Block[0]), uint32(l.Block[1]), uint32(l.Block[2])},
		DynamicShared: l.DynamicShared,
		Registers:     &r.Registers,
		StaticShared:  &r.StaticShared,
		FrameBytes:    &r.FrameBytes,
		CodeBytes:     &r.CodeBytes,
		Work:          &w,
	}, nil
}

// rows returns the rows k launches.
func (k PlanKernel) rows() int {
	if k.GEMM != nil {
		return k.M
	}
	return k.Rows
}

// withRows returns k launched over rows rows.
func (k PlanKernel) withRows(rows int) (PlanKernel, error) {
	switch {
	case k.GEMM != nil:
		k.M = rows
	case k.Row != nil:
		k.Rows = rows
	default:
		if rows != k.rows() {
			return k, fmt.Errorf("rows of a %s kernel do not split: %w", k.kind(), ErrStagingRowCoupled)
		}
	}
	return k, nil
}

// Work returns the work of one launch of k over its rows; see
// [Plan.Describe]. Its derivation says what was counted.
func (k PlanKernel) Work() (kernelrank.Work, error) {
	w, err := k.work(1)
	if err != nil {
		return kernelrank.Work{}, fmt.Errorf("work of %s %s: %w", k.kind(), planKernelName(k), err)
	}
	return w, nil
}

// work returns the work of count launches of k, launch b over rows
// [b·rows/count, (b+1)·rows/count).
//
// Bytes are counted as the kernel's source issues its global accesses:
// for each warp-wide load or store instruction, the 32-byte sectors its
// active lanes address, with every buffer starting on a sector (as
// cudaMalloc places them). ReadBytes and WriteBytes are those sectors
// times 32, over all instructions; WorkingSetBytes is the distinct
// sectors of every buffer, loads and stores together. Atomics are not
// loads or stores and are not counted.
func (k PlanKernel) work(count int) (kernelrank.Work, error) {
	if k.GEMM == nil && k.Row == nil {
		return kernelrank.Work{}, fmt.Errorf("work of a %s kernel is not derived: %w", k.kind(), ErrNotDescribed)
	}
	rows := k.rows()
	if count < 1 || rows < count || rows%count != 0 {
		return kernelrank.Work{}, fmt.Errorf("%d rows in %d launches: %w", rows, count, ErrStagingSplit)
	}
	per := rows / count
	var t traffic
	var flops float64
	var how string
	for b := range count {
		var f float64
		var err error
		switch {
		case k.GEMM != nil:
			f, how, err = k.gemmTraffic(&t, b*per, per)
		default:
			f, how, err = k.rowTraffic(&t, b*per, per)
		}
		if err != nil {
			return kernelrank.Work{}, err
		}
		flops += f
	}
	d := "global loads and stores counted in 32-byte sectors per warp instruction, as the emitted source issues them; " + how
	if count > 1 {
		d += fmt.Sprintf("; %d launches of %d rows", count, per)
	}
	return kernelrank.Work{
		ReadBytes:       32 * t.loads,
		WriteBytes:      32 * t.stores,
		WorkingSetBytes: 32 * t.distinct(),
		ScalarFLOPs:     flops,
		Derivation:      d,
	}, nil
}

// traffic counts the sectors a kernel's global accesses touch.
type traffic struct {
	loads, stores int64
	touched       map[string][][2]int64 // buffer → sector ranges [lo, hi)
}

// access records one warp-wide access of width bytes per lane at the
// byte offsets off of buffer buf.
func (t *traffic) access(buf string, store bool, width int, off []int64) {
	if len(off) == 0 {
		return
	}
	n := int64(0)
	last := int64(-1)
	for _, o := range off { // offsets ascend within an instruction here
		lo, hi := o/32, (o+int64(width)+31)/32
		if lo <= last {
			lo = last + 1
		}
		if hi > lo {
			n += hi - lo
			t.touch(buf, lo, hi)
		}
		last = max(last, hi-1)
	}
	if store {
		t.stores += n
	} else {
		t.loads += n
	}
}

// span records a warp-wide access of n contiguous bytes at byte offset
// off of buf.
func (t *traffic) span(buf string, store bool, off, n int64) {
	if n <= 0 {
		return
	}
	lo, hi := off/32, (off+n+31)/32
	if store {
		t.stores += hi - lo
	} else {
		t.loads += hi - lo
	}
	t.touch(buf, lo, hi)
}

func (t *traffic) touch(buf string, lo, hi int64) {
	if t.touched == nil {
		t.touched = make(map[string][][2]int64)
	}
	rs := t.touched[buf]
	if n := len(rs); n > 0 && rs[n-1][1] >= lo && rs[n-1][0] <= lo {
		rs[n-1][1] = max(rs[n-1][1], hi)
	} else {
		rs = append(rs, [2]int64{lo, hi})
	}
	t.touched[buf] = rs
}

// distinct returns the number of distinct sectors touched.
func (t *traffic) distinct() int64 {
	var n int64
	for _, rs := range t.touched {
		slices.SortFunc(rs, func(a, b [2]int64) int { return cmp.Compare(a[0], b[0]) })
		end := int64(-1)
		for _, r := range rs {
			lo := max(r[0], end)
			if r[1] > lo {
				n += r[1] - lo
				end = r[1]
			}
		}
	}
	return n
}

// lambdaFLOPs returns the FP32 operations l's source performs on one
// element: one for each add, sub, mul, div and recip, and the add and
// divide of sigmoid and silu. Comparisons, negation, conversions and the
// special functions (exp, log, sqrt, rsqrt, cos, sin) are not counted.
func lambdaFLOPs(l Lambda) int {
	if l.root == nil {
		return 0
	}
	var count func(n *lambdaNode) int
	count = func(n *lambdaNode) int {
		c := 0
		switch n.op {
		case "add", "sub", "mul", "div", "recip":
			c = 1
		case "sigmoid", "silu":
			c = 2
		}
		for _, kid := range n.kids {
			c += count(kid)
		}
		return c
	}
	return count(l.root)
}

// gemmTraffic records the global accesses of g's launch over rows
// [r0, r0+m) and returns its FLOPs.
func (k PlanKernel) gemmTraffic(t *traffic, r0, m int) (float64, string, error) {
	g, err := k.GEMM.norm()
	switch {
	case err != nil:
		return 0, "", err
	case g.SplitK > 1:
		return 0, "", fmt.Errorf("work of a split-K skinny gemm is not derived: %w", ErrNotDescribed)
	case g.Tail != nil:
		return 0, "", fmt.Errorf("work of a skinny gemm with a fused tail is not derived: %w", ErrNotDescribed)
	case g.Store != StoreWrite:
		return 0, "", fmt.Errorf("work of a skinny gemm with a %s store is not derived: %w", g.Store, ErrNotDescribed)
	case m < 1 || m > g.MaxM:
		return 0, "", fmt.Errorf("M %d outside 1..%d", m, g.MaxM)
	}
	params := g.params()
	if len(params) != len(k.Args) {
		return 0, "", fmt.Errorf("%d args for %d parameters", len(k.Args), len(params))
	}
	arg := make(map[string]string, len(params)) // parameter → buffer
	for i, p := range params {
		arg[paramName(p)] = k.Args[i]
	}
	R, W, N, K := g.RowsPerBlock, g.Warps, g.N, g.K
	E := g.Weight.chunk()
	steps := K / (32 * E)
	blocks := N / R
	lanes := func(base, stride int64) []int64 {
		off := make([]int64, 32)
		for l := range off {
			off[l] = base + int64(l)*stride
		}
		return off
	}
	wrow := func(blk, r int) int {
		if g.GLU {
			h0 := blk * (R / 2)
			if r < R/2 {
				return h0 + r
			}
			return N/2 + h0 + r - R/2
		}
		return blk*R + r
	}
	// x loads: 16 bytes of BF16 per lane, or 32 of F32 as two 16-byte
	// loads (eg_ldg_f32_bf16x8), for every row m and every K step of
	// every block.
	xload := func(row int64, elem int64) {
		if g.X == F32 {
			for h := range int64(2) {
				t.access(arg["x"], false, 16, lanes(row*int64(K)*4+elem*4+16*h, 32))
			}
			return
		}
		t.span(arg["x"], false, row*int64(K)*2+elem*2, 32*16)
	}
	for blk := range blocks {
		if g.Weight == WeightNVFP4 {
			// gs = w_gs[0], one sector for each warp of the block.
			for range W {
				t.access(arg["w_gs"], false, 4, []int64{0})
			}
		}
		for s := range steps {
			for r := range R {
				n := int64(wrow(blk, r))
				switch g.Weight {
				case WeightBF16:
					t.span(arg["w"], false, (n*int64(K)+int64(s)*256)*2, 512)
				case WeightBF16HiLo:
					t.span(arg["w_hi"], false, (n*int64(K)+int64(s)*256)*2, 512)
					t.span(arg["w_lo"], false, (n*int64(K)+int64(s)*256)*2, 512)
				case WeightNVFP4:
					t.span(arg["w"], false, n*int64(K/2)+int64(s)*512, 512)
					t.span(arg["w_sf"], false, n*int64(K/16)+int64(s)*64, 64)
				}
			}
			for mm := range m {
				row := int64(r0 + mm)
				if g.Weight == WeightNVFP4 {
					// Four 16-byte loads per lane, 64 bytes apart.
					for c := range int64(4) {
						base := int64(s)*1024 + c*8
						if g.X == F32 {
							for h := range int64(2) {
								t.access(arg["x"], false, 16, lanes(row*int64(K)*4+base*4+16*h, 128))
							}
						} else {
							t.access(arg["x"], false, 16, lanes(row*int64(K)*2+base*2, 64))
						}
					}
					continue
				}
				xload(row, int64(s)*256)
			}
		}
		// Epilogue: thread t < R·M (R/2·M with GLU) owns column
		// n0 + t/M of row t%M; it reads each extra and writes out.
		cols, owners, n0 := N, R*m, blk*R
		if g.GLU {
			cols, owners, n0 = N/2, R/2*m, blk*(R/2)
		}
		for w := 0; w*32 < owners; w++ {
			var outOff []int64
			extra := make([][]int64, len(g.Extras))
			for l := w * 32; l < min(owners, w*32+32); l++ {
				n, row := int64(n0+l/m), int64(r0+l%m)
				outOff = append(outOff, (row*int64(cols)+n)*int64(g.Out.Bits()/8))
				for i, e := range g.Extras {
					idx := row*int64(cols) + n
					switch e.Broadcast {
					case PerCol:
						idx = n
					case PerRow:
						idx = row
					}
					extra[i] = append(extra[i], idx*int64(e.DType.Bits()/8))
				}
			}
			for i, e := range g.Extras {
				t.access(arg[e.Name], false, e.DType.Bits()/8, sortedUnique(extra[i]))
			}
			t.access(arg["out"], true, g.Out.Bits()/8, sortedUnique(outOff))
		}
	}
	// FLOPs: each weight value meets each x row in one FMA (two FLOPs);
	// NVFP4 adds two FMAs of block scales per 32 values. Each of a
	// block's R·M accumulators is summed across its warp in five
	// shuffle-adds on all 32·Warps threads, then across warps in Warps
	// adds; NVFP4 multiplies by the global scale. The epilogue runs once
	// per output.
	planes := 1
	if g.Weight == WeightBF16HiLo {
		planes = 2
	}
	main := float64(2 * planes * N * K * m)
	if g.Weight == WeightNVFP4 {
		main = float64(N*m*(K/32)) * (64 + 4)
	}
	red := float64(blocks) * float64(R*m) * (5*32*float64(W) + float64(W))
	if g.Weight == WeightNVFP4 {
		red += float64(N * m)
	}
	outs := N * m
	if g.GLU {
		outs = N / 2 * m
	}
	epi := float64(outs * lambdaFLOPs(g.Epilogue))
	return main + red + epi, "skinny gemm: weights streamed once, x reread by each of its column blocks, ScalarFLOPs the FMAs, reductions and epilogue the source runs", nil
}

// sortedUnique sorts off and removes repeats.
func sortedUnique(off []int64) []int64 {
	slices.Sort(off)
	return slices.Compact(off)
}

// accessWidths returns the bytes of each load or store eg_load<vec> and
// eg_store<vec> issue for vec elements of d, in order.
func accessWidths(d DType, vec int, store bool) []int {
	eb := d.Bits() / 8
	w := 0
	switch {
	case d == F32 && vec%4 == 0, d == BF16 && vec%8 == 0:
		w = 16
	case d == F32, d == BF16 && vec%4 == 0, d == E4M3 && store && vec%8 == 0:
		w = 8
	case d == BF16, d == E4M3 && vec%4 == 0:
		w = 4
	default:
		w = 2
	}
	ws := make([]int, vec*eb/w)
	for i := range ws {
		ws[i] = w
	}
	return ws
}

// rowTraffic records the global accesses of k's row kernel launch over
// rows [r0, r0+rows) and returns its FLOPs.
func (k PlanKernel) rowTraffic(t *traffic, r0, rows int) (float64, string, error) {
	rk := *k.Row
	switch {
	case rk.Cluster:
		return 0, "", fmt.Errorf("work of a cluster row kernel is not derived: %w", ErrNotDescribed)
	case rk.Slots > 0:
		return 0, "", fmt.Errorf("work of a row kernel with slots is not derived: %w", ErrNotDescribed)
	case rows < 1:
		return 0, "", fmt.Errorf("%d rows", rows)
	}
	syms, err := rk.check()
	if err != nil {
		return 0, "", err
	}
	for _, o := range rk.Outputs {
		if o.Index != "" {
			return 0, "", fmt.Errorf("work of a row kernel with an indexed output is not derived: its stores depend on the index values: %w", ErrNotDescribed)
		}
	}
	params := rk.params()[1:]
	if len(params) != len(k.Args) {
		return 0, "", fmt.Errorf("%d args for %d parameters", len(k.Args), len(params))
	}
	arg := make(map[string]string, len(params))
	for i, p := range params {
		arg[paramName(p)] = k.Args[i]
	}
	threads, per, vec := rk.geometry()
	warps := max(threads/32, 1)
	// A thread's element j is column EG_COL(j) = (j/VEC)·THREADS·VEC +
	// lane·VEC + j%VEC: chunk j/VEC of a warp is 32·VEC contiguous
	// columns starting at (j/VEC)·THREADS·VEC + 32·VEC·warp.
	vector := func(buf string, store bool, d DType, base int64, width int) {
		eb := int64(d.Bits() / 8)
		widths := accessWidths(d, vec, store)
		for c := 0; c < per/vec; c++ {
			for w := range warps {
				col := int64(c*threads*vec + 32*vec*w)
				var off []int64
				for l := range int64(32) {
					if col+l*int64(vec) < int64(width) {
						off = append(off, (base+col+l*int64(vec))*eb)
					}
				}
				at := 0
				for _, aw := range widths {
					o := make([]int64, len(off))
					for i := range off {
						o[i] = off[i] + int64(at)
					}
					t.access(buf, store, aw, o)
					at += aw
				}
			}
		}
	}
	scalar := func(buf string, store bool, d DType, idx int64, n int) {
		for range n {
			t.access(buf, store, d.Bits()/8, []int64{idx * int64(d.Bits()/8)})
		}
	}
	for r := r0; r < r0+rows; r++ {
		rowBase := func(x RowTensor) int64 {
			gs, rs := x.strides(rk.D)
			return int64(x.Offset + r/x.group()*gs + r%x.group()*rs)
		}
		for _, in := range rk.Inputs {
			buf := arg[in.buffer()]
			switch in.Kind {
			case RowData:
				width := rk.D
				if in.Padded > 0 {
					width = in.Padded
				}
				vector(buf, false, in.DType, rowBase(in), width)
			case ColVector:
				vector(buf, false, in.DType, int64(in.Offset), rk.D)
			case RowScalar:
				scalar(buf, false, in.DType, int64(in.Offset+r/in.group()), warps)
			case Scalar:
				scalar(buf, false, in.DType, int64(in.Offset), warps)
			}
		}
		for _, o := range rk.Outputs {
			if o.Kind == RowScalar {
				scalar(arg[o.Name], true, o.DType, int64(o.Offset+r), 1)
				continue
			}
			vector(arg[o.Name], true, o.DType, rowBase(o), rk.D)
		}
	}
	// FLOPs per row: a vector value's body on each of D columns; a
	// scalar's on each of the row's threads; a sum's body and add on each
	// column, five shuffle-adds on each thread, and five more on each
	// thread of a block-wide combine; a max's body on each column.
	var f float64
	for _, v := range rk.Values {
		body := float64(lambdaFLOPs(v.Body))
		switch {
		case v.Reduce == "sum":
			f += (body + 1) * float64(rk.D)
			f += 5 * float64(threads)
			if threads > 32 {
				f += 5 * float64(threads)
			}
		case v.Reduce == "max":
			f += body * float64(rk.D)
		case syms[v.Name].vector:
			f += body * float64(rk.D)
		default:
			f += body * float64(threads)
		}
	}
	return f * float64(rows), "row kernel: each row's tensors read and written once, column vectors and scalars reread for every row, ScalarFLOPs the arithmetic of its values", nil
}
