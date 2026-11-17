package rank

import (
	"errors"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/ir/lower"
)

func describeRMSNorm(name string, d int, out lower.DType) *lower.RowKernel {
	return &lower.RowKernel{
		Name:   name,
		D:      d,
		Inputs: []lower.RowTensor{{Name: "x", DType: lower.F32, Kind: lower.RowData}, {Name: "w", DType: lower.F32, Kind: lower.ColVector}},
		Values: []lower.RowValue{
			{Name: "sq", Body: lower.MustLambda("(mul $0 $0)"), Args: []string{"x"}},
			{Name: "ss", Reduce: "sum", Body: lower.MustLambda("$0"), Args: []string{"sq"}},
			{Name: "y", Body: lower.MustLambda("(mul (mul $0 (rsqrt (add (div $1 4096) 1e-05))) $2)"), Args: []string{"x", "ss", "w"}},
		},
		Outputs: []lower.RowTensor{{Name: "out", DType: out, Kind: lower.RowData, Value: "y"}},
	}
}

// TestWorkSkinnyGEMM checks a skinny gemm's work against counts worked out
// by hand from its source: each block of R weight rows streams its rows of
// W once, 512 bytes per warp step, and reads its M rows of x for every
// step, 16 sectors per row per BF16 step; the epilogue threads t < R·M
// read and write column n0 + t/M of row t%M.
func TestWorkSkinnyGEMM(t *testing.T) {
	type counts struct{ loads, stores, distinct int64 }
	bf16 := lower.SkinnyGEMM{Name: "g", N: 64, K: 256, MaxM: 4, Weight: lower.WeightBF16, Out: lower.F32}
	f32x := bf16
	f32x.X = lower.F32
	r4 := lower.SkinnyGEMM{Name: "g", N: 4096, K: 512, MaxM: 4, Weight: lower.WeightBF16, Out: lower.F32, SMs: 48}
	fp4 := lower.SkinnyGEMM{Name: "g", N: 64, K: 2048, MaxM: 2, Weight: lower.WeightNVFP4, Out: lower.BF16}
	hilo := bf16
	hilo.Weight = lower.WeightBF16HiLo
	full := bf16
	full.Epilogue, full.Extras = lower.MustLambda("(add $0 $1)"), []lower.Operand{{Name: "res", DType: lower.F32, Broadcast: lower.Full}}
	glu := lower.SkinnyGEMM{Name: "g", N: 128, K: 256, MaxM: 4, Weight: lower.WeightBF16, Out: lower.BF16, GLU: true, Epilogue: lower.MustLambda("(mul (silu $0) $1)")}
	tests := []struct {
		name  string
		g     lower.SkinnyGEMM
		m     int
		args  []string
		want  counts
		flops float64
	}{
		// 64 blocks of one row: W 64·256·2/32 = 1024 sectors, x
		// 64·3·256·2/32 = 3072; one sector of out per row per block.
		// FLOPs: 2·64·256·3 FMA, and per block 3 accumulators of five
		// shuffle-adds on 256 threads and 8 cross-warp adds.
		{"bf16", bf16, 3, []string{"x", "w", "out"}, counts{4096, 192, 1024 + 48 + 24}, 2*64*256*3 + 64*3*(5*256+8)},
		// An F32 x is two 16-byte loads per lane 32 bytes apart: twice
		// the sectors of x, with the same distinct ones.
		{"f32 x", f32x, 3, []string{"x", "w", "out"}, counts{1024 + 2*64*3*256*4/32, 192, 1024 + 96 + 24}, 2*64*256*3 + 64*3*(5*256+8)},
		// 1024 blocks of 4 rows: 16 owners write 4 floats of each of
		// 4 rows, one sector per row.
		{"four rows per block", r4, 4, []string{"x", "w", "out"},
			counts{4096*512*2/32 + 1024*4*512*2/32, 1024 * 4, 4096*512*2/32 + 4*512*2/32 + 4*4096*4/32}, 2*4096*512*4 + 1024*16*(5*256+8)},
		{"bf16 hi lo", hilo, 3, []string{"x", "w_hi", "w_lo", "out"}, counts{2048 + 3072, 192, 2048 + 48 + 24}, 2*2*64*256*3 + 64*3*(5*256+8)},
		// NVFP4: codes 64·1024 bytes and scales 64·128, one sector of
		// w_gs per warp, and x as four 16-byte loads 64 bytes apart: 128
		// sectors per row per 1024-value step, 2 steps.
		{"nvfp4", fp4, 2, []string{"x", "w", "w_sf", "w_gs", "out"},
			counts{64*1024/32 + 64*128/32 + 64*8 + 64*2*2*128, 64 * 2, 64*1024/32 + 64*128/32 + 1 + 2*2048*2/32 + 2*64*2/32},
			64*2*(2048/32)*68 + 64*2*(5*256+8) + 64*2},
		// A Full residual of F32 is read where out is written.
		{"full extra", full, 3, []string{"x", "w", "res", "out"}, counts{4096 + 192, 192, 1024 + 48 + 24 + 24}, 2*64*256*3 + 64*3*(5*256+8) + 64*3},
		// GLU: 64 blocks of a row from each half; 4 owners write a BF16
		// column of each of 4 rows. silu is two FLOPs, the mul a third.
		{"glu", glu, 4, []string{"x", "w", "out"}, counts{128*256*2/32 + 64*4*256*2/32, 64 * 4, 128*256*2/32 + 4*256*2/32 + 4*64*2/32},
			2*128*256*4 + 64*2*4*(5*256+8) + 64*4*3},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			k := lower.PlanKernel{GEMM: &tt.g, M: tt.m, Args: tt.args}
			w, err := PlanKernelWork(k)
			if err != nil {
				t.Fatal(err)
			}
			got := counts{w.ReadBytes / 32, w.WriteBytes / 32, w.WorkingSetBytes / 32}
			if got != tt.want {
				t.Errorf("sectors (loads, stores, distinct) = %v, want %v", got, tt.want)
			}
			if w.ScalarFLOPs != tt.flops || w.TensorFLOPs != 0 {
				t.Errorf("FLOPs = %g scalar, %g tensor; want %g scalar", w.ScalarFLOPs, w.TensorFLOPs, tt.flops)
			}
			if w.Access != "" || w.Derivation == "" {
				t.Errorf("access %q, derivation %q: want no access pattern and a derivation", w.Access, w.Derivation)
			}
		})
	}
}

// TestWorkRow checks a row kernel's work against counts worked out by
// hand: each row's data is read and written once in contiguous chunks,
// a column vector is read again for every row, and a row or tensor scalar
// costs one sector for each warp of the row.
func TestWorkRow(t *testing.T) {
	type counts struct{ loads, stores, distinct int64 }
	// D=256 BF16 rows: a warp per row, 8 BF16 values a lane, one
	// 16-byte load: 16 sectors a row.
	gate := &lower.RowKernel{
		Name: "gate",
		D:    256,
		Inputs: []lower.RowTensor{{Name: "x", DType: lower.BF16, Kind: lower.RowData}, {Name: "gt", DType: lower.F32, Kind: lower.RowScalar},
			{Name: "s", DType: lower.F32, Kind: lower.Scalar}},
		Values:  []lower.RowValue{{Name: "y", Body: lower.MustLambda("(mul (mul $0 $1) $2)"), Args: []string{"x", "gt", "s"}}},
		Outputs: []lower.RowTensor{{Name: "out", DType: lower.BF16, Kind: lower.RowData, Value: "y"}},
	}
	padded := &lower.RowKernel{
		Name:    "pad",
		D:       256,
		Inputs:  []lower.RowTensor{{Name: "x", DType: lower.BF16, Kind: lower.RowData, Padded: 128}},
		Values:  []lower.RowValue{{Name: "y", Body: lower.MustLambda("(add $0 1)"), Args: []string{"x"}}},
		Outputs: []lower.RowTensor{{Name: "out", DType: lower.BF16, Kind: lower.RowData, Value: "y"}},
	}
	scale := &lower.RowKernel{
		Name:   "amax",
		D:      256,
		Inputs: []lower.RowTensor{{Name: "x", DType: lower.F32, Kind: lower.RowData}},
		Values: []lower.RowValue{
			{Name: "a", Reduce: "max", Body: lower.MustLambda("(abs $0)"), Args: []string{"x"}},
			{Name: "y", Body: lower.MustLambda("(div $0 $1)"), Args: []string{"x", "a"}},
		},
		Outputs: []lower.RowTensor{{Name: "out", DType: lower.BF16, Kind: lower.RowData, Value: "y"}, {Name: "amax", DType: lower.F32, Kind: lower.RowScalar, Value: "a"}},
	}
	tests := []struct {
		name  string
		k     *lower.RowKernel
		rows  int
		args  []string
		want  counts
		flops float64
	}{
		// 256 threads a row, 16 F32 values each in 16-byte loads: x and w
		// are 512 sectors a row, w the same 512 every row; out is BF16
		// stored 4 values (8 bytes) a lane, 256 sectors a row. FLOPs a
		// row: sq on 4096 columns, the sum's add on 4096 and 2·5·256
		// shuffle-adds, y's four on 4096.
		{"rms norm", describeRMSNorm("norm", 4096, lower.BF16), 4, []string{"x", "w", "out"},
			counts{4 * (512 + 512), 4 * 256, 4*512 + 512 + 4*256}, 4 * (4096 + 4096 + 2*5*256 + 4*4096)},
		// A warp a row: x and out 16 sectors a row, gt and s one each.
		{"gate", gate, 10, []string{"x", "gt", "s", "out"},
			counts{10 * (16 + 1 + 1), 10 * 16, 10*16 + 2 + 1 + 10*16}, 10 * 2 * 256},
		// Lanes whose chunk starts past the 128 valid columns load
		// nothing: 8 sectors a row read, 16 written.
		{"padded", padded, 3, []string{"x", "out"}, counts{3 * 8, 3 * 16, 3*8 + 3*16}, 3 * 256},
		// The row scalar output is one F32 store a row, by lane 0.
		{"row scalar out", scale, 9, []string{"x", "out", "amax"},
			counts{9 * 32, 9 * (16 + 1), 9*32 + 9*16 + 2}, 9 * 256},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			k := lower.PlanKernel{Row: tt.k, Rows: tt.rows, Args: tt.args}
			w, err := PlanKernelWork(k)
			if err != nil {
				t.Fatal(err)
			}
			got := counts{w.ReadBytes / 32, w.WriteBytes / 32, w.WorkingSetBytes / 32}
			if got != tt.want {
				t.Errorf("sectors (loads, stores, distinct) = %v, want %v", got, tt.want)
			}
			if w.ScalarFLOPs != tt.flops {
				t.Errorf("FLOPs = %g, want %g", w.ScalarFLOPs, tt.flops)
			}
		})
	}
}

// TestWorkNotDerived checks that a step whose work is not derived here is
// refused by name.
func TestWorkNotDerived(t *testing.T) {
	cluster := *describeRMSNorm("cnorm", 4096, lower.BF16)
	cluster.Cluster = true
	tests := []struct {
		name, want string
		k          lower.PlanKernel
	}{
		{"split-K gemm", "split-K skinny gemm", lower.PlanKernel{GEMM: &lower.SkinnyGEMM{Name: "g", N: 64, K: 512, MaxM: 4, Weight: lower.WeightBF16, Out: lower.F32, SplitK: 2}, M: 2, Args: []string{"x", "w", "out", "ws"}}},
		{"reducing gemm", "red.add store", lower.PlanKernel{GEMM: &lower.SkinnyGEMM{Name: "g", N: 64, K: 256, MaxM: 4, Weight: lower.WeightBF16, Out: lower.F32, Store: lower.StoreReduceAdd}, M: 2, Args: []string{"x", "w", "out"}}},
		{"cluster row", "cluster row kernel", lower.PlanKernel{Row: &cluster, Rows: 4, Args: []string{"x", "w", "out"}}},
		{"top-k", "row topk kernel is not derived", lower.PlanKernel{TopK: &lower.RowTopK{Name: "top", D: 4096, K: 8, X: lower.BF16}, Rows: 64}},
		{"attention", "paged attention kernel is not derived", lower.PlanKernel{Attention: &lower.PagedAttention{Name: "attn", Hq: 32, Hkv: 8, QLen: 1, Page: 16, Q: lower.BF16, Out: lower.F32, Chunk: 64}, Batch: 2, MaxKeys: 1024}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			_, err := PlanKernelWork(tt.k)
			if !errors.Is(err, lower.ErrNotDescribed) || !strings.Contains(err.Error(), tt.want) {
				t.Errorf("Work: %v, want ErrNotDescribed naming %q", err, tt.want)
			}
		})
	}
}

// TestDescribeStaged checks the launches of a staged plan: a staged step
// is one microbatch's launch, its work every microbatch's, so a weight
// read once per microbatch counts that many times in its bytes and once in
// its working set; resources come from the map by entry name.
func TestDescribeStaged(t *testing.T) {
	p := &lower.Plan{
		Name: "block",
		Kernels: []lower.PlanKernel{
			{Row: describeRMSNorm("norm", 4096, lower.BF16), Rows: 4, Args: []string{"x", "w", "xn"}},
			{GEMM: &lower.SkinnyGEMM{Name: "proj", N: 64, K: 4096, MaxM: 4, Weight: lower.WeightBF16, Out: lower.F32}, M: 4, Args: []string{"xn", "wp", "y"}},
		},
	}
	res := map[string]lower.Resources{
		"norm":    {Registers: 32, StaticShared: 1024 + 32, FrameBytes: 0, CodeBytes: 768},
		"proj<2>": {Registers: 40, StaticShared: 1024 + 1024, FrameBytes: 0, CodeBytes: 2048},
		"proj<4>": {Registers: 48, StaticShared: 1024 + 2048, FrameBytes: 0, CodeBytes: 3072},
	}
	whole, err := DescribePlan(p, lower.Staging{}, res)
	if err != nil {
		t.Fatal(err)
	}
	s := lower.Staging{Segments: []lower.Segment{{Steps: []int{0}, Groups: 1}, {Steps: []int{1}, Groups: 1}}, Microbatches: 2}
	staged, err := DescribePlan(p, s, res)
	if err != nil {
		t.Fatal(err)
	}
	if g := staged[1]; g.Kernel != "proj<2>" || *g.Registers != 40 || *g.StaticShared != 2048 || g.Grid != [3]uint32{64, 1, 1} {
		t.Errorf("staged gemm launch %s grid %v registers %d shared %d, want proj<2> on 64 blocks with 40 and 2048", g.Kernel, g.Grid, *g.Registers, *g.StaticShared)
	}
	if g := whole[1]; g.Kernel != "proj<4>" || *g.Registers != 48 {
		t.Errorf("unstaged gemm launch %s registers %d, want proj<4> with 48", g.Kernel, *g.Registers)
	}
	for _, l := range append(whole, staged...) {
		if l.Count != 0 || l.SMs != 0 || l.Overlap != "" || l.Follows != "" || l.Work == nil {
			t.Errorf("%s: count %d SMs %d overlap %q follows %q work %v: want those left to the caller, work set", l.Kernel, l.Count, l.SMs, l.Overlap, l.Follows, l.Work)
		}
	}
	// W is 64·4096·2 bytes, read by each microbatch's launch.
	const wBytes = 64 * 4096 * 2
	ws, wu := staged[1].Work, whole[1].Work
	if ws.ReadBytes-wu.ReadBytes != wBytes {
		t.Errorf("staged gemm reads %d bytes, unstaged %d: want W's %d more", ws.ReadBytes, wu.ReadBytes, wBytes)
	}
	if ws.WorkingSetBytes != wu.WorkingSetBytes || ws.WriteBytes != wu.WriteBytes {
		t.Errorf("staged gemm working set %d writes %d, unstaged %d and %d: want them equal", ws.WorkingSetBytes, ws.WriteBytes, wu.WorkingSetBytes, wu.WriteBytes)
	}
	// The norm reads w once per row whatever the microbatches.
	if a, b := *staged[0].Work, *whole[0].Work; a.ReadBytes != b.ReadBytes || a.WriteBytes != b.WriteBytes || a.WorkingSetBytes != b.WorkingSetBytes || a.ScalarFLOPs != b.ScalarFLOPs {
		t.Errorf("staged norm work %+v, unstaged %+v: want equal but for the derivation", a, b)
	}

	delete(res, "proj<2>")
	if _, err := DescribePlan(p, s, res); !errors.Is(err, lower.ErrNotDescribed) || !strings.Contains(err.Error(), "entry proj<2> is not in the cubin") {
		t.Errorf("DescribePlan without proj<2>: %v, want ErrNotDescribed naming it", err)
	}
}
