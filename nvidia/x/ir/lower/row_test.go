package lower

import (
	"fmt"
	"math"
	"math/rand/v2"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/ir/egraph"
	"github.com/tmc/lib/nvidia/x/obs/diag"
)

const (
	moe8Theta    = 500000.0
	moe8QKFactor = 5.4730064863875
)

// moe8QKV is the attention boundary before FA3 for one batch of tokens
// (moe8_attention_decode/reference.py:301-313, FP8 query path): per-head
// RMSNorm of q and k, interleaved RoPE, q rounded to E4M3 before the
// qk_scale_factor, k and v divided by their scales and stored as E4M3 at
// cache_loc[t] in a [rows, 2, 64] cache.
func moe8QKV() []RowKernel {
	norm := []RowValue{
		{Name: "ss", Reduce: "sum", Body: MustLambda("(mul $0 $0)"), Args: []string{"x"}},
		{Name: "n", Body: MustLambda("(mul $0 (rsqrt (add (div $1 64) 1e-5)))"), Args: []string{"x", "ss"}},
		{Name: "ang", Body: MustLambda("(mul $0 $1)"), Args: []string{"pos", "inv_freq"}},
		{Name: "rot", Body: MustLambda("(add (mul $0 (cos $1)) (mul (mul $2 $3) (sin $1)))"), Args: []string{"n", "ang", "sgn", "~n"}},
	}
	x := func(offset, heads int) RowTensor {
		return RowTensor{Name: "x", DType: BF16, Kind: RowData, Offset: offset, Group: heads, GroupStride: 2304, RowStride: 64}
	}
	pos := func(heads int) RowTensor { return RowTensor{Name: "pos", DType: I64, Kind: RowScalar, Group: heads} }
	freq := RowTensor{Name: "inv_freq", DType: F32, Kind: ColVector}
	cache := func(name, value string) RowTensor {
		return RowTensor{Name: name, DType: E4M3, Kind: RowData, Value: value, Group: 2, GroupStride: 128, RowStride: 64, Index: "loc", IndexDType: I64}
	}
	q := RowKernel{Name: "q_norm_rope", D: 64,
		Inputs:  []RowTensor{x(0, 16), pos(16), freq},
		Values:  norm,
		Outputs: []RowTensor{{Name: "q8", DType: E4M3, Kind: RowData, Value: "rot", Group: 16, RowStride: 64}},
	}
	k := RowKernel{Name: "k_norm_rope_store", D: 64,
		Inputs: []RowTensor{x(1024, 2), pos(2), freq, {Name: "k_scale", DType: F32, Kind: Scalar}},
		Values: append(append([]RowValue(nil), norm...),
			RowValue{Name: "ks", Body: MustLambda("(div $0 $1)"), Args: []string{"rot", "k_scale"}}),
		Outputs: []RowTensor{cache("k_cache", "ks")},
	}
	v := RowKernel{Name: "v_store", D: 64,
		Inputs:  []RowTensor{x(1152, 2), {Name: "v_scale", DType: F32, Kind: Scalar}},
		Values:  []RowValue{{Name: "vs", Body: MustLambda("(div $0 $1)"), Args: []string{"x", "v_scale"}}},
		Outputs: []RowTensor{cache("v_cache", "vs")},
	}
	return []RowKernel{q, k, v}
}

// moe8Residual is FusedPostNormResidualPreNorm (moe8_decode_layer/reference.py:
// 339-344 and 453-454): stream1 = alpha·stream + beta·rms(a, 1e-8),
// h = rms(stream1, 1e-5)·(1 + pre_ffn_norm).
func moe8Residual() RowKernel {
	return RowKernel{Name: "residual_prenorm", D: 8192,
		Inputs: []RowTensor{
			{Name: "resid", DType: F32, Kind: RowData},
			{Name: "a", DType: BF16, Kind: RowData},
			{Name: "gate", DType: BF16, Kind: ColVector},
			{Name: "pre", DType: BF16, Kind: ColVector},
		},
		Values: []RowValue{
			{Name: "asq", Reduce: "sum", Body: MustLambda("(mul $0 $0)"), Args: []string{"a"}},
			{Name: "s1", Body: MustLambda(`(add
				(mul (sqrt (max (mul (sigmoid (neg (div $2 0.3))) (add 1 (sigmoid (div $2 0.3)))) 0.001)) $0)
				(mul (sigmoid (div $2 0.3)) (mul $1 (rsqrt (add (div $3 8192) 1e-8)))))`),
				Args: []string{"resid", "a", "gate", "asq"}},
			{Name: "s1sq", Reduce: "sum", Body: MustLambda("(mul $0 $0)"), Args: []string{"s1"}},
			{Name: "h", Body: MustLambda("(mul (mul $0 (rsqrt (add (div $1 8192) 1e-5))) (add 1 $2))"), Args: []string{"s1", "s1sq", "pre"}},
		},
		Outputs: []RowTensor{
			{Name: "stream1", DType: F32, Kind: RowData, Value: "s1"},
			{Name: "hidden", DType: BF16, Kind: RowData, Value: "h"},
		},
	}
}

// moe8Gate is rms_norm_gate (moe8_attention_decode/reference.py:336):
// rms(o per head, 1e-5) · sigmoid(gate), gate at column 1280 of the fused row.
func moe8Gate() RowKernel {
	return RowKernel{Name: "rms_norm_gate", D: 64,
		Inputs: []RowTensor{
			{Name: "o", DType: F32, Kind: RowData},
			{Name: "qkv", DType: BF16, Kind: RowData, Offset: 1280, Group: 16, GroupStride: 2304, RowStride: 64},
		},
		Values: []RowValue{
			{Name: "ss", Reduce: "sum", Body: MustLambda("(mul $0 $0)"), Args: []string{"o"}},
			{Name: "y", Body: MustLambda("(mul (mul $0 (rsqrt (add (div $1 64) 1e-5))) (sigmoid $2))"), Args: []string{"o", "ss", "qkv"}},
		},
		Outputs: []RowTensor{{Name: "out", DType: BF16, Kind: RowData, Value: "y"}},
	}
}

func invFreq() []float32 {
	f := make([]float32, 64)
	for i := 0; i < 32; i++ {
		v := float32(1 / math.Pow(moe8Theta, float64(2*i)/64))
		f[2*i], f[2*i+1] = v, v
	}
	return f
}

// typed holds one test buffer in its storage type and as values.
type typed struct {
	dtype DType
	vals  []float64
}

func (b typed) bytes() []byte {
	switch b.dtype {
	case BF16:
		v := make([]uint16, len(b.vals))
		for i, f := range b.vals {
			v[i] = cuda.BF16bits(float32(f))
		}
		return u16Bytes(v)
	case E4M3:
		v := make([]byte, len(b.vals))
		for i, f := range b.vals {
			v[i] = cuda.E4M3bits(float32(f))
		}
		return v
	case U8:
		v := make([]byte, len(b.vals))
		for i, f := range b.vals {
			v[i] = byte(f)
		}
		return v
	case I64:
		v := make([]int64, len(b.vals))
		for i, f := range b.vals {
			v[i] = int64(f)
		}
		return i64Bytes(v)
	case I32:
		v := make([]int32, len(b.vals))
		for i, f := range b.vals {
			v[i] = int32(f)
		}
		return i32Bytes(v)
	}
	v := make([]float32, len(b.vals))
	for i, f := range b.vals {
		v[i] = float32(f)
	}
	return f32Bytes(v)
}

func decode(d DType, raw []byte) []float64 {
	var out []float64
	switch d {
	case BF16:
		for _, b := range bytesU16(raw) {
			out = append(out, float64(cuda.BF16frombits(b)))
		}
	case E4M3:
		for _, b := range raw {
			out = append(out, float64(cuda.E4M3frombits(b)))
		}
	default:
		for _, f := range bytesF32(raw) {
			out = append(out, float64(f))
		}
	}
	return out
}

// runRowKernel runs k emulated and by Reference on the same buffers and
// returns both versions of every output.
func runRowKernel(t *testing.T, k RowKernel, rows int, bufs map[string]typed) (got, want map[string][]float64) {
	t.Helper()
	src, err := k.CUDA()
	if err != nil {
		t.Fatal(err)
	}
	ref := make(map[string][]float64)
	for name, b := range bufs {
		v := make([]float64, len(b.vals))
		for i, f := range b.vals {
			v[i] = float64(b.dtype.Round(float32(f)))
		}
		ref[name] = v
	}
	if err := k.Reference(rows, ref); err != nil {
		t.Fatal(err)
	}
	var eb []emuBuf
	var names []string
	for _, p := range k.params()[1:] {
		f := strings.Fields(p)
		name := f[len(f)-1]
		names = append(names, name)
		b := bufs[name]
		eb = append(eb, emuBuf{name, b.dtype.cType(), b.bytes()})
	}
	grid, block := k.Grid(rows)
	launch := fmt.Sprintf("eg_emu_launch(dim3(%d), dim3(%d), 0, %s, %d, %s)", grid[0], block[0], k.Name, rows, strings.Join(names, ", "))
	res := runEmu(t, src, launch, eb...)
	got, want = make(map[string][]float64), make(map[string][]float64)
	for _, o := range k.Outputs {
		got[o.Name] = decode(o.DType, res[o.Name])
		want[o.Name] = ref[o.Name]
	}
	return got, want
}

func randVals(r *rand.Rand, n int, scale float64) []float64 {
	v := make([]float64, n)
	for i := range v {
		v[i] = r.NormFloat64() * scale
	}
	return v
}

// agree checks got against want: BF16 and E4M3 outputs may differ by one
// rounding step where FP32 evaluation orders differ.
func agree(t *testing.T, name string, d DType, got, want []float64) {
	t.Helper()
	rel := map[DType]float64{F32: 1e-4, BF16: 1.0 / 64, E4M3: 1.0 / 4}[d]
	bad := 0
	for i := range want {
		if diff := math.Abs(got[i] - want[i]); diff > rel*math.Abs(want[i])+1e-6 || math.IsNaN(got[i]) {
			if bad < 3 {
				t.Errorf("%s[%d] = %g, want %g", name, i, got[i], want[i])
			}
			bad++
		}
	}
	if bad > 0 {
		t.Errorf("%s: %d of %d values differ", name, bad, len(want))
	}
}

func TestRowKernelMoe8QKV(t *testing.T) {
	const tokens = 3
	r := rand.New(rand.NewPCG(3, 4))
	freq := invFreq()
	f64 := func(v []float32) []float64 {
		out := make([]float64, len(v))
		for i, f := range v {
			out[i] = float64(f)
		}
		return out
	}
	qkv := randVals(r, tokens*2304, 2)
	pos := []float64{5, 130000, 2047}
	loc := []float64{7, -1, 2} // token 1 has no cache slot
	bufs := map[string]typed{
		"x": {BF16, qkv}, "pos": {I64, pos}, "inv_freq": {F32, f64(freq)},
		"q8":      {E4M3, make([]float64, tokens*16*64)},
		"k_cache": {E4M3, make([]float64, 8*128)}, "v_cache": {E4M3, make([]float64, 8*128)},
		"loc": {I64, loc}, "k_scale": {F32, []float64{0.5}}, "v_scale": {F32, []float64{1.0 / 64}},
	}
	for _, k := range moe8QKV() {
		rows := tokens * 16
		if k.Name != "q_norm_rope" {
			rows = tokens * 2
		}
		got, want := runRowKernel(t, k, rows, bufs)
		for _, o := range k.Outputs {
			agree(t, k.Name+"."+o.Name, o.DType, got[o.Name], want[o.Name])
		}
	}
	// The spec matches reference.py, computed directly: q head 3 of token 1.
	got, _ := runRowKernel(t, moe8QKV()[0], tokens*16, bufs)
	row := make([]float64, 64)
	var ss float64
	for c := range row {
		row[c] = float64(BF16.Round(float32(qkv[2304+3*64+c])))
		ss += row[c] * row[c]
	}
	inv := 1 / math.Sqrt(ss/64+1e-5)
	for i := 0; i < 32; i++ {
		ang := float64(float32(pos[1]) * freq[2*i])
		e, o := row[2*i]*inv, row[2*i+1]*inv
		want := []float64{e*math.Cos(ang) - o*math.Sin(ang), e*math.Sin(ang) + o*math.Cos(ang)}
		for j, w := range want {
			g := got["q8"][(1*16+3)*64+2*i+j]
			if math.Abs(g-w) > math.Abs(w)/8+1.0/512 {
				t.Errorf("q8[t1,h3,%d] = %g, direct reference %g", 2*i+j, g, w)
			}
		}
	}
}

func TestRowKernelMoe8Residual(t *testing.T) {
	const tokens = 2
	r := rand.New(rand.NewPCG(5, 6))
	k := moe8Residual()
	bufs := map[string]typed{
		"resid": {F32, randVals(r, tokens*8192, 1)}, "a": {BF16, randVals(r, tokens*8192, 3)},
		"gate": {BF16, randVals(r, 8192, 0.3)}, "pre": {BF16, randVals(r, 8192, 0.1)},
		"stream1": {F32, make([]float64, tokens*8192)}, "hidden": {BF16, make([]float64, tokens*8192)},
	}
	got, want := runRowKernel(t, k, tokens, bufs)
	for _, o := range k.Outputs {
		agree(t, o.Name, o.DType, got[o.Name], want[o.Name])
	}
	// Direct formula for one element.
	const tok, c = 1, 4321
	at := func(name string, i int) float64 { return float64(bufs[name].dtype.Round(float32(bufs[name].vals[i]))) }
	var asq float64
	for i := 0; i < 8192; i++ {
		asq += at("a", tok*8192+i) * at("a", tok*8192+i)
	}
	w := at("gate", c) / 0.3
	beta := 1 / (1 + math.Exp(-w))
	alpha := math.Sqrt(math.Max(1/(1+math.Exp(w))*(1+beta), 1e-3))
	s1 := alpha*at("resid", tok*8192+c) + beta*at("a", tok*8192+c)/math.Sqrt(asq/8192+1e-8)
	if g := got["stream1"][tok*8192+c]; math.Abs(g-s1) > 1e-4*math.Abs(s1) {
		t.Errorf("stream1[%d,%d] = %g, direct reference %g", tok, c, g, s1)
	}
}

func TestRowKernelMoe8Gate(t *testing.T) {
	const tokens = 2
	r := rand.New(rand.NewPCG(7, 8))
	k := moe8Gate()
	bufs := map[string]typed{
		"o": {F32, randVals(r, tokens*1024, 0.7)}, "qkv": {BF16, randVals(r, tokens*2304, 1)},
		"out": {BF16, make([]float64, tokens*1024)},
	}
	got, want := runRowKernel(t, k, tokens*16, bufs)
	agree(t, "out", BF16, got["out"], want["out"])
}

func TestRowKernelReduceMax(t *testing.T) {
	k := RowKernel{Name: "softmax_row", D: 128,
		Inputs: []RowTensor{{Name: "x", DType: F32, Kind: RowData}},
		Values: []RowValue{
			{Name: "m", Reduce: "max", Body: Identity, Args: []string{"x"}},
			{Name: "e", Body: MustLambda("(exp (sub $0 $1))"), Args: []string{"x", "m"}},
			{Name: "z", Reduce: "sum", Body: Identity, Args: []string{"e"}},
			{Name: "y", Body: MustLambda("(div $0 $1)"), Args: []string{"e", "z"}},
		},
		Outputs: []RowTensor{{Name: "y_out", DType: F32, Kind: RowData, Value: "y"}},
	}
	r := rand.New(rand.NewPCG(9, 10))
	bufs := map[string]typed{"x": {F32, randVals(r, 9*128, 3)}, "y_out": {F32, make([]float64, 9*128)}}
	got, want := runRowKernel(t, k, 9, bufs)
	agree(t, "y", F32, got["y_out"], want["y_out"])
}

func TestRowKernelErrors(t *testing.T) {
	base := moe8Gate()
	for name, mutate := range map[string]func(*RowKernel){
		"width":      func(k *RowKernel) { k.D = 96 },
		"unknown":    func(k *RowKernel) { k.Values[1].Args[2] = "nope" },
		"scalar_out": func(k *RowKernel) { k.Outputs[0].Value = "ss" },
		"reserved":   func(k *RowKernel) { k.Inputs[0].Name = "lane" },
		"duplicate":  func(k *RowKernel) { k.Values[1].Name = "ss" },
		"reduce":     func(k *RowKernel) { k.Values[0].Reduce = "mean" },
		"misaligned": func(k *RowKernel) { k.Inputs[1].Offset = 1281 },
		"arity":      func(k *RowKernel) { k.Values[1].Args = k.Values[1].Args[:2] },
	} {
		k := base
		k.Inputs = append([]RowTensor(nil), base.Inputs...)
		k.Values = append([]RowValue(nil), base.Values...)
		for i := range k.Values {
			k.Values[i].Args = append([]string(nil), base.Values[i].Args...)
		}
		k.Outputs = append([]RowTensor(nil), base.Outputs...)
		mutate(&k)
		if _, err := k.CUDA(); err == nil {
			t.Errorf("%s: CUDA succeeded", name)
		}
	}
}

func TestRowKernelGolden(t *testing.T) {
	for _, k := range append(moe8QKV(), moe8Residual(), moe8Gate()) {
		src, err := k.Source()
		if err != nil {
			t.Fatal(err)
		}
		checkGolden(t, k.Name+".cu", src)
	}
}

func ExampleRowKernel() {
	// Post-expert norm (moe8_moe_w4a16/reference.py:88-90): scale by 1 + w,
	// then RMSNorm with eps 1e-8, over rows of 4096.
	k := RowKernel{Name: "post_expert_norm", D: 4096,
		Inputs: []RowTensor{{Name: "y", DType: F32, Kind: RowData}, {Name: "w", DType: BF16, Kind: ColVector}},
		Values: []RowValue{
			{Name: "s", Body: MustLambda("(mul $0 (add 1 $1))"), Args: []string{"y", "w"}},
			{Name: "ss", Reduce: "sum", Body: MustLambda("(mul $0 $0)"), Args: []string{"s"}},
			{Name: "n", Body: MustLambda("(mul $0 (rsqrt (add (div $1 4096) 1e-8)))"), Args: []string{"s", "ss"}},
		},
		Outputs: []RowTensor{{Name: "out", DType: F32, Kind: RowData, Value: "n"}},
	}
	grid, block := k.Grid(8)
	_, err := k.Source()
	fmt.Println(grid, block, err)
	// Output:
	// [8 1 1] [256 1 1] <nil>
}

// TestRowLaunch is the launch-shape decision table: the kernel and shape a
// row kernel's launcher runs for each width, schedule and row count, and
// the block size its plain kernel declares.
func TestRowLaunch(t *testing.T) {
	sw := func(inter int) RowKernel {
		k, err := SwiGLUFP8("act", inter, false)
		if err != nil {
			t.Fatal(err)
		}
		return k
	}
	norm := func(d int) RowKernel {
		k, err := AddRMSNormFP8("norm", d, 1e-5, false)
		if err != nil {
			t.Fatal(err)
		}
		return k
	}
	with := func(k RowKernel, f func(*RowKernel)) RowKernel { f(&k); return k }
	for _, tt := range []struct {
		name        string
		k           RowKernel
		rows        int
		kernel      string
		grid, block [3]int
		vec         int
	}{
		// One warp per row, 8 rows per block.
		{"warp/1", norm(256), 1, "norm", [3]int{1, 1, 1}, [3]int{256, 1, 1}, 4},
		{"warp/64", norm(256), 64, "norm", [3]int{8, 1, 1}, [3]int{256, 1, 1}, 4},
		// One block per row, at most 16 values per thread.
		{"block2048/1", norm(2048), 1, "norm", [3]int{1, 1, 1}, [3]int{256, 1, 1}, 4},
		{"block2048/64", norm(2048), 64, "norm", [3]int{64, 1, 1}, [3]int{256, 1, 1}, 4},
		{"block4096/1", sw(4096), 1, "act", [3]int{1, 1, 1}, [3]int{256, 1, 1}, 4},
		{"block8192/1", sw(8192), 1, "act", [3]int{1, 1, 1}, [3]int{512, 1, 1}, 4},
		{"block8192/64", sw(8192), 64, "act", [3]int{64, 1, 1}, [3]int{512, 1, 1}, 4},
		{"block16384/1", sw(16384), 1, "act", [3]int{1, 1, 1}, [3]int{1024, 1, 1}, 4},
		{"block28672/1", sw(28672), 1, "act", [3]int{1, 1, 1}, [3]int{1024, 1, 1}, 4},
		// 9216/512 = 18 values cannot split evenly over 1024 threads.
		{"block9216/1", sw(9216), 1, "act", [3]int{1, 1, 1}, [3]int{512, 1, 1}, 2},
		{"threads256/1", with(sw(8192), func(k *RowKernel) { k.Threads = 256 }), 1, "act", [3]int{1, 1, 1}, [3]int{256, 1, 1}, 4},
		{"embedded/1", sw(8192).inBlock(256), 1, "act", [3]int{1, 1, 1}, [3]int{256, 1, 1}, 4},
		// An 8-CTA cluster per row up to ClusterMaxRows, one wide block above.
		{"cluster2048/1", clusterPreNorm(2048, BF16), 1, "row_prenorm_cluster", [3]int{8, 1, 1}, [3]int{32, 1, 1}, 0},
		{"cluster2048/64", clusterPreNorm(2048, BF16), 64, "row_prenorm_cluster", [3]int{8, 64, 1}, [3]int{32, 1, 1}, 0},
		{"cluster2048/65", clusterPreNorm(2048, BF16), 65, "row_prenorm_wide", [3]int{65, 1, 1}, [3]int{256, 1, 1}, 0},
		{"cluster8192/1", clusterPreNorm(8192, BF16), 1, "row_prenorm_cluster", [3]int{8, 1, 1}, [3]int{128, 1, 1}, 0},
		{"cluster8192/65", clusterPreNorm(8192, BF16), 65, "row_prenorm_wide", [3]int{65, 1, 1}, [3]int{1024, 1, 1}, 0},
		{"clustermax/2", with(clusterPreNorm(8192, BF16), func(k *RowKernel) { k.ClusterMaxRows = 1 }), 2, "row_prenorm_wide", [3]int{2, 1, 1}, [3]int{1024, 1, 1}, 0},
	} {
		t.Run(tt.name, func(t *testing.T) {
			l := tt.k.Launch(tt.rows)
			if want := (RowLaunch{tt.kernel, tt.grid, tt.block}); l != want {
				t.Errorf("Launch(%d) = %+v, want %+v", tt.rows, l, want)
			}
			src := mustCUDA(t, tt.k)
			launcher, err := tt.k.Launcher()
			if err != nil {
				t.Fatal(err)
			}
			if !strings.Contains(launcher, fmt.Sprintf("block(%d)", l.Block[0])) || !strings.Contains(launcher, l.Kernel+",") {
				t.Errorf("launcher does not launch %s with %d threads:\n%s", l.Kernel, l.Block[0], launcher)
			}
			if tt.vec == 0 {
				return
			}
			_, block := tt.k.Grid(tt.rows)
			if !strings.Contains(src, fmt.Sprintf("__launch_bounds__(%d) %s(", block[0], tt.k.Name)) {
				t.Errorf("plain kernel does not declare %d threads", block[0])
			}
			threads, per, _ := tt.k.geometry()
			if !strings.Contains(src, fmt.Sprintf("PER = %d, VEC = %d, THREADS = %d;", per, tt.vec, threads)) {
				t.Errorf("plain kernel does not move chunks of %d values", tt.vec)
			}
		})
	}
	for _, k := range []RowKernel{
		with(sw(8192), func(k *RowKernel) { k.Threads = 128 }),
		with(sw(8192), func(k *RowKernel) { k.Threads = 768 }),
		with(sw(1024), func(k *RowKernel) { k.Threads = 256 }),
		with(sw(9216), func(k *RowKernel) { k.Threads = 1024 }),
	} {
		if _, err := k.CUDA(); err == nil || !strings.Contains(err.Error(), "threads") {
			t.Errorf("D %d, Threads %d: CUDA error = %v, want one naming the threads", k.D, k.Threads, err)
		}
	}
	// 8 CTAs of 32 threads would hold one value each of a 256-wide row.
	if k := clusterPreNorm(256, BF16); k.CanCluster() {
		t.Error("CanCluster accepts rows of 256")
	} else if _, err := k.CUDA(); err == nil || !strings.Contains(err.Error(), "cluster width") {
		t.Errorf("cluster over 256: CUDA error = %v, want one naming the cluster width", err)
	}
}

// TestRowKernelInBlock checks that a wide row kernel with no Threads runs
// in its host kernel's 256-thread blocks as a megakernel stage and as a
// skinny gemm tail, where RowThreads(8192) alone would ask for 512.
func TestRowKernelInBlock(t *testing.T) {
	const d = 8192
	row := RowKernel{
		Name:    "half",
		D:       d,
		Inputs:  []RowTensor{{Name: "mid", DType: F32, Kind: RowData}},
		Values:  []RowValue{{Name: "v", Body: MustLambda("(mul $0 0.5)"), Args: []string{"mid"}}},
		Outputs: []RowTensor{{Name: "out", DType: BF16, Kind: RowData, Value: "v"}},
	}
	plan := &Plan{
		Name:    "half_plan",
		Inputs:  []Tensor{{"mid", F32, []int{2, d}}},
		Output:  Tensor{"out", BF16, []int{2, d}},
		Kernels: []PlanKernel{{Row: &row, Rows: 2, Args: []string{"mid", "out"}}},
	}
	mega, err := plan.Megakernel("half_mega")
	if err != nil {
		t.Fatal(err)
	}
	src, err := mega.CUDA()
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(src, "THREADS = 256;") {
		t.Error("megakernel stage does not run the row in 256 threads")
	}
	tail := row
	tail.Outputs = []RowTensor{{Name: "y", DType: BF16, Kind: RowData, Value: "v"}}
	g := SkinnyGEMM{Name: "proj", N: d, K: 512, MaxM: 2, Weight: WeightBF16, Out: F32, Tail: &tail, TailIn: "mid"}
	if src, err = g.CUDA(); err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(src, "THREADS = 256;") {
		t.Error("skinny gemm tail does not run the row in 256 threads")
	}
	if _, block := row.Grid(2); block[0] != 512 {
		t.Errorf("standalone block = %d, want 512", block[0])
	}
}

// TestRowKernelNonPow2Widths verifies RowKernel codegen, thread/VEC
// invariants, and hostemu CPU execution parity across non-power-of-two widths
// and warp counts (including PL20 D=1920), covering both sum and max
// reductions as well as rejection of invalid widths and thread counts.
func TestRowKernelNonPow2Widths(t *testing.T) {
	tests := []struct {
		name        string
		d           int
		threads     int // 0 means default geometry
		dtype       DType
		wantThreads int
		wantPer     int
		wantVec     int
		wantTail    bool
	}{
		{"d960_default_bf16", 960, 0, BF16, 128, 8, 8, true},
		{"d960_default_f32", 960, 0, F32, 256, 4, 4, true},
		{"d1536_default_bf16", 1536, 0, BF16, 192, 8, 8, false},
		{"d1536_t256_bf16", 1536, 256, BF16, 256, 6, 2, false},
		{"d1536_t384_bf16", 1536, 384, BF16, 384, 4, 4, false},
		{"d1920_default_bf16", 1920, 0, BF16, 256, 8, 8, true},
		{"d1920_t480_bf16", 1920, 480, BF16, 480, 4, 4, false},
		{"d1920_t192_bf16", 1920, 192, BF16, 192, 10, 2, false},
		{"d1920_t320_bf16", 1920, 320, BF16, 320, 6, 2, false},
		{"d1920_default_f32", 1920, 0, F32, 480, 4, 4, false},
		{"d1920_t256_f32", 1920, 256, F32, 256, 8, 4, true},
		{"d2048_default_bf16", 2048, 0, BF16, 256, 8, 8, false},
		{"d2368_default_bf16", 64 * 37, 0, BF16, 320, 8, 8, true},
		{"d4096_default_bf16", 4096, 0, BF16, 256, 16, 8, false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			parallelTest(t)
			const rows = 4
			// Exercise BOTH a sum reduction (RMSNorm) and a max reduction
			// (shifted negative values) in the same RowKernel so non-power-of-2
			// warp counts and predicated tail lanes in eg_block_combine<0> and
			// eg_block_combine<1> are both proven accurate under cudahostemu.
			k := RowKernel{
				Name:    "res_rmsnorm_max_" + tt.name,
				D:       tt.d,
				Threads: tt.threads,
				Inputs: []RowTensor{
					{Name: "x", DType: tt.dtype, Kind: RowData},
					{Name: "residual", DType: tt.dtype, Kind: RowData},
					{Name: "w", DType: tt.dtype, Kind: ColVector},
				},
				Values: []RowValue{
					{Name: "h", Body: MustLambda("(add $0 $1)"), Args: []string{"x", "residual"}},
					{Name: "ss", Reduce: "sum", Body: MustLambda("(mul $0 $0)"), Args: []string{"h"}},
					{Name: "y", Body: MustLambda(fmt.Sprintf("(mul (mul $0 (rsqrt (add (div $1 %d) 1e-6))) $2)", tt.d)), Args: []string{"h", "ss", "w"}},
					{Name: "neg_max", Reduce: "max", Body: MustLambda("(sub (neg (abs $0)) 1.0)"), Args: []string{"y"}},
				},
				Outputs: []RowTensor{
					{Name: "res_out", DType: tt.dtype, Kind: RowData, Value: "h"},
					{Name: "norm_out", DType: tt.dtype, Kind: RowData, Value: "y"},
					{Name: "row_max", DType: F32, Kind: RowScalar, Value: "neg_max"},
				},
			}
			threads, per, vec := k.geometry()
			if threads != tt.wantThreads || per != tt.wantPer || vec != tt.wantVec {
				t.Fatalf("geometry() = (%d, %d, %d), want (%d, %d, %d)",
					threads, per, vec, tt.wantThreads, tt.wantPer, tt.wantVec)
			}
			tail := threads*per > tt.d
			if tail != tt.wantTail {
				t.Fatalf("tail = %v, want %v (D=%d threads=%d per=%d)", tail, tt.wantTail, tt.d, threads, per)
			}
			if threads%32 != 0 || threads > 1024 || threads*per < tt.d || (!tail && threads*per != tt.d) || (tail && (threads-32)*per >= tt.d) || per%vec != 0 || vec&(vec-1) != 0 {
				t.Fatalf("broken invariants: D=%d threads=%d per=%d vec=%d", tt.d, threads, per, vec)
			}
			src, err := k.CUDA()
			if err != nil {
				t.Fatalf("CUDA() failed: %v", err)
			}
			wantDecl := fmt.Sprintf("PER = %d, VEC = %d, THREADS = %d;", per, vec, threads)
			if !strings.Contains(src, wantDecl) {
				t.Errorf("CUDA missing %q", wantDecl)
			}
			wantRed := fmt.Sprintf("__shared__ float eg_red[%d];", threads/32)
			if !strings.Contains(src, wantRed) {
				t.Errorf("CUDA missing %q", wantRed)
			}
			tailGuard := fmt.Sprintf("if (EG_COL(j) < %d)", tt.d)
			if tail && !strings.Contains(src, tailGuard) {
				t.Errorf("predicated tail kernel missing %q", tailGuard)
			}
			if !tail && strings.Contains(src, tailGuard) {
				t.Errorf("exact unpredicated kernel unexpectedly contains %q", tailGuard)
			}

			r := rand.New(rand.NewPCG(uint64(tt.d), uint64(tt.wantThreads)))
			xVals := randVals(r, rows*tt.d, 1.5)
			resVals := randVals(r, rows*tt.d, 1.5)
			wVals := randVals(r, tt.d, 0.25)
			for i := range wVals {
				wVals[i] += 1.0
			}
			// Put a spike in the last active column to catch any dropped
			// trailing warp or miscomputed tail predicate in eg_block_combine.
			xVals[1*tt.d+tt.d-1] = 25.0
			// Put a row with all zeros to verify eps stability and max=-1.0.
			clear(xVals[2*tt.d : 3*tt.d])
			clear(resVals[2*tt.d : 3*tt.d])
			// Put an all-negative row so max reduction proves tail lanes contribute -inf, not 0.
			for c := 0; c < tt.d; c++ {
				xVals[3*tt.d+c] = -math.Abs(xVals[3*tt.d+c]) - 2.0
				resVals[3*tt.d+c] = -math.Abs(resVals[3*tt.d+c]) - 2.0
			}

			bufs := map[string]typed{
				"x":        {tt.dtype, xVals},
				"residual": {tt.dtype, resVals},
				"w":        {tt.dtype, wVals},
				"res_out":  {tt.dtype, make([]float64, rows*tt.d)},
				"norm_out": {tt.dtype, make([]float64, rows*tt.d)},
				"row_max":  {F32, make([]float64, rows)},
			}
			got, want := runRowKernel(t, k, rows, bufs)
			for _, o := range k.Outputs {
				agree(t, o.Name, o.DType, got[o.Name], want[o.Name])
			}
		})
	}

	// Confirm invalid widths and thread counts remain soundly rejected.
	for _, tc := range []struct {
		name    string
		d       int
		threads int
		wantSub string
	}{
		{"too_small", 32, 0, "unsupported width"},
		{"not_mult64_small", 96, 0, "unsupported width"},
		{"not_mult64_wide", 1952, 0, "unsupported width"},
		{"too_wide_prime", 64 * 521, 0, "unsupported width"},
		{"threads_unaligned", 1920, 200, "threads"},
		{"threads_too_small", 1920, 160, "threads"},
		{"threads_idle_warp", 1920, 288, "threads"},
		{"threads_over_1024", 4096, 2048, "threads"},
	} {
		k := RowKernel{
			Name:    "bad_" + tc.name,
			D:       tc.d,
			Threads: tc.threads,
			Inputs:  []RowTensor{{Name: "x", DType: BF16, Kind: RowData}},
			Values:  []RowValue{{Name: "y", Body: Identity, Args: []string{"x"}}},
			Outputs: []RowTensor{{Name: "out", DType: BF16, Kind: RowData, Value: "y"}},
		}
		if _, err := k.CUDA(); err == nil || !strings.Contains(err.Error(), tc.wantSub) {
			t.Errorf("%s (D=%d, Threads=%d): err = %v, want substring %q", tc.name, tc.d, tc.threads, err, tc.wantSub)
		}
	}
}

// TestEGraphPL20ResidualRMSNormD1920 compiles PL20 residual_add + RMSNorm (and
// the EpilogueFP8Rules residual_add + RMSNorm + FP8 quant path) at D=1920 for
// target sm_103a through the e-graph and verifies hostemu parity against Eval
// and an independent FP64 reference.
func TestEGraphPL20ResidualRMSNormD1920(t *testing.T) {
	const (
		rows = 4
		dim  = 1920
		eps  = float32(1e-6)
	)
	b := NewBuilder()
	x := b.Input("x", BF16, rows, dim)
	residual := b.Input("residual", BF16, rows, dim)
	weight := b.Input("weight", BF16, dim)
	root := b.ResidualRMSNorm(x, residual, weight, dim, eps)

	expr, _, err := OptimizeRewrites(b.G, root)
	if err != nil {
		t.Fatalf("OptimizeRewrites: %v", err)
	}
	plan, err := CompileFor(expr, "pl20_egraph_res_rmsnorm", BF16, "sm_103a")
	if err != nil {
		t.Fatalf("CompileFor sm_103a: %v", err)
	}
	if len(plan.Kernels) != 1 || plan.Kernels[0].Row == nil {
		t.Fatalf("expected 1 fused RowKernel, got %d kernels", len(plan.Kernels))
	}
	rk := plan.Kernels[0].Row
	if rk.D != dim {
		t.Fatalf("rk.D = %d, want %d", rk.D, dim)
	}
	threads, per, vec := rk.geometry()
	if threads != 256 || per != 8 || vec != 8 {
		t.Fatalf("rk.geometry() = (%d, %d, %d), want (256, 8, 8)", threads, per, vec)
	}
	if rk.CanCluster() {
		t.Fatalf("D=1920 must not claim CanCluster")
	}

	r := rand.New(rand.NewPCG(1920, 103))
	xVals := randVals(r, rows*dim, 1.5)
	resVals := randVals(r, rows*dim, 1.5)
	wVals := randVals(r, dim, 0.25)
	for i := range wVals {
		wVals[i] += 1.0
	}
	xVals[dim-1] = 18.0 // spike in final warp/column

	bufs := map[string]typed{
		"x":                           {BF16, xVals},
		"residual":                    {BF16, resVals},
		"weight":                      {BF16, wVals},
		"pl20_egraph_res_rmsnorm_out": {BF16, make([]float64, rows*dim)},
	}
	got, want := runRowKernel(t, *rk, rows, bufs)
	agree(t, "norm_out", BF16, got["pl20_egraph_res_rmsnorm_out"], want["pl20_egraph_res_rmsnorm_out"])

	// Also verify the egraph.EpilogueFP8Rules -> LowerFP8Epilogue path at D=1920.
	g := egraph.New()
	addNode := g.Add(egraph.NewNode("add", g.Add(egraph.NewLeaf("h")), g.Add(egraph.NewLeaf("r"))))
	normNode := g.Add(egraph.NewNode("rmsnorm", addNode, g.Add(egraph.NewLeaf("w")), g.Add(egraph.NewLeaf(1e-6))))
	fp8Root := g.Add(egraph.NewNode("quant_fp8", normNode))
	egraph.Saturate(g, egraph.EpilogueFP8Rules(), 0)
	ceil, err := diag.LookupCeiling("sm_103a", diag.DeviceResident)
	if err != nil {
		ceil = diag.Ceiling{PeakMemoryGBps: 8000}
	}
	cost, err := egraph.NewEpilogueCost(g, diag.NewModelWithCeiling(ceil), 2000, 4, map[string]egraph.EpilogueTensor{
		"h": {Shape: []int{rows, dim}, ElemBytes: 4},
		"r": {Shape: []int{rows, dim}, ElemBytes: 4},
		"w": {Shape: []int{dim}, ElemBytes: 2},
	})
	if err != nil {
		t.Fatalf("NewEpilogueCost: %v", err)
	}
	extracted, _, err := egraph.ExtractBest(g, fp8Root, cost)
	if err != nil {
		t.Fatalf("ExtractBest: %v", err)
	}
	if extracted.Op != "fused_add_rmsnorm_fp8" {
		t.Fatalf("extracted = %s, want fused_add_rmsnorm_fp8", extracted)
	}
	fp8k, err := LowerFP8Epilogue(extracted, "pl20_egraph_add_rmsnorm_fp8", dim)
	if err != nil {
		t.Fatalf("LowerFP8Epilogue D=1920: %v", err)
	}
	fp8Bufs := map[string]typed{
		"x":     {F32, randVals(r, rows*dim, 1.0)},
		"res":   {F32, randVals(r, rows*dim, 2.0)},
		"w":     {BF16, wVals},
		"x_out": {F32, make([]float64, rows*dim)},
		"out":   {E4M3, make([]float64, rows*dim)},
		"scale": {F32, make([]float64, rows)},
	}
	fp8Got, fp8Want := runRowKernel(t, fp8k, rows, fp8Bufs)
	for _, o := range fp8k.Outputs {
		agree(t, "fp8."+o.Name, o.DType, fp8Got[o.Name], fp8Want[o.Name])
	}
}

// TestCompileForResidualRMSNormMultiOutput verifies that CompileFor and
// CompileWithOptions directly lower multi-output OpOutputs terms (including
// Builder.ResidualRMSNormOutputs at PL20 D=1920) into a single RowKernel
// emitting BOTH residual_out and norm_out with shared-subterm reuse, early
// residual store scheduling, and exact hostemu parity against EvalMulti and
// an independent FP64 SGLang-semantics reference.
func TestCompileForResidualRMSNormMultiOutput(t *testing.T) {
	tests := []struct {
		name      string
		rows      int
		dim       int
		inDType   DType
		resDType  DType
		outDType  DType
		pdl       bool
		wantTh    int
		wantPer   int
		wantVec   int
		wantNames []string
	}{
		{"pl20_d960_bf16", 4, 960, BF16, BF16, BF16, false, 128, 8, 8, []string{"residual_out", "norm_out"}},
		{"pl20_d960_bf16_pdl", 4, 960, BF16, BF16, BF16, true, 128, 8, 8, []string{"residual_out", "norm_out"}},
		{"pl20_d960_f32", 4, 960, F32, F32, F32, false, 256, 4, 4, []string{"residual_out", "norm_out"}},
		{"pl20_d1920_bf16", 4, 1920, BF16, BF16, BF16, false, 256, 8, 8, []string{"residual_out", "norm_out"}},
		{"pl20_d1920_bf16_pdl", 4, 1920, BF16, BF16, BF16, true, 256, 8, 8, []string{"residual_out", "norm_out"}},
		{"pl20_d1920_f32", 4, 1920, F32, F32, F32, false, 480, 4, 4, []string{"residual_out", "norm_out"}},
		{"d1536_bf16_pdl", 4, 1536, BF16, BF16, BF16, true, 192, 8, 8, []string{"residual_out", "norm_out"}},
		{"d2048_bf16", 4, 2048, BF16, BF16, BF16, false, 256, 8, 8, []string{"residual_out", "norm_out"}},
		{"d4096_bf16_pdl", 4, 4096, BF16, BF16, BF16, true, 256, 16, 8, []string{"residual_out", "norm_out"}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			parallelTest(t)
			const eps = float32(1e-6)
			b := NewBuilder()
			x := b.Input("x", tt.inDType, tt.rows, tt.dim)
			residual := b.Input("residual", tt.inDType, tt.rows, tt.dim)
			weight := b.Input("weight", tt.inDType, tt.dim)
			root := b.ResidualRMSNormOutputs(x, residual, weight, tt.dim, eps, tt.resDType)

			expr, _, err := OptimizeRewrites(b.G, root)
			if err != nil {
				t.Fatalf("OptimizeRewrites: %v", err)
			}
			var plan *Plan
			if tt.pdl {
				plan, err = CompileWithOptions(expr, "pl20_fused_add_rmsnorm", tt.outDType, CompileOptions{
					Target: "sm_103a",
					PDL:    true,
				})
			} else {
				plan, err = CompileFor(expr, "pl20_fused_add_rmsnorm", tt.outDType, "sm_103a")
			}
			if err != nil {
				t.Fatalf("compile: %v", err)
			}
			if len(plan.Kernels) != 1 || plan.Kernels[0].Row == nil {
				t.Fatalf("expected 1 fused RowKernel, got %d kernels", len(plan.Kernels))
			}
			if len(plan.Outputs) != len(tt.wantNames) {
				t.Fatalf("len(plan.Outputs) = %d, want %d", len(plan.Outputs), len(tt.wantNames))
			}
			for i, name := range tt.wantNames {
				if plan.Outputs[i].Name != name {
					t.Errorf("plan.Outputs[%d].Name = %q, want %q", i, plan.Outputs[i].Name, name)
				}
			}
			if plan.Output.Name != tt.wantNames[len(tt.wantNames)-1] {
				t.Errorf("plan.Output.Name = %q, want %q", plan.Output.Name, tt.wantNames[len(tt.wantNames)-1])
			}

			rk := plan.Kernels[0].Row
			if len(rk.Outputs) != 2 {
				t.Fatalf("len(rk.Outputs) = %d, want 2", len(rk.Outputs))
			}
			threads, per, vec := rk.geometry()
			if threads != tt.wantTh || per != tt.wantPer || vec != tt.wantVec {
				t.Fatalf("geometry() = (%d, %d, %d), want (%d, %d, %d)", threads, per, vec, tt.wantTh, tt.wantPer, tt.wantVec)
			}

			src, err := plan.Source()
			if err != nil {
				t.Fatalf("plan.Source(): %v", err)
			}
			// Shared-subterm check: x + residual computed once, no redundant pre-norm
			// BF16 cast, and residual_out stored before eg_block_combine.
			if got := strings.Count(src, "+ (in2_v[j])"); got != 1 {
				t.Errorf("expected single residual add computation, found %d occurrences", got)
			}
			if strings.Contains(src, "eg_f32_to_bf16((v3_v[j]))") {
				t.Errorf("unexpected redundant pre-norm BF16 cast in ResidualRMSNormOutputs")
			}
			resStoreIdx := strings.Index(src, "* p = residual_out +")
			redIdx := strings.Index(src, "eg_block_combine<0>")
			normStoreIdx := strings.Index(src, "* p = norm_out +")
			if resStoreIdx < 0 || redIdx < 0 || normStoreIdx < 0 || !(resStoreIdx < redIdx && redIdx < normStoreIdx) {
				t.Errorf("expected early residual_out store before eg_block_combine and norm_out store after (res=%d red=%d norm=%d)",
					resStoreIdx, redIdx, normStoreIdx)
			}
			if !strings.Contains(src, "pl20_fused_add_rmsnorm_run(") || !strings.Contains(src, "residual_out,") || !strings.Contains(src, "norm_out") {
				t.Errorf("plan.Source() missing multi-output _run signature")
			}

			// PDL ordering check: ColVector weight prefetched before eg_pdl_wait(),
			// dynamic RowData x & residual strictly after eg_pdl_wait(),
			// eg_pdl_launch_dependents() before exit, and cudaLaunchKernelEx in launcher.
			if tt.pdl {
				wLoadIdx := strings.Index(src, "eg_load<VEC>(weight +")
				waitIdx := strings.Index(src, "eg_pdl_wait();")
				xLoadIdx := strings.Index(src, "const "+tt.inDType.cType()+"* p = x +")
				rLoadIdx := strings.Index(src, "const "+tt.inDType.cType()+"* p = residual +")
				trigIdx := strings.Index(src, "eg_pdl_launch_dependents();")
				if wLoadIdx < 0 || waitIdx < 0 || xLoadIdx < 0 || rLoadIdx < 0 || trigIdx < 0 {
					t.Fatalf("PDL kernel missing expected markers (w=%d wait=%d x=%d r=%d trig=%d)",
						wLoadIdx, waitIdx, xLoadIdx, rLoadIdx, trigIdx)
				}
				if !(wLoadIdx < waitIdx && waitIdx < xLoadIdx && waitIdx < rLoadIdx && normStoreIdx < trigIdx) {
					t.Errorf("PDL barrier order violation: w=%d wait=%d x=%d r=%d normStore=%d trig=%d",
						wLoadIdx, waitIdx, xLoadIdx, rLoadIdx, normStoreIdx, trigIdx)
				}
				for _, want := range []string{
					"cudaLaunchAttributeProgrammaticStreamSerialization",
					"programmaticStreamSerializationAllowed = 1",
					"cudaLaunchKernelEx(",
				} {
					if !strings.Contains(src, want) {
						t.Errorf("PDL launcher missing %q", want)
					}
				}
			} else {
				for _, forbid := range []string{"eg_pdl_wait();", "eg_pdl_launch_dependents();", "cudaLaunchKernelEx("} {
					if strings.Contains(src, forbid) {
						t.Errorf("non-PDL kernel unexpectedly contains %q", forbid)
					}
				}
			}

			// HostEmu execution parity against BOTH RowKernel.Reference and EvalMulti.
			r := rand.New(rand.NewPCG(uint64(tt.dim), 103))
			xVals := randVals(r, tt.rows*tt.dim, 1.5)
			resVals := randVals(r, tt.rows*tt.dim, 1.5)
			wVals := randVals(r, tt.dim, 0.25)
			for i := range wVals {
				wVals[i] += 1.0
			}
			// Edge rows: row 1 all zeros, row 2 final-column spike (last warp), row 3 all negative.
			clear(xVals[1*tt.dim : 2*tt.dim])
			clear(resVals[1*tt.dim : 2*tt.dim])
			xVals[2*tt.dim+tt.dim-1] = 28.0
			for c := 0; c < tt.dim; c++ {
				xVals[3*tt.dim+c] = -math.Abs(xVals[3*tt.dim+c]) - 0.1
				resVals[3*tt.dim+c] = -math.Abs(resVals[3*tt.dim+c]) - 0.1
			}

			// Quantize inputs to their storage dtype so EvalMulti and hostemu see identical bit values.
			xQ := roundAll(tt.inDType, xVals)
			resQ := roundAll(tt.inDType, resVals)
			wQ := roundAll(tt.inDType, wVals)
			env := map[string]Value{
				"x":        {Shape: []int{tt.rows, tt.dim}, Data: xQ},
				"residual": {Shape: []int{tt.rows, tt.dim}, Data: resQ},
				"weight":   {Shape: []int{tt.dim}, Data: wQ},
			}
			evalOuts, err := EvalMulti(expr, env)
			if err != nil {
				t.Fatalf("EvalMulti: %v", err)
			}
			if len(evalOuts) != 2 {
				t.Fatalf("len(EvalMulti) = %d, want 2", len(evalOuts))
			}

			bufs := map[string]typed{
				"x":            {tt.inDType, xQ},
				"residual":     {tt.inDType, resQ},
				"weight":       {tt.inDType, wQ},
				"residual_out": {tt.resDType, make([]float64, tt.rows*tt.dim)},
				"norm_out":     {tt.outDType, make([]float64, tt.rows*tt.dim)},
			}
			got, want := runRowKernel(t, *rk, tt.rows, bufs)
			agree(t, "residual_out_vs_ref", tt.resDType, got["residual_out"], want["residual_out"])
			agree(t, "norm_out_vs_ref", tt.outDType, got["norm_out"], want["norm_out"])
			agree(t, "residual_out_vs_eval", tt.resDType, got["residual_out"], roundAll(tt.resDType, evalOuts[0].Data))
			agree(t, "norm_out_vs_eval", tt.outDType, got["norm_out"], roundAll(tt.outDType, evalOuts[1].Data))

			// Independent FP64 sgl_kernel-semantics check: normalize FP32 (x + residual)
			// and round residual_out to resDType only on store.
			for row := 0; row < tt.rows; row++ {
				var ss float64
				hRow := make([]float64, tt.dim)
				for c := 0; c < tt.dim; c++ {
					h := xQ[row*tt.dim+c] + resQ[row*tt.dim+c]
					hRow[c] = h
					ss += h * h
				}
				inv := 1.0 / math.Sqrt(ss/float64(tt.dim)+float64(eps))
				for c := 0; c < tt.dim; c++ {
					wantRes := float64(tt.resDType.Round(float32(hRow[c])))
					wantNorm := float64(tt.outDType.Round(float32(hRow[c] * inv * wQ[c])))
					if d := math.Abs(got["residual_out"][row*tt.dim+c] - wantRes); d > 1e-4 {
						t.Fatalf("row %d col %d residual_out=%g want=%g (diff=%g)", row, c, got["residual_out"][row*tt.dim+c], wantRes, d)
					}
					tol := 1e-4
					if tt.outDType == BF16 {
						tol = math.Max(1e-2, 0.02*math.Abs(wantNorm))
					}
					if d := math.Abs(got["norm_out"][row*tt.dim+c] - wantNorm); d > tol {
						t.Fatalf("row %d col %d norm_out=%g want=%g (diff=%g tol=%g)", row, c, got["norm_out"][row*tt.dim+c], wantNorm, d, tol)
					}
				}
			}
		})
	}

	// Verify unnamed Outputs + RowScalar output + error cases.
	t.Run("unnamed_and_rowscalar_outputs", func(t *testing.T) {
		parallelTest(t)
		const rows, dim = 2, 1920
		b := NewBuilder()
		x := b.Input("x", BF16, rows, dim)
		res := b.Input("residual", BF16, rows, dim)
		w := b.Input("weight", BF16, dim)
		sum := b.Cast(BF16, b.Map(MustLambda("(add $0 $1)"), x, res))
		norm := b.RMSNorm(sum, w, dim, 1e-6)
		amax := b.ReduceMax(b.Map(MustLambda("(abs $0)"), norm))
		root := b.Outputs(sum, norm, b.Output("row_amax", F32, amax))
		expr, err := Optimize(b.G, root)
		if err != nil {
			t.Fatal(err)
		}
		plan, err := CompileFor(expr, "tri", BF16, "sm_103a")
		if err != nil {
			t.Fatal(err)
		}
		if len(plan.Outputs) != 3 || plan.Outputs[0].Name != "tri_out0" || plan.Outputs[1].Name != "tri_out1" || plan.Outputs[2].Name != "row_amax" {
			t.Fatalf("unexpected outputs: %+v", plan.Outputs)
		}
		rk := plan.Kernels[0].Row
		if rk.Outputs[2].Kind != RowScalar || rk.Outputs[2].DType != F32 {
			t.Fatalf("3rd output = %+v, want F32 RowScalar", rk.Outputs[2])
		}
		r := rand.New(rand.NewPCG(77, 88))
		bufs := map[string]typed{
			"x":        {BF16, roundAll(BF16, randVals(r, rows*dim, 1.0))},
			"residual": {BF16, roundAll(BF16, randVals(r, rows*dim, 1.0))},
			"weight":   {BF16, roundAll(BF16, randVals(r, dim, 0.5))},
			"tri_out0": {BF16, make([]float64, rows*dim)},
			"tri_out1": {BF16, make([]float64, rows*dim)},
			"row_amax": {F32, make([]float64, rows)},
		}
		got, want := runRowKernel(t, *rk, rows, bufs)
		for _, o := range rk.Outputs {
			agree(t, o.Name, o.DType, got[o.Name], want[o.Name])
		}
	})

	t.Run("errors", func(t *testing.T) {
		b := NewBuilder()
		x := b.Input("x", BF16, 2, 1920)
		// Empty outputs.
		if e, err := Optimize(b.G, b.Outputs()); err == nil {
			if _, err := CompileFor(e, "bad_empty", BF16, "sm_103a"); err == nil {
				t.Error("expected error for empty Outputs")
			}
		}
		// Duplicate output names.
		dup := b.Outputs(b.Output("y", BF16, x), b.Output("y", BF16, x))
		if e, err := Optimize(b.G, dup); err == nil {
			if _, err := CompileFor(e, "bad_dup", BF16, "sm_103a"); err == nil || !strings.Contains(err.Error(), "duplicate") {
				t.Errorf("duplicate output name err = %v, want duplicate error", err)
			}
		}
		// PDL rejected on cluster schedule.
		ck := clusterPreNorm(2048, BF16)
		ck.PDL = true
		if _, err := ck.CUDA(); err == nil || !strings.Contains(err.Error(), "PDL") {
			t.Errorf("cluster+PDL err = %v, want PDL error", err)
		}
	})
}

// TestRowKernelPredicatedTailCanary proves under cudahostemu that predicated
// tail threads (lanes with EG_COL(j) >= D) NEVER read out-of-bounds memory
// (neither RowData nor ColVector) and NEVER write out-of-bounds memory, while
// contributing exact neutral elements (0 for sum, -inf for max) to reductions.
func TestRowKernelPredicatedTailCanary(t *testing.T) {
	tests := []struct {
		name      string
		d         int
		rowStride int // 0 means contiguous D; > D adds per-row canary guard gap
		dtype     DType
		pdl       bool
		wantTh    int
		wantPer   int
		wantVec   int
	}{
		{"d960_bf16_contiguous_pdl", 960, 0, BF16, true, 128, 8, 8},
		{"d960_bf16_strided_gap", 960, 1024, BF16, true, 128, 8, 8},
		{"d1920_bf16_contiguous_pdl", 1920, 0, BF16, true, 256, 8, 8},
		{"d1920_bf16_strided_gap", 1920, 2048, BF16, true, 256, 8, 8},
		{"d2368_bf16_contiguous", 64 * 37, 0, BF16, false, 320, 8, 8},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			parallelTest(t)
			const (
				rows      = 3
				tailGuard = 256
				canaryVal = 42.5
			)
			rs := tt.rowStride
			if rs == 0 {
				rs = tt.d
			}
			k := RowKernel{
				Name: "tail_canary_" + tt.name,
				D:    tt.d,
				PDL:  tt.pdl,
				Inputs: []RowTensor{
					{Name: "x", DType: tt.dtype, Kind: RowData, RowStride: tt.rowStride},
					{Name: "residual", DType: tt.dtype, Kind: RowData, RowStride: tt.rowStride},
					{Name: "w", DType: tt.dtype, Kind: ColVector},
				},
				Values: []RowValue{
					{Name: "h", Body: MustLambda("(add $0 $1)"), Args: []string{"x", "residual"}},
					{Name: "ss", Reduce: "sum", Body: MustLambda("(mul $0 $0)"), Args: []string{"h"}},
					{Name: "y", Body: MustLambda(fmt.Sprintf("(mul (mul $0 (rsqrt (add (div $1 %d) 1e-6))) $2)", tt.d)), Args: []string{"h", "ss", "w"}},
					// Shift negative so an unpredicated 0.0 tail would corrupt the max!
					{Name: "rmax", Reduce: "max", Body: MustLambda("(sub (neg (abs $0)) 5.0)"), Args: []string{"y"}},
				},
				Outputs: []RowTensor{
					{Name: "res_out", DType: tt.dtype, Kind: RowData, Value: "h", RowStride: tt.rowStride},
					{Name: "norm_out", DType: tt.dtype, Kind: RowData, Value: "y", RowStride: tt.rowStride},
					{Name: "row_max", DType: F32, Kind: RowScalar, Value: "rmax"},
				},
			}
			th, per, vec := k.geometry()
			if th != tt.wantTh || per != tt.wantPer || vec != tt.wantVec || th*per <= tt.d {
				t.Fatalf("geometry() = (%d, %d, %d), want predicated tail (%d, %d, %d)",
					th, per, vec, tt.wantTh, tt.wantPer, tt.wantVec)
			}

			r := rand.New(rand.NewPCG(uint64(tt.d), 999))
			bufLen := rows*rs + tailGuard
			xVals := make([]float64, bufLen)
			resVals := make([]float64, bufLen)
			wVals := make([]float64, tt.d+tailGuard)
			// Poison every out-of-bounds input element with NaN so any OOB read
			// immediately poisons reductions or outputs.
			for i := range xVals {
				xVals[i] = math.NaN()
				resVals[i] = math.NaN()
			}
			for i := range wVals {
				wVals[i] = math.NaN()
			}
			for c := 0; c < tt.d; c++ {
				wVals[c] = float64(tt.dtype.Round(float32(1.0 + r.NormFloat64()*0.2)))
			}
			for row := 0; row < rows; row++ {
				for c := 0; c < tt.d; c++ {
					xVals[row*rs+c] = float64(tt.dtype.Round(float32(r.NormFloat64() * 1.5)))
					resVals[row*rs+c] = float64(tt.dtype.Round(float32(r.NormFloat64() * 1.5)))
				}
			}
			// Row 2: strictly non-zero values so max < -5.0; any unpredicated 0.0 tail would yield 0.0!
			for c := 0; c < tt.d; c++ {
				xVals[2*rs+c] = float64(tt.dtype.Round(float32(2.0 + math.Abs(r.NormFloat64()))))
				resVals[2*rs+c] = float64(tt.dtype.Round(float32(2.0 + math.Abs(r.NormFloat64()))))
			}

			resOutInit := make([]float64, bufLen)
			normOutInit := make([]float64, bufLen)
			for i := range resOutInit {
				resOutInit[i] = canaryVal
				normOutInit[i] = canaryVal
			}

			bufs := map[string]typed{
				"x":        {tt.dtype, xVals},
				"residual": {tt.dtype, resVals},
				"w":        {tt.dtype, wVals},
				"res_out":  {tt.dtype, resOutInit},
				"norm_out": {tt.dtype, normOutInit},
				"row_max":  {F32, make([]float64, rows)},
			}
			got, want := runRowKernel(t, k, rows, bufs)
			// Verify in-bounds parity and that row_max is strictly <= -5.0 (no NaN, no 0.0 leak).
			for row := 0; row < rows; row++ {
				if math.IsNaN(got["row_max"][row]) || got["row_max"][row] > -5.0 {
					t.Fatalf("row %d row_max = %g, want <= -5.0 (tail leaked into max reduction)", row, got["row_max"][row])
				}
				agree(t, fmt.Sprintf("res_out[r%d]", row), tt.dtype, got["res_out"][row*rs:row*rs+tt.d], want["res_out"][row*rs:row*rs+tt.d])
				agree(t, fmt.Sprintf("norm_out[r%d]", row), tt.dtype, got["norm_out"][row*rs:row*rs+tt.d], want["norm_out"][row*rs:row*rs+tt.d])
				// Verify per-row stride gap canaries (if any) are bit-for-bit untouched.
				for c := tt.d; c < rs; c++ {
					idx := row*rs + c
					if got["res_out"][idx] != canaryVal || got["norm_out"][idx] != canaryVal {
						t.Fatalf("OOB write in stride gap row %d col %d: res_out=%g norm_out=%g, want canary %g",
							row, c, got["res_out"][idx], got["norm_out"][idx], canaryVal)
					}
				}
			}
			agree(t, "row_max", F32, got["row_max"], want["row_max"])
			// Verify trailing canaries past the last row are bit-for-bit untouched.
			for idx := rows * rs; idx < bufLen; idx++ {
				if got["res_out"][idx] != canaryVal || got["norm_out"][idx] != canaryVal {
					t.Fatalf("OOB write past last row at idx %d: res_out=%g norm_out=%g, want canary %g",
						idx, got["res_out"][idx], got["norm_out"][idx], canaryVal)
				}
			}
		})
	}
}

// TestCompileForResidualRMSNormFlashInfer0618BF16 verifies stock-exact BF16
// pre-norm + flashinfer 0.6.18 CuTe-DSL RMSNormKernel (`True_4_0`) lowering
// across D=960, D=1920, D=2048, and D=3072 (PDL-ON and PDL-OFF):
//   - 1 warp/row, 4 rows/block (block=128), 0 smem, 0 __syncthreads
//   - exact non-FMA __fmul_rn + sequential __fadd_rn, ascending bfly 1,2,4,8,16
//   - pow2 fmaf vs non-pow2 __fdiv_rn + __fadd_rn + rsqrt.approx.ftz.f32
//   - strict Blackwell PDL weight prefetch before wait & dynamic loads after wait
//   - hostemu bit-exact parity against an independent FlashInfer 0.6.18 BF16 model
//     and NaN-poisoned OOB predicated-tail canaries.
func TestCompileForResidualRMSNormFlashInfer0618BF16(t *testing.T) {
	tests := []struct {
		name       string
		rows       int
		dim        int
		eps        float32
		pdl        bool
		wantBlocks int
		wantPow2   bool
	}{
		{"pl20_d960_e1e5_pdl", 5, 960, 1e-5, true, 4, false},
		{"pl20_d960_e1e5_nopdl", 5, 960, 1e-5, false, 4, false},
		{"pl20_d960_e1e6_pdl", 3, 960, 1e-6, true, 4, false},
		{"pl20_d1920_e1e5_pdl", 5, 1920, 1e-5, true, 8, false},
		{"pl20_d1920_e1e6_nopdl", 4, 1920, 1e-6, false, 8, false},
		{"d2048_e1e5_pdl", 4, 2048, 1e-5, true, 8, true},
		{"d3072_e1e6_nopdl", 2, 3072, 1e-6, false, 12, false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			parallelTest(t)
			b := NewBuilder()
			x := b.Input("x", BF16, tt.rows, tt.dim)
			residual := b.Input("residual", BF16, tt.rows, tt.dim)
			weight := b.Input("weight", BF16, tt.dim)
			root := b.ResidualRMSNormOutputsWithPrecision(x, residual, weight, tt.dim, tt.eps, BF16, SumPrecisionBF16)

			expr, _, err := OptimizeRewrites(b.G, root)
			if err != nil {
				t.Fatalf("OptimizeRewrites: %v", err)
			}
			plan, err := CompileWithOptions(expr, "pl20_fi0618_add_rmsnorm", BF16, CompileOptions{
				Target:         "sm_103a",
				PDL:            tt.pdl,
				SumPrecision:   SumPrecisionBF16,
				ReductionOrder: RowOrderFlashInfer0618,
			})
			if err != nil {
				t.Fatalf("CompileWithOptions: %v", err)
			}
			if len(plan.Kernels) != 1 || plan.Kernels[0].Row == nil {
				t.Fatalf("expected 1 fused RowKernel, got %d kernels", len(plan.Kernels))
			}
			rk := plan.Kernels[0].Row
			th, per, vec := rk.geometry()
			if th != 32 || per != tt.wantBlocks*8 || vec != 8 {
				t.Fatalf("geometry() = (%d, %d, %d), want (32, %d, 8)", th, per, vec, tt.wantBlocks*8)
			}
			grid, block := rk.Grid(tt.rows)
			if grid[0] != (tt.rows+3)/4 || block[0] != 128 {
				t.Fatalf("Grid(%d) = (%v, %v), want ([%d 1 1], [128 1 1])", tt.rows, grid, block, (tt.rows+3)/4)
			}

			src, err := plan.Source()
			if err != nil {
				t.Fatalf("plan.Source(): %v", err)
			}
			ksrc, err := rk.CUDA()
			if err != nil {
				t.Fatalf("rk.CUDA(): %v", err)
			}
			// Verify zero smem and zero __syncthreads in the emitted kernel.
			if strings.Contains(ksrc, "__shared__") || strings.Contains(ksrc, "__syncthreads") || strings.Contains(ksrc, "eg_block_combine") {
				t.Errorf("FlashInfer0618 kernel must have zero smem and zero __syncthreads:\n%s", ksrc)
			}
			// Verify ascending butterfly shuffle 1, 2, 4, 8, 16.
			pos := -1
			for _, off := range []int{1, 2, 4, 8, 16} {
				needle := fmt.Sprintf("__shfl_xor_sync(0xffffffffu, acc, %d)", off)
				idx := strings.Index(ksrc, needle)
				if idx <= pos {
					t.Errorf("missing or out-of-order ascending shuffle %q (idx=%d prev=%d)", needle, idx, pos)
				}
				pos = idx
			}
			if !strings.Contains(ksrc, "rsqrt.approx.ftz.f32") {
				t.Errorf("missing inline PTX rsqrt.approx.ftz.f32")
			}
			if tt.wantPow2 {
				if !strings.Contains(ksrc, "fmaf(acc,") {
					t.Errorf("pow2 D=%d should use fmaf(acc, 1/D, eps)", tt.dim)
				}
			} else {
				if !strings.Contains(ksrc, "__fadd_rn(__fdiv_rn(acc,") {
					t.Errorf("non-pow2 D=%d should use __fadd_rn(__fdiv_rn(acc, D), eps)", tt.dim)
				}
			}
			if tt.pdl {
				wIdx := strings.Index(ksrc, "eg_ldg16(weight +")
				waitIdx := strings.Index(ksrc, "eg_pdl_wait();")
				xIdx := strings.Index(ksrc, "const uint16_t* px = x +")
				rIdx := strings.Index(ksrc, "const uint16_t* pr = residual +")
				trigIdx := strings.Index(ksrc, "eg_pdl_launch_dependents();")
				if !(0 <= wIdx && wIdx < waitIdx && waitIdx < xIdx && waitIdx < rIdx && xIdx < trigIdx) {
					t.Errorf("PDL ordering violation: w=%d wait=%d x=%d r=%d trig=%d", wIdx, waitIdx, xIdx, rIdx, trigIdx)
				}
				if !strings.Contains(src, "cudaLaunchAttributeProgrammaticStreamSerialization") {
					t.Errorf("PDL launcher missing cudaLaunchAttributeProgrammaticStreamSerialization")
				}
			} else {
				if strings.Contains(ksrc, "eg_pdl_wait()") || strings.Contains(ksrc, "eg_pdl_launch_dependents()") {
					t.Errorf("non-PDL kernel unexpectedly contains PDL barrier")
				}
			}

			// HostEmu parity + NaN-poisoned OOB tail canary check.
			const tailGuard = 256
			const canaryVal = 42.5
			r := rand.New(rand.NewPCG(uint64(tt.dim), uint64(tt.rows)+618))
			xVals := make([]float64, tt.rows*tt.dim+tailGuard)
			resVals := make([]float64, tt.rows*tt.dim+tailGuard)
			wVals := make([]float64, tt.dim+tailGuard)
			for i := range xVals {
				xVals[i] = math.NaN()
				resVals[i] = math.NaN()
			}
			for i := range wVals {
				wVals[i] = math.NaN()
			}
			for c := 0; c < tt.dim; c++ {
				wVals[c] = float64(BF16.Round(float32(1.0 + r.NormFloat64()*0.2)))
			}
			for row := 0; row < tt.rows; row++ {
				for c := 0; c < tt.dim; c++ {
					xVals[row*tt.dim+c] = float64(BF16.Round(float32(r.NormFloat64() * 1.5)))
					resVals[row*tt.dim+c] = float64(BF16.Round(float32(r.NormFloat64() * 1.5)))
				}
			}
			// Edge rows: all zeros and final-column spike.
			clear(xVals[1*tt.dim : 2*tt.dim])
			clear(resVals[1*tt.dim : 2*tt.dim])
			xVals[0*tt.dim+tt.dim-1] = 32.0

			resOutInit := make([]float64, tt.rows*tt.dim+tailGuard)
			normOutInit := make([]float64, tt.rows*tt.dim+tailGuard)
			for i := range resOutInit {
				resOutInit[i] = canaryVal
				normOutInit[i] = canaryVal
			}
			bufs := map[string]typed{
				"x":            {BF16, xVals},
				"residual":     {BF16, resVals},
				"weight":       {BF16, wVals},
				"residual_out": {BF16, resOutInit},
				"norm_out":     {BF16, normOutInit},
			}
			got, want := runRowKernel(t, *rk, tt.rows, bufs)
			agree(t, "residual_out_vs_ref", BF16, got["residual_out"][:tt.rows*tt.dim], want["residual_out"][:tt.rows*tt.dim])
			agree(t, "norm_out_vs_ref", BF16, got["norm_out"][:tt.rows*tt.dim], want["norm_out"][:tt.rows*tt.dim])

			// Exact BF16 residual_out + exact FlashInfer 0.6.18 FP32 reduction check!
			for row := 0; row < tt.rows; row++ {
				var laneAcc [32]float32
				hBF := make([]float32, tt.dim)
				for c := 0; c < tt.dim; c++ {
					h := BF16.Round(float32(xVals[row*tt.dim+c]) + float32(resVals[row*tt.dim+c]))
					hBF[c] = h
					if got["residual_out"][row*tt.dim+c] != float64(h) {
						t.Fatalf("row %d col %d residual_out=%g want exact BF16 %g", row, c, got["residual_out"][row*tt.dim+c], h)
					}
				}
				for lane := 0; lane < 32; lane++ {
					var a float32
					for blk := 0; blk < tt.wantBlocks; blk++ {
						base := blk*256 + lane*8
						if base >= tt.dim {
							continue
						}
						for j := 0; j < 8; j++ {
							v := hBF[base+j]
							a = a + v*v
						}
					}
					laneAcc[lane] = a
				}
				for _, off := range []int{1, 2, 4, 8, 16} {
					var next [32]float32
					for lane := 0; lane < 32; lane++ {
						next[lane] = laneAcc[lane^off] + laneAcc[lane]
					}
					laneAcc = next
				}
				sumSq := laneAcc[0]
				var denom float32
				if tt.wantPow2 {
					denom = float32(math.FMA(float64(sumSq), float64(1.0/float32(tt.dim)), float64(tt.eps)))
				} else {
					denom = sumSq/float32(tt.dim) + tt.eps
				}
				// Match cudahostemu.h's rsqrtf: 1.0f / std::sqrt(denom) in FP32.
				rstd := float32(1.0) / float32(math.Sqrt(float64(denom)))
				for c := 0; c < tt.dim; c++ {
					wantNorm := float64(BF16.Round((hBF[c] * rstd) * float32(wVals[c])))
					if got["norm_out"][row*tt.dim+c] != wantNorm {
						t.Fatalf("row %d col %d norm_out=%g want exact %g", row, c, got["norm_out"][row*tt.dim+c], wantNorm)
					}
				}
			}
			// OOB trailing canaries untouched.
			for idx := tt.rows * tt.dim; idx < len(resOutInit); idx++ {
				if got["residual_out"][idx] != canaryVal || got["norm_out"][idx] != canaryVal {
					t.Fatalf("OOB write past last row at idx %d: res=%g norm=%g", idx, got["residual_out"][idx], got["norm_out"][idx])
				}
			}
		})
	}

	// Verify invalid FlashInfer0618 configurations on the root kernel are cleanly rejected.
	t.Run("errors", func(t *testing.T) {
		b := NewBuilder()
		x := b.Input("x", BF16, 2, 960)
		r := b.Input("residual", BF16, 2, 960)
		w := b.Input("weight", BF16, 960)
		// FP32 pre-norm graph rejected under RowOrderFlashInfer0618.
		rootF32 := b.ResidualRMSNormOutputs(x, r, w, 960, 1e-5, BF16)
		exprF32, err := Optimize(b.G, rootF32)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := CompileWithOptions(exprF32, "bad_f32_sum", BF16, CompileOptions{
			Target:         "sm_103a",
			ReductionOrder: RowOrderFlashInfer0618,
		}); err == nil || !strings.Contains(err.Error(), "SumPrecisionBF16") {
			t.Errorf("expected SumPrecisionBF16 error for FP32 pre-norm under FlashInfer0618, got %v", err)
		}
		// D > 3072 rejected on root kernel.
		b2 := NewBuilder()
		x2 := b2.Input("x", BF16, 2, 4096)
		r2 := b2.Input("residual", BF16, 2, 4096)
		w2 := b2.Input("weight", BF16, 4096)
		rootWide := b2.ResidualRMSNormOutputsWithPrecision(x2, r2, w2, 4096, 1e-5, BF16, SumPrecisionBF16)
		exprWide, err := Optimize(b2.G, rootWide)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := CompileWithOptions(exprWide, "bad_wide", BF16, CompileOptions{
			Target:         "sm_103a",
			ReductionOrder: RowOrderFlashInfer0618,
		}); err == nil || !strings.Contains(err.Error(), "3072") {
			t.Errorf("expected D<=3072 error, got %v", err)
		}
	})
}

func TestRowKernelFlashInfer0618DualResidual(t *testing.T) {
	tests := []struct {
		name       string
		rows       int
		dim        int
		epsPost    float32
		epsNext    float32
		pdl        bool
		wantBlocks int
		wantPow2   bool
	}{
		{name: "D960_1e5_pdl", rows: 5, dim: 960, epsPost: 1e-5, epsNext: 1e-5, pdl: true, wantBlocks: 4, wantPow2: false},
		{name: "D960_mixed_eps_nopdl", rows: 3, dim: 960, epsPost: 1e-5, epsNext: 1e-6, pdl: false, wantBlocks: 4, wantPow2: false},
		{name: "D1920_1e6_pdl", rows: 5, dim: 1920, epsPost: 1e-6, epsNext: 1e-6, pdl: true, wantBlocks: 8, wantPow2: false},
		{name: "D2048_pow2_nopdl", rows: 2, dim: 2048, epsPost: 1e-5, epsNext: 1e-5, pdl: false, wantBlocks: 8, wantPow2: true},
	}

	fi0618Step := func(xBF []float32, wVals []float64, dim, blocks int, eps float32, pow2 bool) []float32 {
		var laneAcc [32]float32
		for lane := 0; lane < 32; lane++ {
			var a float32
			for blk := 0; blk < blocks; blk++ {
				base := blk*256 + lane*8
				if base >= dim {
					continue
				}
				for j := 0; j < 8; j++ {
					v := xBF[base+j]
					a = a + v*v
				}
			}
			laneAcc[lane] = a
		}
		for _, off := range []int{1, 2, 4, 8, 16} {
			var next [32]float32
			for lane := 0; lane < 32; lane++ {
				next[lane] = laneAcc[lane^off] + laneAcc[lane]
			}
			laneAcc = next
		}
		sumSq := laneAcc[0]
		var denom float32
		if pow2 {
			denom = float32(math.FMA(float64(sumSq), float64(1.0/float32(dim)), float64(eps)))
		} else {
			denom = sumSq/float32(dim) + eps
		}
		rstd := float32(1.0) / float32(math.Sqrt(float64(denom)))
		out := make([]float32, dim)
		for c := 0; c < dim; c++ {
			out[c] = BF16.Round((xBF[c] * rstd) * float32(wVals[c]))
		}
		return out
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			b := NewBuilder()
			sub := b.Input("sub", BF16, tt.rows, tt.dim)
			res := b.Input("residual", BF16, tt.rows, tt.dim)
			wp := b.Input("w_post", BF16, tt.dim)
			wn := b.Input("w_next", BF16, tt.dim)
			root := b.DualResidualRMSNormOutputs(sub, res, wp, wn, tt.dim, tt.epsPost, tt.epsNext, BF16)
			expr, rewrites, err := OptimizeRewrites(b.G, root)
			if err != nil {
				t.Fatalf("OptimizeRewrites: %v", err)
			}
			_ = rewrites
			plan, err := CompileWithOptions(expr, "dualres_"+strings.ToLower(tt.name), BF16, CompileOptions{
				Target:         "sm_103a",
				PDL:            tt.pdl,
				SumPrecision:   SumPrecisionBF16,
				ReductionOrder: RowOrderFlashInfer0618,
			})
			if err != nil {
				t.Fatalf("CompileWithOptions: %v", err)
			}
			if len(plan.Kernels) != 1 || plan.Kernels[0].Row == nil {
				t.Fatalf("expected 1 fused RowKernel, got %d kernels", len(plan.Kernels))
			}
			src, err := plan.Source()
			if err != nil {
				t.Fatalf("Source: %v", err)
			}
			if !strings.Contains(src, fmt.Sprintf("constexpr int NUM_BLOCKS = %d;", tt.wantBlocks)) {
				t.Errorf("missing NUM_BLOCKS=%d in source", tt.wantBlocks)
			}
			ksrc := src
			if idx := strings.Index(src, "__global__"); idx >= 0 {
				ksrc = src[idx:]
			}
			if strings.Contains(ksrc, "__shared__") || strings.Contains(ksrc, "__syncthreads(") {
				t.Errorf("FlashInfer0618 3-op DualRes must use 0 smem and 0 __syncthreads")
			}
			if tt.wantPow2 && !strings.Contains(src, "fmaf(") {
				t.Errorf("pow2 D=%d should emit fmaf inv-RMS", tt.dim)
			}
			if !tt.wantPow2 && !strings.Contains(src, "__fdiv_rn(") {
				t.Errorf("non-pow2 D=%d should emit __fdiv_rn inv-RMS", tt.dim)
			}
			if tt.pdl {
				if !strings.Contains(src, "eg_pdl_wait();") || !strings.Contains(src, "eg_pdl_launch_dependents();") {
					t.Errorf("PDL kernel missing wait/launch_dependents")
				}
				waitIdx := strings.Index(src, "eg_pdl_wait();")
				wpIdx := strings.Index(src, "wp_raw[b]")
				wnIdx := strings.Index(src, "w_raw[b]")
				if wpIdx < 0 || wnIdx < 0 || wpIdx > waitIdx || wnIdx > waitIdx {
					t.Errorf("static weights wp_raw/w_raw must be prefetched before eg_pdl_wait()")
				}
			}

			// Host-emulator bit-exact check with NaN-poisoned OOB tail canaries.
			pad := 256
			subVals := make([]float64, tt.rows*tt.dim+pad)
			resVals := make([]float64, tt.rows*tt.dim+pad)
			wpVals := make([]float64, tt.dim+pad)
			wnVals := make([]float64, tt.dim+pad)
			for i := range subVals {
				if i < tt.rows*tt.dim {
					subVals[i] = float64(BF16.Round(float32(math.Sin(float64(i)*0.13)*2.5 + 0.1)))
					resVals[i] = float64(BF16.Round(float32(math.Cos(float64(i)*0.07)*1.7 - 0.2)))
				} else {
					subVals[i] = math.NaN()
					resVals[i] = math.NaN()
				}
			}
			for i := range wpVals {
				if i < tt.dim {
					wpVals[i] = float64(BF16.Round(float32(1.0 + 0.2*math.Sin(float64(i)*0.11))))
					wnVals[i] = float64(BF16.Round(float32(1.0 + 0.15*math.Cos(float64(i)*0.17))))
				} else {
					wpVals[i] = math.NaN()
					wnVals[i] = math.NaN()
				}
			}
			const canaryVal = 42.5
			resOutInit := make([]float64, tt.rows*tt.dim+pad)
			normOutInit := make([]float64, tt.rows*tt.dim+pad)
			for i := range resOutInit {
				resOutInit[i] = canaryVal
				normOutInit[i] = canaryVal
			}
			bufs := map[string]typed{
				"sub":          {BF16, subVals},
				"residual":     {BF16, resVals},
				"w_post":       {BF16, wpVals},
				"w_next":       {BF16, wnVals},
				"residual_out": {BF16, resOutInit},
				"norm_out":     {BF16, normOutInit},
			}
			got, want := runRowKernel(t, *plan.Kernels[0].Row, tt.rows, bufs)
			agree(t, "residual_out_vs_ref", BF16, got["residual_out"][:tt.rows*tt.dim], want["residual_out"][:tt.rows*tt.dim])
			agree(t, "norm_out_vs_ref", BF16, got["norm_out"][:tt.rows*tt.dim], want["norm_out"][:tt.rows*tt.dim])
			for row := 0; row < tt.rows; row++ {
				subRow := make([]float32, tt.dim)
				for c := 0; c < tt.dim; c++ {
					subRow[c] = float32(subVals[row*tt.dim+c])
				}
				postBF := fi0618Step(subRow, wpVals, tt.dim, tt.wantBlocks, tt.epsPost, tt.wantPow2)
				resBF := make([]float32, tt.dim)
				for c := 0; c < tt.dim; c++ {
					resBF[c] = BF16.Round(float32(resVals[row*tt.dim+c]) + postBF[c])
					if got["residual_out"][row*tt.dim+c] != float64(resBF[c]) {
						t.Fatalf("row %d col %d residual_out=%g want exact %g", row, c, got["residual_out"][row*tt.dim+c], resBF[c])
					}
				}
				normBF := fi0618Step(resBF, wnVals, tt.dim, tt.wantBlocks, tt.epsNext, tt.wantPow2)
				for c := 0; c < tt.dim; c++ {
					if got["norm_out"][row*tt.dim+c] != float64(normBF[c]) {
						t.Fatalf("row %d col %d norm_out=%g want exact %g", row, c, got["norm_out"][row*tt.dim+c], normBF[c])
					}
				}
			}
			for idx := tt.rows * tt.dim; idx < len(resOutInit); idx++ {
				if got["residual_out"][idx] != canaryVal || got["norm_out"][idx] != canaryVal {
					t.Fatalf("OOB write past last row at idx %d: res=%g norm=%g", idx, got["residual_out"][idx], got["norm_out"][idx])
				}
			}
		})
	}
}
