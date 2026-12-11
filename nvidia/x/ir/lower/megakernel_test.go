package lower

import (
	"bytes"
	"encoding/binary"
	"errors"
	"fmt"
	nvrtc "github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"math"
	"math/rand/v2"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/internal/testdeadline"
	cudahostemu "github.com/tmc/lib/nvidia/x/nn/hostemu"
	"github.com/tmc/lib/nvidia/x/obs/iket"
	tilemega "github.com/tmc/lib/nvidia/x/tile/mega"
)

func u64Bytes(v []uint64) []byte {
	b := make([]byte, 8*len(v))
	for i, x := range v {
		binary.LittleEndian.PutUint64(b[8*i:], x)
	}
	return b
}

func bytesU64(b []byte) []uint64 {
	v := make([]uint64, len(b)/8)
	for i := range v {
		v[i] = binary.LittleEndian.Uint64(b[8*i:])
	}
	return v
}

// TestReadyPrimitivesEmulated tests PackReadyWord, UnpackReadyWord, and the
// ReadyPrelude device helpers (eg_ready_signal, eg_ready_wait) across
// consecutive epochs 1, 2, 3 without resetting the ready counter array.
func TestReadyPrimitivesEmulated(t *testing.T) {
	for _, tc := range []struct {
		epoch, count uint32
	}{
		{1, 1},
		{2, 64},
		{3, 255},
		{1000, 4096},
	} {
		w := PackReadyWord(tc.epoch, tc.count)
		gotEpoch, gotCount := UnpackReadyWord(w)
		if gotEpoch != tc.epoch || gotCount != tc.count {
			t.Fatalf("UnpackReadyWord(PackReadyWord(%d, %d)) = (%d, %d)", tc.epoch, tc.count, gotEpoch, gotCount)
		}
	}

	src := ReadyPrelude + (`
` + nvrtc.KernelAttr + ` void ready_pipe(const float* in, float* mid, float* out, unsigned long long* ready, unsigned int epoch) {
    const int bid = blockIdx.x, tid = threadIdx.x;
    if (bid < 4) {
        mid[bid * 32 + tid] = in[bid * 32 + tid] * (float)epoch + 1.0f;
        __syncthreads();
        if (tid == 0) {
            EG_READY_STAGE(&ready[0], epoch, 4, mid, 4 * 32 * sizeof(float));
            eg_ready_signal(&ready[0], epoch, 1);
        }
        return;
    }
    unsigned cause = 0u;
    if (tid == 0) {
        cause = eg_ready_wait(&ready[0], epoch, 4, eg_ready_abort(ready, 1));
    }
    if (eg_ready_gate(cause) != 0u) return;
    const int cid = bid - 4;
    out[cid * 64 + tid] = mid[cid * 64 + tid] + 10.0f;
    out[cid * 64 + 32 + tid] = mid[cid * 64 + 32 + tid] + 10.0f;
}
`)
	in := make([]float32, 128)
	for i := range in {
		in[i] = float32(i + 1)
	}
	// Run 3 epochs back to back in one host program without zeroing ready between calls.
	launch := strings.Join([]string{
		"eg_emu_launch(dim3(6), dim3(32), 0, ready_pipe, in1, mid, out1, ready, 1u)",
		"eg_emu_launch(dim3(6), dim3(32), 0, ready_pipe, in2, mid, out2, ready, 2u)",
		"eg_emu_launch(dim3(6), dim3(32), 0, ready_pipe, in3, mid, out3, ready, 3u)",
	}, ";\n    ")
	in2 := make([]float32, 128)
	in3 := make([]float32, 128)
	for i := range in {
		in2[i] = float32(2*i + 3)
		in3[i] = float32(3*i - 5)
	}
	res := runEmu(t, src, launch,
		emuBuf{"in1", "float", f32Bytes(in)},
		emuBuf{"in2", "float", f32Bytes(in2)},
		emuBuf{"in3", "float", f32Bytes(in3)},
		emuBuf{"mid", "float", poison(4 * 128)},
		emuBuf{"out1", "float", poison(4 * 128)},
		emuBuf{"out2", "float", poison(4 * 128)},
		emuBuf{"out3", "float", poison(4 * 128)},
		emuBuf{"ready", "unsigned long long", make([]byte, 16)},
	)
	for ep, tc := range []struct {
		name string
		in   []float32
	}{
		{"out1", in},
		{"out2", in2},
		{"out3", in3},
	} {
		epoch := float32(ep + 1)
		got := bytesF32(res[tc.name])
		for i, v := range got {
			want := tc.in[i]*epoch + 1.0 + 10.0
			if v != want {
				t.Fatalf("epoch %d %s[%d] = %g, want %g", ep+1, tc.name, i, v, want)
			}
		}
	}
	gotReady := bytesU64(res["ready"])
	if want := PackReadyWord(3, 4); gotReady[0] != want {
		t.Fatalf("ready[0] after 3 epochs = %#x, want %#x", gotReady[0], want)
	}
}

// runMegakernelEpochs runs m across consecutive epochs (1..len(envs)) in a
// single host program, reusing the same ready counter buffer without zeroing it
// between epochs, and returns each epoch's output and the final ready words.
func runMegakernelEpochs(t *testing.T, m Megakernel, envs []map[string]Value, flags ...string) ([][]float64, []uint64, error) {
	t.Helper()
	src, err := m.Source()
	if err != nil {
		t.Fatal(err)
	}
	return runMegakernelSourceEpochs(t, m, src, envs, flags...)
}

func runMegakernelSourceEpochs(t *testing.T, m Megakernel, src string, envs []map[string]Value, flags ...string) ([][]float64, []uint64, error) {
	t.Helper()
	var cbufs []cudahostemu.Buffer
	var launches []string

	// Shared temps and ready buffer (allocated once, never reset between epochs).
	for _, tmp := range m.Temps {
		raw := poison(size(tmp.Shape) * tmp.DType.Bits() / 8)
		cbufs = append(cbufs, cudahostemu.Buffer{Name: tmp.Name, CType: tmp.DType.cType(), Data: raw})
	}
	cbufs = append(cbufs, cudahostemu.Buffer{
		Name:  "ready",
		CType: "unsigned long long",
		Data:  make([]byte, m.ReadyBytes()),
	})

	for epIdx, env := range envs {
		epoch := epIdx + 1
		var args []string
		for _, in := range m.Inputs {
			bname := fmt.Sprintf("%s_ep%d", in.Name, epoch)
			cbufs = append(cbufs, cudahostemu.Buffer{
				Name:  bname,
				CType: in.DType.cType(),
				Data:  typed{in.DType, env[in.Name].Data}.bytes(),
			})
			args = append(args, bname)
		}
		for _, tmp := range m.Temps {
			args = append(args, tmp.Name)
		}
		outName := fmt.Sprintf("%s_ep%d", m.Output.Name, epoch)
		cbufs = append(cbufs, cudahostemu.Buffer{
			Name:  outName,
			CType: m.Output.DType.cType(),
			Data:  poison(size(m.Output.Shape) * m.Output.DType.Bits() / 8),
		})
		args = append(args, outName, "ready", fmt.Sprintf("%du", epoch), "nullptr")
		launches = append(launches, fmt.Sprintf("%s_run(%s)", m.Name, strings.Join(args, ", ")))
	}

	res, err := runProgram(t, cudahostemu.Program{
		Source:  src,
		Launch:  strings.Join(launches, ";\n    "),
		Buffers: cbufs,
		Flags:   flags,
	})
	if err != nil {
		return nil, nil, err
	}
	outs := make([][]float64, len(envs))
	for epIdx := range envs {
		outName := fmt.Sprintf("%s_ep%d", m.Output.Name, epIdx+1)
		outs[epIdx] = decode(m.Output.DType, res[outName])
	}
	return outs, bytesU64(res["ready"]), nil
}

// TestMegakernelSkinnyGEMMThenRow tests a fused persistent megakernel for
// SkinnyGEMM -> RowKernel (QKV projection followed by per-head RMSNorm +
// sigmoid gate) across 3 consecutive epochs reusing the same ready buffer
// without zeroing between calls.
func TestMegakernelSkinnyGEMMThenRow(t *testing.T) {
	const (
		tokens = 2
		kDim   = 256
		nOut   = 256 // 2 heads of 64 q + 2 heads of 64 gate
	)
	b := NewBuilder()
	x := b.Input("x", BF16, tokens, kDim)
	w := b.Input("w", BF16, nOut, kDim)
	qkv := b.MatMul(x, w)
	q := b.Reshape(b.Slice(qkv, 0, 128), tokens, 2, 64)
	ss := b.ReduceSum(b.Map(MustLambda("(mul $0 $0)"), q))
	norm := b.Map(MustLambda("(mul $0 (rsqrt (add (div $1 64) 1e-5)))"), q, ss)
	gate := b.Reshape(b.Slice(qkv, 128, 128), tokens, 2, 64)
	root := b.Map(MustLambda("(mul $0 (sigmoid $1))"), norm, gate)

	expr, err := Optimize(b.G, root)
	if err != nil {
		t.Fatal(err)
	}
	plan, err := Compile(expr, "qkv_norm", BF16)
	if err != nil {
		t.Fatal(err)
	}
	if len(plan.Kernels) != 2 || plan.Kernels[0].GEMM == nil || plan.Kernels[1].Row == nil {
		t.Fatalf("plan has %d kernels, want [SkinnyGEMM, RowKernel]", len(plan.Kernels))
	}

	mega, err := plan.Megakernel("qkv_norm_mega")
	if err != nil {
		t.Fatal(err)
	}
	if len(mega.Stages) != 2 {
		t.Fatalf("megakernel has %d stages, want 2", len(mega.Stages))
	}
	if mega.EpochSlot() != 1 {
		t.Fatalf("EpochSlot = %d, want 1", mega.EpochSlot())
	}
	if mega.ReadyWords() != 3 {
		t.Fatalf("ReadyWords = %d, want 3", mega.ReadyWords())
	}

	r := rand.New(rand.NewPCG(21, 22))
	envs := make([]map[string]Value, 3)
	for i := range envs {
		envs[i] = randEnv(r,
			Tensor{"x", BF16, []int{tokens, kDim}},
			Tensor{"w", BF16, []int{nOut, kDim}},
		)
	}

	outs, readyWords, err := runMegakernelEpochs(t, mega, envs)
	if err != nil {
		t.Fatal(err)
	}
	for ep, env := range envs {
		want, err := Eval(expr, env)
		if err != nil {
			t.Fatal(err)
		}
		agree(t, fmt.Sprintf("epoch_%d_eval", ep+1), BF16, outs[ep], roundAll(BF16, want.Data))
		planOut := runPlan(t, plan, env)
		agree(t, fmt.Sprintf("epoch_%d_plan", ep+1), BF16, outs[ep], planOut)
	}
	wantWord := PackReadyWord(3, uint32(mega.Stages[0].Blocks))
	if readyWords[0] != wantWord {
		t.Fatalf("ready[0] = %#x, want %#x", readyWords[0], wantWord)
	}
}

// TestMegakernelRowThenSkinnyGEMM tests a fused persistent megakernel for
// RowKernel (pre-norm with gain) -> SkinnyGEMM across 3 consecutive epochs
// reusing the same ready buffer without zeroing between calls.
func TestMegakernelRowThenSkinnyGEMM(t *testing.T) {
	const (
		tokens = 3
		dModel = 256
		nOut   = 32
	)
	b := NewBuilder()
	x := b.Input("x", F32, tokens, dModel)
	gain := b.Input("gain", BF16, dModel)
	w := b.Input("w", BF16, nOut, dModel)
	bias := b.Input("bias", F32, nOut)

	ss := b.ReduceSum(b.Map(MustLambda("(mul $0 $0)"), x))
	normed := b.Map(MustLambda("(mul (mul $0 (rsqrt (add (div $1 256) 1e-5))) (add 1 $2))"), x, ss, gain)
	normedBF16 := b.Cast(BF16, normed)
	mm := b.MatMul(normedBF16, w)
	root := b.Map(MustLambda("(silu (add $0 $1))"), mm, bias)

	expr, err := Optimize(b.G, root)
	if err != nil {
		t.Fatal(err)
	}
	plan, err := Compile(expr, "prenorm_proj", F32)
	if err != nil {
		t.Fatal(err)
	}
	if len(plan.Kernels) != 2 || plan.Kernels[0].Row == nil || plan.Kernels[1].GEMM == nil {
		t.Fatalf("plan has %d kernels, want [RowKernel, SkinnyGEMM]", len(plan.Kernels))
	}

	mega, err := plan.Megakernel("prenorm_proj_mega")
	if err != nil {
		t.Fatal(err)
	}
	if len(mega.Stages) != 2 {
		t.Fatalf("megakernel has %d stages, want 2", len(mega.Stages))
	}

	r := rand.New(rand.NewPCG(31, 32))
	envs := make([]map[string]Value, 3)
	for i := range envs {
		envs[i] = randEnv(r,
			Tensor{"x", F32, []int{tokens, dModel}},
			Tensor{"gain", BF16, []int{dModel}},
			Tensor{"w", BF16, []int{nOut, dModel}},
			Tensor{"bias", F32, []int{nOut}},
		)
	}

	outs, readyWords, err := runMegakernelEpochs(t, mega, envs)
	if err != nil {
		t.Fatal(err)
	}
	for ep, env := range envs {
		want, err := Eval(expr, env)
		if err != nil {
			t.Fatal(err)
		}
		agree(t, fmt.Sprintf("epoch_%d_eval", ep+1), F32, outs[ep], want.Data)
		planOut := runPlan(t, plan, env)
		agree(t, fmt.Sprintf("epoch_%d_plan", ep+1), F32, outs[ep], planOut)
	}
	wantWord := PackReadyWord(3, uint32(mega.Stages[0].Blocks))
	if readyWords[0] != wantWord {
		t.Fatalf("ready[0] = %#x, want %#x", readyWords[0], wantWord)
	}
}

// TestMegakernelTileGEMMSumSqThenExpertSum tests fusing TileGEMM(SumSq) ->
// ExpertSum into a persistent megakernel across 3 consecutive epochs reusing
// the same ready buffer without zeroing between calls.
func TestMegakernelTileGEMMSumSqThenExpertSum(t *testing.T) {
	const (
		tokens, local  = 3, 2
		width, dExpert = 64, 64
		kRoutes        = 2
		routedRows     = tokens * kRoutes
	)
	down := TileGEMM{
		Name:     "moe_down",
		N:        width,
		K:        dExpert,
		Weight:   WeightBF16,
		Out:      BF16,
		BM:       64,
		BN:       64,
		Grouped:  true,
		SumSq:    true,
		Epilogue: MustLambda("(mul $0 (add 1 $1))"),
		Extras:   []Operand{{"post_w", BF16, PerCol}},
	}
	esum := ExpertSum{
		Name:  "moe_esum",
		Width: width,
		K:     kRoutes,
		Y:     BF16,
		Out:   F32,
		Eps:   1e-8,
	}
	plan := &Plan{
		Name: "moe_down_sum",
		Inputs: []Tensor{
			{"inter", BF16, []int{routedRows, dExpert}},
			{"w2", BF16, []int{local, width, dExpert}},
			{"offsets", I32, []int{local + 1}},
			{"post_w", BF16, []int{width}},
			{"slots", I32, []int{routedRows}},
			{"weights", F32, []int{tokens, kRoutes}},
		},
		Temps: []Tensor{
			{"y", BF16, []int{routedRows, width}},
			{"ss", F32, []int{routedRows, width / 32}},
		},
		Output: Tensor{"out", F32, []int{tokens, width}},
		Kernels: []PlanKernel{
			{
				Tile:    &down,
				M:       routedRows,
				MaxRows: routedRows,
				Experts: local,
				Args:    []string{"inter", "w2", "offsets", "post_w", "y", "ss"},
			},
			{
				ExpertSum: &esum,
				Rows:      tokens,
				Args:      []string{"y", "ss", "slots", "weights", "out"},
			},
		},
	}

	mega, err := plan.Megakernel("moe_down_sum_mega")
	if err != nil {
		t.Fatal(err)
	}
	if mega.SharedBytes() != down.SharedBytes() {
		t.Fatalf("SharedBytes = %d, want %d", mega.SharedBytes(), down.SharedBytes())
	}

	r := rand.New(rand.NewPCG(41, 42))
	envs := make([]map[string]Value, 3)
	for i := range envs {
		env := randEnv(r,
			Tensor{"inter", BF16, []int{routedRows, dExpert}},
			Tensor{"w2", BF16, []int{local, width, dExpert}},
			Tensor{"post_w", BF16, []int{width}},
		)
		env["offsets"] = Value{Shape: []int{local + 1}, Data: []float64{0, 3, 6}}
		env["slots"] = Value{Shape: []int{routedRows}, Data: []float64{0, 3, -1, 1, 4, 2}}
		env["weights"] = Value{Shape: []int{tokens, kRoutes}, Data: []float64{0.6, 0.4, 0.0, 1.0, 0.25, 0.75}}
		envs[i] = env
	}

	outs, readyWords, err := runMegakernelEpochs(t, mega, envs)
	if err != nil {
		t.Fatal(err)
	}
	for ep, env := range envs {
		planOut := runPlan(t, plan, env)
		agree(t, fmt.Sprintf("moe_epoch_%d", ep+1), F32, outs[ep], planOut)
	}
	wantWord := PackReadyWord(3, uint32(mega.Stages[0].Blocks))
	if readyWords[0] != wantWord {
		t.Fatalf("ready[0] = %#x, want %#x", readyWords[0], wantWord)
	}
}

// TestMegakernelMutations verifies that skipping eg_ready_wait
// (-DEG_NO_READY_WAIT) or corrupting the expected producer count or epoch in
// eg_ready_wait causes the emulator test to fail (reading NaN-poisoned
// intermediate rows or failing the ready wait check).
func TestMegakernelMutations(t *testing.T) {
	b := NewBuilder()
	x := b.Input("x", BF16, 2, 256)
	w := b.Input("w", BF16, 64, 256)
	y := b.MatMul(x, w)
	ss := b.ReduceSum(b.Map(MustLambda("(mul $0 $0)"), y))
	root := b.Map(MustLambda("(mul $0 (rsqrt (add (div $1 64) 1e-5)))"), y, ss)

	expr, err := Optimize(b.G, root)
	if err != nil {
		t.Fatal(err)
	}
	plan, err := Compile(expr, "mut", F32)
	if err != nil {
		t.Fatal(err)
	}
	mega, err := plan.Megakernel("mut_mega")
	if err != nil {
		t.Fatal(err)
	}
	baseSrc, err := mega.Source()
	if err != nil {
		t.Fatal(err)
	}
	need := mega.Stages[0].Blocks

	r := rand.New(rand.NewPCG(51, 52))
	envs := []map[string]Value{
		randEnv(r, Tensor{"x", BF16, []int{2, 256}}, Tensor{"w", BF16, []int{64, 256}}),
		randEnv(r, Tensor{"x", BF16, []int{2, 256}}, Tensor{"w", BF16, []int{64, 256}}),
	}

	// Control: unmodified megakernel succeeds and produces no NaNs.
	ctrlOuts, _, err := runMegakernelSourceEpochs(t, mega, baseSrc, envs)
	if err != nil {
		t.Fatalf("control megakernel failed: %v", err)
	}
	for ep, out := range ctrlOuts {
		for i, v := range out {
			if math.IsNaN(v) {
				t.Fatalf("control epoch %d out[%d] is NaN", ep+1, i)
			}
		}
	}

	// Mutation 1: -DEG_NO_READY_WAIT skips eg_ready_wait, so consumer reads
	// NaN-poisoned intermediate rows from mut_t1.
	t.Run("EG_NO_READY_WAIT", func(t *testing.T) {
		parallelTest(t)
		outs, _, err := runMegakernelSourceEpochs(t, mega, baseSrc, envs, "-DEG_NO_READY_WAIT")
		if err != nil {
			return // loud failure is also acceptable
		}
		nans := 0
		for _, out := range outs {
			for _, v := range out {
				if math.IsNaN(v) {
					nans++
				}
			}
		}
		if nans == 0 {
			t.Fatal("EG_NO_READY_WAIT produced no NaNs; expected poisoned intermediate rows")
		}
	})

	// Mutation 2: corrupted need count (need + 1) exceeds producer
	// signals. The wait ends at its deadline, raises the cause in the abort
	// word, and the consumer stage returns without writing its output.
	t.Run("corrupted_need_too_high", func(t *testing.T) {
		parallelTest(t)
		orig := fmt.Sprintf("eg_ready_wait(&ready[0], epoch, %d, eg_abort);", need)
		mut := fmt.Sprintf("eg_ready_wait(&ready[0], epoch, %d, eg_abort);", need+1)
		if !strings.Contains(baseSrc, orig) {
			t.Fatalf("missing %q in source", orig)
		}
		msrc := strings.Replace(baseSrc, orig, mut, 1)
		outs, ready, err := runMegakernelSourceEpochs(t, mega, msrc, envs[:1])
		if err != nil {
			t.Fatalf("corrupted need+1: %v; want the wait to end at its deadline", err)
		}
		if got := uint32(ready[mega.AbortSlot()]); got != tilemega.AbortDeadline {
			t.Fatalf("abort word = %d, want stepdesc.AbortDeadline (%d)", got, tilemega.AbortDeadline)
		}
		for i, v := range outs[0] {
			if !math.IsNaN(v) {
				t.Fatalf("out[%d] = %g after the consumer's wait timed out; want the poison left in place", i, v)
			}
		}
	})

	// Mutation 3: corrupted need count (need - 1) waits for fewer producers than stage 0 launches.
	t.Run("corrupted_need_too_low", func(t *testing.T) {
		parallelTest(t)
		orig := fmt.Sprintf("eg_ready_wait(&ready[0], epoch, %d, eg_abort);", need)
		mut := fmt.Sprintf("eg_ready_wait(&ready[0], epoch, %d, eg_abort);", need-1)
		if !strings.Contains(baseSrc, orig) {
			t.Fatalf("missing %q in source", orig)
		}
		msrc := strings.Replace(baseSrc, orig, mut, 1)
		_, _, err := runMegakernelSourceEpochs(t, mega, msrc, envs[:1])
		if err == nil {
			t.Fatal("corrupted need-1 succeeded; expected need < expected error")
		}
	})

	// Mutation 4: waiting on stale epoch 1 during epoch 2 leaves epoch 2's
	// intermediate buffer poisoned with NaN.
	t.Run("stale_epoch_wait", func(t *testing.T) {
		parallelTest(t)
		orig := fmt.Sprintf("eg_ready_wait(&ready[0], epoch, %d, eg_abort);", need)
		mut := fmt.Sprintf("eg_ready_wait(&ready[0], 1u, %d, eg_abort);", need)
		if !strings.Contains(baseSrc, orig) {
			t.Fatalf("missing %q in source", orig)
		}
		msrc := strings.Replace(baseSrc, orig, mut, 1)
		outs, _, err := runMegakernelSourceEpochs(t, mega, msrc, envs)
		if err != nil {
			return
		}
		// Epoch 2 must read NaN because it waited on stale epoch 1 instead of epoch 2.
		nans := 0
		for _, v := range outs[1] {
			if math.IsNaN(v) {
				nans++
			}
		}
		if nans == 0 {
			t.Fatal("stale epoch wait in epoch 2 produced no NaNs")
		}
	})
}

func TestMegakernelErrors(t *testing.T) {
	if _, err := (*Plan)(nil).Megakernel("x"); err == nil {
		t.Error("nil plan: expected error")
	}
	if _, err := (&Plan{Name: "p"}).Megakernel("x"); err == nil {
		t.Error("empty plan: expected error")
	}
	validRow := RowKernel{
		Name:    "rk",
		D:       64,
		Inputs:  []RowTensor{{Name: "x", DType: F32, Kind: RowData}},
		Values:  []RowValue{{Name: "v", Body: Identity, Args: []string{"x"}}},
		Outputs: []RowTensor{{Name: "y", DType: F32, Kind: RowData, Value: "v"}},
	}
	p := &Plan{
		Name:    "p",
		Inputs:  []Tensor{{"x", F32, []int{2, 64}}},
		Output:  Tensor{"y", F32, []int{2, 64}},
		Kernels: []PlanKernel{{Row: &validRow, Rows: 2, Args: []string{"x", "y"}}},
	}
	if _, err := p.Megakernel("eg_reserved"); err == nil {
		t.Error("bad megakernel name: expected error")
	}
	clusterRow := validRow
	clusterRow.D = 2048
	clusterRow.Cluster = true
	pCluster := &Plan{
		Name:    "pc",
		Kernels: []PlanKernel{{Row: &clusterRow, Rows: 2, Args: []string{"x", "y"}}},
	}
	if _, err := pCluster.Megakernel("pc_mega"); err == nil {
		t.Error("cluster row stage: expected error")
	}
	pAttn := &Plan{
		Name:    "pa",
		Kernels: []PlanKernel{{Attention: &PagedAttention{Hq: 16, Hkv: 2}}},
	}
	if _, err := pAttn.Megakernel("pa_mega"); err == nil {
		t.Error("attention stage: expected error")
	}
	if _, _, err := (Megakernel{}).LineInfoCUDA(); err == nil {
		t.Error("empty megakernel LineInfoCUDA: expected error")
	}
	if _, _, err := (Megakernel{}).LineInfoSource(); err == nil {
		t.Error("empty megakernel LineInfoSource: expected error")
	}
}

func TestMegakernelLineInfoAttribution(t *testing.T) {
	b := NewBuilder()
	x := b.Input("x", BF16, 2, 256)
	w := b.Input("w", BF16, 64, 256)
	y := b.MatMul(x, w)
	ss := b.ReduceSum(b.Map(MustLambda("(mul $0 $0)"), y))
	root := b.Map(MustLambda("(mul $0 (rsqrt (add (div $1 64) 1e-5)))"), y, ss)

	expr, err := Optimize(b.G, root)
	if err != nil {
		t.Fatal(err)
	}
	plan, err := Compile(expr, "lineinfo_proj", BF16)
	if err != nil {
		t.Fatal(err)
	}
	mega, err := plan.Megakernel("lineinfo_proj_mega")
	if err != nil {
		t.Fatal(err)
	}

	labels := mega.StageFileLabels()
	if got := labels[mega.Name+".cu"]; got != mega.Name {
		t.Fatalf("StageFileLabels[%q] = %q, want %q", mega.Name+".cu", got, mega.Name)
	}
	for _, st := range mega.Stages {
		if got := labels[st.Name+".cu"]; got != st.Name {
			t.Fatalf("StageFileLabels[%q] = %q, want %q", st.Name+".cu", got, st.Name)
		}
	}

	cudaSrc, cudaSpans, err := mega.LineInfoCUDA()
	if err != nil {
		t.Fatal(err)
	}
	fullSrc, fullSpans, err := mega.LineInfoSource()
	if err != nil {
		t.Fatal(err)
	}

	for _, tc := range []struct {
		name  string
		src   string
		spans []StageLineSpan
	}{
		{"LineInfoCUDA", cudaSrc, cudaSpans},
		{"LineInfoSource", fullSrc, fullSpans},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if len(tc.spans) != len(mega.Stages) {
				t.Fatalf("len(spans) = %d, want %d", len(tc.spans), len(mega.Stages))
			}
			lines := strings.Split(tc.src, "\n")
			for i, sp := range tc.spans {
				st := mega.Stages[i]
				wantFile := st.Name + ".cu"
				if sp.StageIndex != i || sp.StageName != st.Name || sp.File != wantFile {
					t.Fatalf("span[%d] = %+v, want StageIndex=%d StageName=%q File=%q", i, sp, i, st.Name, wantFile)
				}
				if sp.StartLine < 2 || sp.EndLine < sp.StartLine || sp.EndLine > len(lines) {
					t.Fatalf("span[%d] lines [%d, %d] out of range 1..%d", i, sp.StartLine, sp.EndLine, len(lines))
				}
				wantLineDirective := fmt.Sprintf("#line 1 %q", wantFile)
				if got := lines[sp.StartLine-2]; got != wantLineDirective {
					t.Errorf("line before StartLine (%d) = %q, want %q", sp.StartLine-1, got, wantLineDirective)
				}
				wantDecl := "EG_DEV void " + st.Name + "_dev("
				if got := lines[sp.StartLine-1]; !strings.HasPrefix(got, wantDecl) {
					t.Errorf("StartLine (%d) = %q, want prefix %q", sp.StartLine, got, wantDecl)
				}
				if got := lines[sp.EndLine-1]; got != "}" {
					t.Errorf("EndLine (%d) = %q, want %q", sp.EndLine, got, "}")
				}
			}
			wantEntryDirective := fmt.Sprintf(("#line 1 %q\n" + nvrtc.KernelAttr + " void __launch_bounds__(256) %s("), mega.Name+".cu", mega.Name)
			if !strings.Contains(tc.src, wantEntryDirective) {
				t.Errorf("missing entry #line directive %q", wantEntryDirective)
			}
		})
	}

	// Verify #line-annotated translation unit compiles and matches Source() across epochs.
	r := rand.New(rand.NewPCG(71, 72))
	envs := []map[string]Value{
		randEnv(r, Tensor{"x", BF16, []int{2, 256}}, Tensor{"w", BF16, []int{64, 256}}),
		randEnv(r, Tensor{"x", BF16, []int{2, 256}}, Tensor{"w", BF16, []int{64, 256}}),
	}
	wantOuts, wantReady, err := runMegakernelEpochs(t, mega, envs)
	if err != nil {
		t.Fatal(err)
	}
	gotOuts, gotReady, err := runMegakernelSourceEpochs(t, mega, fullSrc, envs)
	if err != nil {
		t.Fatalf("LineInfoSource execution failed: %v", err)
	}
	for ep := range envs {
		agree(t, fmt.Sprintf("lineinfo_epoch_%d", ep+1), BF16, gotOuts[ep], wantOuts[ep])
	}
	if len(gotReady) != len(wantReady) || gotReady[0] != wantReady[0] {
		t.Fatalf("ready = %#x, want %#x", gotReady, wantReady)
	}
}

func TestMegakernelDeviceEpoch(t *testing.T) {
	b := NewBuilder()
	x := b.Input("x", BF16, 2, 256)
	w := b.Input("w", BF16, 64, 256)
	y := b.MatMul(x, w)
	ss := b.ReduceSum(b.Map(MustLambda("(mul $0 $0)"), y))
	root := b.Map(MustLambda("(mul $0 (rsqrt (add (div $1 64) 1e-5)))"), y, ss)

	expr, err := Optimize(b.G, root)
	if err != nil {
		t.Fatal(err)
	}
	plan, err := Compile(expr, "dev_epoch", BF16)
	if err != nil {
		t.Fatal(err)
	}
	mega, err := plan.Megakernel("dev_epoch_mega")
	if err != nil {
		t.Fatal(err)
	}
	if mega.EpochSlot() != 1 || mega.ReadyWords() != 3 {
		t.Fatalf("EpochSlot=%d ReadyWords=%d, want 1 and 3", mega.EpochSlot(), mega.ReadyWords())
	}
	src, err := mega.Source()
	if err != nil {
		t.Fatal(err)
	}
	grid, _ := mega.Grid()
	wantResolve := fmt.Sprintf("epoch = eg_ready_resolve_epoch(&ready[%d], epoch, %d);", mega.EpochSlot(), grid[0])
	if !strings.Contains(src, wantResolve) {
		t.Fatalf("missing %q in source", wantResolve)
	}

	// Launch 3 replays with epoch == 0u (as inside a replayed CUDA Graph).
	r := rand.New(rand.NewPCG(61, 62))
	envs := make([]map[string]Value, 3)
	for i := range envs {
		envs[i] = randEnv(r, Tensor{"x", BF16, []int{2, 256}}, Tensor{"w", BF16, []int{64, 256}})
	}

	var cbufs []cudahostemu.Buffer
	var launches []string
	for _, tmp := range mega.Temps {
		raw := poison(size(tmp.Shape) * tmp.DType.Bits() / 8)
		cbufs = append(cbufs, cudahostemu.Buffer{Name: tmp.Name, CType: tmp.DType.cType(), Data: raw})
	}
	cbufs = append(cbufs, cudahostemu.Buffer{
		Name:  "ready",
		CType: "unsigned long long",
		Data:  make([]byte, mega.ReadyBytes()),
	})
	for epIdx, env := range envs {
		ep := epIdx + 1
		var args []string
		for _, in := range mega.Inputs {
			bname := fmt.Sprintf("%s_ep%d", in.Name, ep)
			cbufs = append(cbufs, cudahostemu.Buffer{
				Name:  bname,
				CType: in.DType.cType(),
				Data:  typed{in.DType, env[in.Name].Data}.bytes(),
			})
			args = append(args, bname)
		}
		for _, tmp := range mega.Temps {
			args = append(args, tmp.Name)
		}
		outName := fmt.Sprintf("%s_ep%d", mega.Output.Name, ep)
		cbufs = append(cbufs, cudahostemu.Buffer{
			Name:  outName,
			CType: mega.Output.DType.cType(),
			Data:  poison(size(mega.Output.Shape) * mega.Output.DType.Bits() / 8),
		})
		args = append(args, outName, "ready", "0u", "nullptr")
		launches = append(launches, fmt.Sprintf("%s_run(%s)", mega.Name, strings.Join(args, ", ")))
	}

	res, err := runProgram(t, cudahostemu.Program{
		Source:  src,
		Launch:  strings.Join(launches, ";\n    "),
		Buffers: cbufs,
	})
	if err != nil {
		t.Fatalf("device-epoch megakernel failed: %v", err)
	}
	for ep, env := range envs {
		outName := fmt.Sprintf("%s_ep%d", mega.Output.Name, ep+1)
		got := decode(mega.Output.DType, res[outName])
		planOut := runPlan(t, plan, env)
		agree(t, fmt.Sprintf("epoch0_replay_%d", ep+1), BF16, got, planOut)
	}
	readyWords := bytesU64(res["ready"])
	if want := PackReadyWord(3, uint32(mega.Stages[0].Blocks)); readyWords[0] != want {
		t.Fatalf("ready[0] = %#x, want %#x", readyWords[0], want)
	}
	if wantTickets := uint64(3 * grid[0]); readyWords[mega.EpochSlot()] != wantTickets {
		t.Fatalf("ready[%d] = %d, want %d", mega.EpochSlot(), readyWords[mega.EpochSlot()], wantTickets)
	}
}

func runPlanSource(t *testing.T, p *Plan, env map[string]Value) []float64 {
	t.Helper()
	src, err := p.Source()
	if err != nil {
		t.Fatal(err)
	}
	var cbufs []cudahostemu.Buffer
	var args []string
	for _, in := range p.Inputs {
		cbufs = append(cbufs, cudahostemu.Buffer{
			Name:  in.Name,
			CType: in.DType.cType(),
			Data:  typed{in.DType, env[in.Name].Data}.bytes(),
		})
		args = append(args, in.Name)
	}
	for _, tmp := range p.Temps {
		cbufs = append(cbufs, cudahostemu.Buffer{
			Name:  tmp.Name,
			CType: tmp.DType.cType(),
			Data:  make([]byte, size(tmp.Shape)*tmp.DType.Bits()/8),
		})
		args = append(args, tmp.Name)
	}
	cbufs = append(cbufs, cudahostemu.Buffer{
		Name:  p.Output.Name,
		CType: p.Output.DType.cType(),
		Data:  poison(size(p.Output.Shape) * p.Output.DType.Bits() / 8),
	})
	args = append(args, p.Output.Name, "nullptr")
	res, err := runProgram(t, cudahostemu.Program{
		Source:  src,
		Launch:  fmt.Sprintf("%s_run(%s)", p.Name, strings.Join(args, ", ")),
		Buffers: cbufs,
	})
	if err != nil {
		t.Fatal(err)
	}
	return decode(p.Output.DType, res[p.Output.Name])
}

func TestMegakernelSkinnyMMA(t *testing.T) {
	const (
		m    = 16
		kDim = 128
		nOut = 64
	)
	mma := SkinnyMMA{
		Name:   "mma_proj",
		N:      nOut,
		K:      kDim,
		MaxM:   m,
		Out:    F32,
		SplitK: 1,
	}
	rk := RowKernel{
		Name:    "mma_scale",
		D:       nOut,
		Inputs:  []RowTensor{{Name: "in0", Buffer: "mid", DType: F32, Kind: RowData}},
		Values:  []RowValue{{Name: "v0", Body: MustLambda("(mul $0 0.5)"), Args: []string{"in0"}}},
		Outputs: []RowTensor{{Name: "out", DType: BF16, Kind: RowData, Value: "v0"}},
	}
	plan := &Plan{
		Name: "mma_plan",
		Inputs: []Tensor{
			{"x", BF16, []int{m, kDim}},
			{"w", BF16, []int{nOut, kDim}},
		},
		Temps:  []Tensor{{"mid", F32, []int{m, nOut}}},
		Output: Tensor{"out", BF16, []int{m, nOut}},
		Kernels: []PlanKernel{
			{MMA: &mma, M: m, Args: []string{"x", "w", "mid"}},
			{Row: &rk, Rows: m, Args: []string{"mid", "out"}},
		},
	}
	mega, err := plan.Megakernel("mma_plan_mega")
	if err != nil {
		t.Fatal(err)
	}
	if mega.Stages[0].Threads != 128 {
		t.Fatalf("stage 0 Threads = %d, want 128", mega.Stages[0].Threads)
	}
	cudaSrc, err := mega.CUDA()
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(cudaSrc, "if (threadIdx.x >= 128) return;") {
		t.Fatal("missing threadIdx.x >= 128 guard in SkinnyMMA stage")
	}
	if !strings.Contains(cudaSrc, `asm volatile("bar.sync 1, 128;" ::: "memory")`) {
		t.Fatal("missing bar.sync 1, 128 in SkinnyMMA stage")
	}

	r := rand.New(rand.NewPCG(73, 74))
	env := randEnv(r, plan.Inputs...)
	outs, _, err := runMegakernelEpochs(t, mega, []map[string]Value{env})
	if err != nil {
		t.Fatalf("SkinnyMMA megakernel failed: %v", err)
	}
	planOut := runPlanSource(t, plan, env)
	agree(t, "skinny_mma_mega", BF16, outs[0], planOut)
}

func TestMegakernelFullLayer(t *testing.T) {
	const (
		tokens   = 1
		h        = 256
		hq       = 4
		hkv      = 2
		dHead    = 64
		qDim     = hq * dHead
		kvDim    = hkv * dHead
		qkvDim   = qDim + 2*kvDim
		pageSize = 16
		maxPages = 2
		maxKeys  = 4
	)

	qkvGEMM := SkinnyGEMM{
		Name:         "layer_qkv",
		N:            qkvDim,
		K:            h,
		MaxM:         tokens,
		RowsPerBlock: 32,
		Weight:       WeightBF16,
		X:            BF16,
		Out:          BF16,
	}
	rope := QKNormRoPEKVAppend{
		Name:      "layer_rope_kv",
		NumHeads:  hq,
		KVHeads:   hkv,
		HeadDim:   dHead,
		RotaryDim: dHead,
		PageSize:  pageSize,
		MaxPages:  maxPages,
		DType:     BF16,
		QKNorm:    true,
		KVFP8:     true,
		Eps:       1e-5,
	}
	attn := PagedAttention{
		Name: "layer_attn",
		Hq:   hq,
		Hkv:  hkv,
		QLen: 1,
		Page: pageSize,
		Q:    BF16,
		Out:  BF16,
	}
	oProj := SkinnyGEMM{
		Name:         "layer_o_proj",
		N:            h,
		K:            qDim,
		MaxM:         tokens,
		RowsPerBlock: 32,
		Weight:       WeightBF16,
		X:            BF16,
		Out:          F32,
	}
	norm := RowKernel{
		Name: "layer_rmsnorm",
		D:    h,
		Inputs: []RowTensor{
			{Name: "in0", Buffer: "o_out", DType: F32, Kind: RowData},
			{Name: "in1", Buffer: "norm_w", DType: F32, Kind: ColVector},
		},
		Values: []RowValue{
			{Name: "v_sq", Body: MustLambda("(mul $0 $0)"), Args: []string{"in0"}},
			{Name: "r_ss", Reduce: "sum", Body: Identity, Args: []string{"v_sq"}},
			{Name: "v_out", Body: MustLambda("(mul (mul $0 (rsqrt (add (div $1 256) 1e-5))) $2)"), Args: []string{"in0", "r_ss", "in1"}},
		},
		Outputs: []RowTensor{
			{Name: "out", DType: BF16, Kind: RowData, Value: "v_out"},
		},
	}

	totalPages := 2
	kvCacheElems := totalPages * pageSize * hkv * dHead
	plan := &Plan{
		Name: "decoder_layer",
		Inputs: []Tensor{
			{"x", BF16, []int{tokens, h}},
			{"w_qkv", BF16, []int{qkvDim, h}},
			{"q_norm_w", BF16, []int{dHead}},
			{"k_norm_w", BF16, []int{dHead}},
			{"cos_sin", F32, []int{16, dHead}},
			{"positions", I32, []int{tokens}},
			{"seq_ids", I32, []int{tokens}},
			{"seqlens", I32, []int{tokens}},
			{"kv_positions", I32, []int{tokens}},
			{"page_table", I32, []int{tokens, maxPages}},
			{"k_scale", F32, []int{1}},
			{"v_scale", F32, []int{1}},
			{"w_o", BF16, []int{h, qDim}},
			{"norm_w", F32, []int{h}},
		},
		Temps: []Tensor{
			{"qkv_out", BF16, []int{tokens, qkvDim}},
			{"q_out", BF16, []int{tokens, qDim}},
			{"k_cache", E4M3, []int{kvCacheElems}},
			{"v_cache", E4M3, []int{kvCacheElems}},
			{"attn_out", BF16, []int{tokens, qDim}},
			{"attn_ws", E4M3, []int{64}},
			{"o_out", F32, []int{tokens, h}},
		},
		Output: Tensor{"out", BF16, []int{tokens, h}},
		Kernels: []PlanKernel{
			{
				GEMM: &qkvGEMM,
				M:    tokens,
				Args: []string{"x", "w_qkv", "qkv_out"},
			},
			{
				RoPE: &rope,
				M:    tokens,
				Args: []string{
					"qkv_out", "q_norm_w", "k_norm_w", "cos_sin",
					"positions", "seq_ids", "seqlens", "kv_positions", "page_table",
					"k_scale", "v_scale", "q_out", "k_cache", "v_cache",
				},
			},
			{
				Attention: &attn,
				Batch:     tokens,
				MaxKeys:   maxKeys,
				MaxPages:  maxPages,
				Args: []string{
					"q_out", "k_cache", "v_cache", "page_table",
					"seqlens", "k_scale", "v_scale", "attn_out", "attn_ws",
				},
			},
			{
				GEMM: &oProj,
				M:    tokens,
				Args: []string{"attn_out", "w_o", "o_out"},
			},
			{
				Row:  &norm,
				Rows: tokens,
				Args: []string{"o_out", "norm_w", "out"},
			},
		},
	}

	mega, err := plan.Megakernel("decoder_layer_mega")
	if err != nil {
		t.Fatalf("Megakernel: %v", err)
	}
	if len(mega.Stages) != 5 {
		t.Fatalf("len(mega.Stages) = %d, want 5", len(mega.Stages))
	}
	if mega.EpochSlot() != 4 || mega.ReadyWords() != 6 {
		t.Fatalf("EpochSlot=%d ReadyWords=%d, want 4 and 6", mega.EpochSlot(), mega.ReadyWords())
	}
	if mega.Stages[1].Threads != 128 || mega.Stages[2].Threads != 128 {
		t.Fatalf("RoPE/Attention Threads = (%d, %d), want (128, 128)", mega.Stages[1].Threads, mega.Stages[2].Threads)
	}
	if !slices.Contains(mega.Stages[2].WaitSlots, 1) {
		t.Fatalf("Attention WaitSlots = %v, want to contain stage 1 (RoPE)", mega.Stages[2].WaitSlots)
	}
	if !slices.Contains(mega.Stages[3].WaitSlots, 2) {
		t.Fatalf("o_proj WaitSlots = %v, want to contain stage 2 (Attention)", mega.Stages[3].WaitSlots)
	}

	cudaSrc, err := mega.CUDA()
	if err != nil {
		t.Fatalf("CUDA: %v", err)
	}
	if !strings.Contains(cudaSrc, `asm volatile("bar.sync 1, 128;" ::: "memory")`) {
		t.Fatal("missing bar.sync 1, 128 in CUDA source")
	}
	if strings.Count(cudaSrc, "if (threadIdx.x >= 128) return;") < 2 {
		t.Fatal("expected threadIdx.x >= 128 guard in both RoPE and Attention stages")
	}

	lineSrc, spans, err := mega.LineInfoSource()
	if err != nil {
		t.Fatalf("LineInfoSource: %v", err)
	}
	if len(spans) != 5 {
		t.Fatalf("len(spans) = %d, want 5", len(spans))
	}

	// Execute full-layer Plan vs persistent Megakernel in host emulator.
	r := rand.New(rand.NewPCG(95, 96))
	env := randEnv(r,
		Tensor{"x", BF16, []int{tokens, h}},
		Tensor{"w_qkv", BF16, []int{qkvDim, h}},
		Tensor{"q_norm_w", BF16, []int{dHead}},
		Tensor{"k_norm_w", BF16, []int{dHead}},
		Tensor{"cos_sin", F32, []int{16, dHead}},
		Tensor{"w_o", BF16, []int{h, qDim}},
		Tensor{"norm_w", F32, []int{h}},
	)
	env["positions"] = Value{Shape: []int{tokens}, Data: []float64{0}}
	env["seq_ids"] = Value{Shape: []int{tokens}, Data: []float64{0}}
	env["seqlens"] = Value{Shape: []int{tokens}, Data: []float64{1}}
	env["kv_positions"] = Value{Shape: []int{tokens}, Data: []float64{0}}
	env["page_table"] = Value{Shape: []int{tokens, maxPages}, Data: []float64{0, 1}}
	env["k_scale"] = Value{Shape: []int{1}, Data: []float64{1.0}}
	env["v_scale"] = Value{Shape: []int{1}, Data: []float64{1.0}}

	outs, readyWords, err := runMegakernelSourceEpochs(t, mega, lineSrc, []map[string]Value{env})
	if err != nil {
		t.Fatalf("full-layer megakernel execution failed: %v", err)
	}
	planOut := runPlanSource(t, plan, env)
	agree(t, "full_layer_megakernel", BF16, outs[0], planOut)
	for i := 0; i < 4; i++ {
		want := PackReadyWord(1, uint32(mega.Stages[i].Blocks))
		if readyWords[i] != want {
			t.Fatalf("ready[%d] = %#x, want %#x", i, readyWords[i], want)
		}
	}
}

func ExamplePlan_Megakernel() {
	b := NewBuilder()
	x := b.Input("x", BF16, 2, 256)
	w := b.Input("w", BF16, 64, 256)
	y := b.MatMul(x, w)
	ss := b.ReduceSum(b.Map(MustLambda("(mul $0 $0)"), y))
	root := b.Map(MustLambda("(mul $0 (rsqrt (add (div $1 64) 1e-5)))"), y, ss)
	expr, _ := Optimize(b.G, root)
	plan, _ := Compile(expr, "proj_norm", BF16)
	mega, _ := plan.Megakernel("proj_norm_mega")
	grid, block := mega.Grid()
	fmt.Println(len(mega.Stages), grid, block, mega.ReadyWords())
	// Output:
	// 2 [65 1 1] [256 1 1] 3
}

func runTracedMegakernelEpochs(t *testing.T, m Megakernel, src string, envs []map[string]Value, flags ...string) ([][]float64, []uint64, []byte, error) {
	t.Helper()
	var cbufs []cudahostemu.Buffer
	var launches []string

	for _, tmp := range m.Temps {
		raw := poison(size(tmp.Shape) * tmp.DType.Bits() / 8)
		cbufs = append(cbufs, cudahostemu.Buffer{Name: tmp.Name, CType: tmp.DType.cType(), Data: raw})
	}
	cbufs = append(cbufs, cudahostemu.Buffer{
		Name:  "ready",
		CType: "unsigned long long",
		Data:  make([]byte, m.ReadyBytes()),
	})
	profInit, err := iket.NewBuffer(m.IKETBufferConfig())
	if err != nil {
		return nil, nil, nil, err
	}
	cbufs = append(cbufs, cudahostemu.Buffer{
		Name:  "prof",
		CType: "unsigned char",
		Data:  profInit,
	})

	for epIdx, env := range envs {
		epoch := epIdx + 1
		var args []string
		for _, in := range m.Inputs {
			bname := fmt.Sprintf("%s_ep%d", in.Name, epoch)
			cbufs = append(cbufs, cudahostemu.Buffer{
				Name:  bname,
				CType: in.DType.cType(),
				Data:  typed{in.DType, env[in.Name].Data}.bytes(),
			})
			args = append(args, bname)
		}
		for _, tmp := range m.Temps {
			args = append(args, tmp.Name)
		}
		outName := fmt.Sprintf("%s_ep%d", m.Output.Name, epoch)
		cbufs = append(cbufs, cudahostemu.Buffer{
			Name:  outName,
			CType: m.Output.DType.cType(),
			Data:  poison(size(m.Output.Shape) * m.Output.DType.Bits() / 8),
		})
		args = append(args, outName, "ready", fmt.Sprintf("%du", epoch), "prof", "nullptr")
		launches = append(launches, fmt.Sprintf("%s_run(%s)", m.Name, strings.Join(args, ", ")))
	}

	res, err := runProgram(t, cudahostemu.Program{
		Source:  src,
		Launch:  strings.Join(launches, ";\n    "),
		Buffers: cbufs,
		Flags:   flags,
	})
	if err != nil {
		return nil, nil, nil, err
	}
	outs := make([][]float64, len(envs))
	for epIdx := range envs {
		outName := fmt.Sprintf("%s_ep%d", m.Output.Name, epIdx+1)
		outs[epIdx] = decode(m.Output.DType, res[outName])
	}
	return outs, bytesU64(res["ready"]), res["prof"], nil
}

func TestMegakernelIKETInstrumentation(t *testing.T) {
	const (
		tokens = 2
		kDim   = 256
		nOut   = 256
	)
	b := NewBuilder()
	x := b.Input("x", BF16, tokens, kDim)
	w := b.Input("w", BF16, nOut, kDim)
	qkv := b.MatMul(x, w)
	q := b.Reshape(b.Slice(qkv, 0, 128), tokens, 2, 64)
	ss := b.ReduceSum(b.Map(MustLambda("(mul $0 $0)"), q))
	norm := b.Map(MustLambda("(mul $0 (rsqrt (add (div $1 64) 1e-5)))"), q, ss)
	gate := b.Reshape(b.Slice(qkv, 128, 128), tokens, 2, 64)
	root := b.Map(MustLambda("(mul $0 (sigmoid $1))"), norm, gate)

	expr, err := Optimize(b.G, root)
	if err != nil {
		t.Fatal(err)
	}
	plan, err := Compile(expr, "qkv_norm", BF16)
	if err != nil {
		t.Fatal(err)
	}
	mega, err := plan.Megakernel("qkv_norm_mega")
	if err != nil {
		t.Fatal(err)
	}

	names, err := mega.IKETNames()
	if err != nil {
		t.Fatalf("IKETNames: %v", err)
	}
	for i, st := range mega.Stages {
		rname := st.RegionName()
		if rname == "" {
			t.Fatalf("stage %d empty RegionName", i)
		}
		id, ok := names.ID(rname)
		if !ok {
			t.Fatalf("stage %d region %q not in IKETNames", i, rname)
		}
		if id != uint16(i+1) {
			t.Fatalf("stage %d (%s) ID = %d, want %d (sequential from NewNames, not 500/600)", i, rname, id, i+1)
		}
	}

	src, spans, err := mega.InstrumentedSource()
	if err != nil {
		t.Fatalf("InstrumentedSource: %v", err)
	}
	if len(spans) != len(mega.Stages) {
		t.Fatalf("len(spans) = %d, want %d", len(spans), len(mega.Stages))
	}
	lines := strings.Split(src, "\n")
	for i, sp := range spans {
		if sp.StartLine < 1 || sp.EndLine > len(lines) || sp.StartLine > sp.EndLine {
			t.Fatalf("stage %d invalid span %+v (total lines %d)", i, sp, len(lines))
		}
		spanText := strings.Join(lines[sp.StartLine-1:sp.EndLine], "\n")
		if !strings.Contains(spanText, "iket_range_push") || !strings.Contains(spanText, "iket_range_pop") {
			t.Fatalf("stage %d (%s) #line span %d..%d missing iket_range_push/iket_range_pop:\n%s",
				i, sp.StageName, sp.StartLine, sp.EndLine, spanText)
		}
	}

	r := rand.New(rand.NewPCG(31, 32))
	env := randEnv(r,
		Tensor{"x", BF16, []int{tokens, kDim}},
		Tensor{"w", BF16, []int{nOut, kDim}},
	)
	outs, _, profBytes, err := runTracedMegakernelEpochs(t, mega, src, []map[string]Value{env})
	if err != nil {
		t.Fatalf("runTracedMegakernelEpochs: %v", err)
	}
	wantOut, err := Eval(expr, env)
	if err != nil {
		t.Fatal(err)
	}
	agree(t, "traced_megakernel", BF16, outs[0], wantOut.Data)

	info, err := mega.IKETLaunchInfo()
	if err != nil {
		t.Fatalf("IKETLaunchInfo: %v", err)
	}
	trace, err := iket.Decode(profBytes, info)
	if err != nil {
		t.Fatalf("Decode: %v", err)
	}
	if len(trace.Launches) != 1 {
		t.Fatalf("len(trace.Launches) = %d, want 1", len(trace.Launches))
	}
	launch := trace.Launches[0]

	type warpKey struct {
		cta  int
		warp int
	}
	countsByStage := make(map[string]map[warpKey]int)
	for _, st := range mega.Stages {
		countsByStage[st.RegionName()] = make(map[warpKey]int)
	}
	for _, rng := range launch.Ranges {
		rname := trace.StringTable[rng.RangeNameIdx]
		loc := trace.LocationTable[rng.PrimaryLocIdx()]
		countsByStage[rname][warpKey{cta: loc.CTAID[0], warp: loc.WarpID}]++
	}

	totalExpectedRanges := 0
	for i, st := range mega.Stages {
		rname := st.RegionName()
		activeWarps := st.Threads / 32
		wantStageRanges := st.Blocks * activeWarps
		totalExpectedRanges += wantStageRanges
		gotMap := countsByStage[rname]
		if len(gotMap) != wantStageRanges {
			t.Fatalf("stage %d (%s): got %d active warps with ranges, want %d (Blocks=%d, activeWarps=%d)",
				i, rname, len(gotMap), wantStageRanges, st.Blocks, activeWarps)
		}
		for cta := st.BlockBase; cta < st.BlockBase+st.Blocks; cta++ {
			for w := 0; w < activeWarps; w++ {
				if c := gotMap[warpKey{cta: cta, warp: w}]; c != 1 {
					t.Fatalf("stage %d (%s) cta=%d warp=%d: range count = %d, want 1", i, rname, cta, w, c)
				}
			}
		}
	}
	if len(launch.Ranges) != totalExpectedRanges {
		t.Fatalf("total decoded ranges = %d, want %d", len(launch.Ranges), totalExpectedRanges)
	}
	if len(launch.WarpLifetimes) != totalExpectedRanges {
		t.Fatalf("total warp lifetimes = %d, want %d", len(launch.WarpLifetimes), totalExpectedRanges)
	}
}

func TestMegakernelIKETDisableByteIdentical(t *testing.T) {
	b := NewBuilder()
	x := b.Input("x", BF16, 2, 256)
	w := b.Input("w", BF16, 64, 256)
	y := b.MatMul(x, w)
	ss := b.ReduceSum(b.Map(MustLambda("(mul $0 $0)"), y))
	root := b.Map(MustLambda("(mul $0 (rsqrt (add (div $1 64) 1e-5)))"), y, ss)

	expr, err := Optimize(b.G, root)
	if err != nil {
		t.Fatal(err)
	}
	plan, err := Compile(expr, "proj_norm", BF16)
	if err != nil {
		t.Fatal(err)
	}
	mega, err := plan.Megakernel("proj_norm_mega")
	if err != nil {
		t.Fatal(err)
	}

	untracedCUDA, err := mega.CUDA()
	if err != nil {
		t.Fatalf("CUDA: %v", err)
	}
	tracedCUDA, err := mega.TracedCUDA()
	if err != nil {
		t.Fatalf("TracedCUDA: %v", err)
	}

	cxx, err := cudahostemu.Compiler()
	if err != nil {
		t.Fatalf("Compiler: %v", err)
	}
	dir := t.TempDir()
	if err := cudahostemu.WriteHeaders(dir); err != nil {
		t.Fatalf("WriteHeaders: %v", err)
	}
	ctx := testdeadline.Context(t)

	// Both arms compile their source from the same path, one after the
	// other. The path reaches the output: gcc and ELF clang write it in a
	// .file directive, and nvcc hashes it into the names of internal-linkage
	// symbols, so arms with distinct paths differ however identical their
	// code.
	compilePreprocessedAndAsm := func(label, cudaCode string, extraFlags ...string) (preproc, asm []byte) {
		t.Helper()
		tu := "#include \"" + cudahostemu.Header + "\"\n" + Prelude + "\n" + cudaCode + "\n"
		ccPath := filepath.Join(dir, "tu.cc")
		if err := os.WriteFile(ccPath, []byte(tu), 0o644); err != nil {
			t.Fatal(err)
		}
		ppArgs := append([]string{"-std=c++20", "-E", "-P", "-I", dir}, extraFlags...)
		ppArgs = append(ppArgs, ccPath)
		ppOut, err := testdeadline.Command(ctx, cxx, ppArgs...).CombinedOutput()
		if err != nil {
			t.Fatalf("%s preprocess: %v\n%s", label, testdeadline.Err(ctx, err), ppOut)
		}
		asmPath := filepath.Join(dir, label+".s")
		asmArgs := append([]string{"-std=c++20", "-O2", "-S", "-w", "-I", dir}, extraFlags...)
		asmArgs = append(asmArgs, "-o", asmPath, ccPath)
		if out, err := testdeadline.Command(ctx, cxx, asmArgs...).CombinedOutput(); err != nil {
			t.Fatalf("%s compile asm: %v\n%s", label, testdeadline.Err(ctx, err), out)
		}
		asmBytes, err := os.ReadFile(asmPath)
		if err != nil {
			t.Fatal(err)
		}
		return ppOut, asmBytes
	}

	ppUntraced, asmUntraced := compilePreprocessedAndAsm("untraced", untracedCUDA)
	ppDisabled, asmDisabled := compilePreprocessedAndAsm("traced_disabled", tracedCUDA, "-DCUDAPROFILE_DISABLE")

	if !bytes.Equal(ppUntraced, ppDisabled) {
		t.Fatalf("preprocessed TracedCUDA with -DCUDAPROFILE_DISABLE differs from untraced CUDA")
	}
	if !bytes.Equal(asmUntraced, asmDisabled) {
		t.Fatalf("compiled assembly of TracedCUDA with -DCUDAPROFILE_DISABLE is not byte-identical to untraced CUDA")
	}

	if nvcc, err := exec.LookPath("nvcc"); err == nil {
		compilePTX := func(label, cudaCode string, extraFlags ...string) []byte {
			t.Helper()
			cuPath := filepath.Join(dir, "tu.cu")
			ptxPath := filepath.Join(dir, label+".ptx")
			if err := os.WriteFile(cuPath, []byte(Prelude+"\n"+cudaCode+"\n"), 0o644); err != nil {
				t.Fatal(err)
			}
			args := append([]string{"--ptx", "-arch=sm_90a", "-O3"}, extraFlags...)
			args = append(args, "-o", ptxPath, cuPath)
			if out, err := testdeadline.Command(ctx, nvcc, args...).CombinedOutput(); err != nil {
				t.Fatalf("nvcc %s: %v\n%s", label, testdeadline.Err(ctx, err), out)
			}
			ptx, err := os.ReadFile(ptxPath)
			if err != nil {
				t.Fatal(err)
			}
			return ptx
		}
		ptxUntraced := compilePTX("untraced_nvcc", untracedCUDA)
		ptxDisabled := compilePTX("disabled_nvcc", tracedCUDA, "-DCUDAPROFILE_DISABLE")
		if !bytes.Equal(ptxUntraced, ptxDisabled) {
			t.Fatalf("PTX of TracedCUDA with -DCUDAPROFILE_DISABLE is not byte-identical to untraced CUDA")
		}
	}

	// Also verify executing InstrumentedSource with -DCUDAPROFILE_DISABLE produces
	// identical output and emits zero trace events.
	instSrc, _, err := mega.InstrumentedSource()
	if err != nil {
		t.Fatalf("InstrumentedSource: %v", err)
	}
	r := rand.New(rand.NewPCG(41, 42))
	env := randEnv(r,
		Tensor{"x", BF16, []int{2, 256}},
		Tensor{"w", BF16, []int{64, 256}},
	)
	outs, _, profBytes, err := runTracedMegakernelEpochs(t, mega, instSrc, []map[string]Value{env}, "-DCUDAPROFILE_DISABLE")
	if err != nil {
		t.Fatalf("runTracedMegakernelEpochs(-DCUDAPROFILE_DISABLE): %v", err)
	}
	wantOut, err := Eval(expr, env)
	if err != nil {
		t.Fatal(err)
	}
	agree(t, "disabled_megakernel", BF16, outs[0], wantOut.Data)

	info, err := mega.IKETLaunchInfo()
	if err != nil {
		t.Fatalf("IKETLaunchInfo: %v", err)
	}
	if _, err := iket.Decode(profBytes, info); !errors.Is(err, iket.ErrNoEvents) {
		t.Fatalf("Decode with -DCUDAPROFILE_DISABLE = %v, want ErrNoEvents", err)
	}
}

func TestMegakernelRegionTableAndDAG(t *testing.T) {
	const (
		tokens = 2
		kDim   = 256
		nOut   = 256
	)
	b := NewBuilder()
	x := b.Input("x", BF16, tokens, kDim)
	w := b.Input("w", BF16, nOut, kDim)
	qkv := b.MatMul(x, w)
	q := b.Reshape(b.Slice(qkv, 0, 128), tokens, 2, 64)
	ss := b.ReduceSum(b.Map(MustLambda("(mul $0 $0)"), q))
	norm := b.Map(MustLambda("(mul $0 (rsqrt (add (div $1 64) 1e-5)))"), q, ss)
	gate := b.Reshape(b.Slice(qkv, 128, 128), tokens, 2, 64)
	root := b.Map(MustLambda("(mul $0 (sigmoid $1))"), norm, gate)

	expr, err := Optimize(b.G, root)
	if err != nil {
		t.Fatal(err)
	}
	plan, err := Compile(expr, "qkv_norm", BF16)
	if err != nil {
		t.Fatal(err)
	}
	// Mark stage 1 as loop-carried to exercise sentinel token emission alongside stage 0 push/pop.
	plan.Kernels[1].LoopCarried = true

	mega, err := plan.Megakernel("qkv_norm_mega")
	if err != nil {
		t.Fatal(err)
	}

	rtable, err := mega.RegionTable()
	if err != nil {
		t.Fatalf("RegionTable: %v", err)
	}
	if len(rtable) != len(mega.Stages) {
		t.Fatalf("len(RegionTable) = %d, want %d", len(rtable), len(mega.Stages))
	}
	for i, entry := range rtable {
		if entry.Region == "" || entry.Region != mega.Stages[i].RegionName() {
			t.Fatalf("entry[%d].Region = %q, want %q", i, entry.Region, mega.Stages[i].RegionName())
		}
		if entry.EventID == 0 {
			t.Fatalf("entry[%d].EventID = 0, want non-zero", i)
		}
		if entry.StageIndex != i || entry.StageName != mega.Stages[i].Name {
			t.Fatalf("entry[%d] stage = (%d, %q), want (%d, %q)", i, entry.StageIndex, entry.StageName, i, mega.Stages[i].Name)
		}
		if entry.EClass == 0 {
			t.Fatalf("entry[%d] (%s) EClass = 0, want non-zero e-class ID", i, entry.Region)
		}
		if entry.ChosenENode == "" {
			t.Fatalf("entry[%d] (%s) ChosenENode is empty", i, entry.Region)
		}
		if len(entry.Shape) == 0 {
			t.Fatalf("entry[%d] (%s) Shape is empty", i, entry.Region)
		}
		if len(entry.FusedMembers) == 0 {
			t.Fatalf("entry[%d] (%s) FusedMembers is empty", i, entry.Region)
		}
	}
	// Stage 1 is a fused row tree absorbing map, sum, slice, and reshape e-nodes.
	if len(rtable[1].FusedMembers) < 3 {
		t.Fatalf("stage 1 FusedMembers = %v, want at least 3 absorbed e-nodes", rtable[1].FusedMembers)
	}
	if !rtable[1].LoopCarried {
		t.Fatalf("stage 1 LoopCarried = false, want true")
	}

	// Also verify FuseTails merges absorbed tail members into a single fused region.
	tb := NewBuilder()
	tx := tb.Input("x", BF16, tokens, kDim)
	tw := tb.Input("w", BF16, 64, kDim)
	ty := tb.MatMul(tx, tw)
	tss := tb.ReduceSum(tb.Map(MustLambda("(mul $0 $0)"), ty))
	troot := tb.Map(MustLambda("(mul $0 (rsqrt (add (div $1 64) 1e-5)))"), ty, tss)
	texpr, err := Optimize(tb.G, troot)
	if err != nil {
		t.Fatal(err)
	}
	tailPlan, err := Compile(texpr, "qkv_tail", BF16)
	if err != nil {
		t.Fatal(err)
	}
	if folded := tailPlan.FuseTails(); folded != 1 {
		t.Fatalf("FuseTails folded %d, want 1", folded)
	}
	tailMega, err := tailPlan.Megakernel("qkv_tail_mega")
	if err != nil {
		t.Fatal(err)
	}
	tailTable, err := tailMega.RegionTable()
	if err != nil {
		t.Fatalf("tailMega.RegionTable: %v", err)
	}
	if len(tailTable) != 1 {
		t.Fatalf("len(tailTable) = %d, want 1 fused region", len(tailTable))
	}
	if len(tailTable[0].FusedMembers) <= len(rtable[0].FusedMembers) {
		t.Fatalf("tail-fused region FusedMembers = %v, want absorbed row members beyond %v",
			tailTable[0].FusedMembers, rtable[0].FusedMembers)
	}

	// Verify loop-carried stage emits iket_sentinel_token.
	src, spans, err := mega.InstrumentedSource()
	if err != nil {
		t.Fatalf("InstrumentedSource: %v", err)
	}
	lines := strings.Split(src, "\n")
	stage1Span := strings.Join(lines[spans[1].StartLine-1:spans[1].EndLine], "\n")
	if !strings.Contains(stage1Span, "iket_sentinel_token") || !strings.Contains(stage1Span, "iket_range_start") || !strings.Contains(stage1Span, "iket_range_end") {
		t.Fatalf("loop-carried stage 1 span missing sentinel token / range_start / range_end:\n%s", stage1Span)
	}

	dag, err := mega.IKETDAG()
	if err != nil {
		t.Fatalf("IKETDAG: %v", err)
	}
	if err := dag.Validate(); err != nil {
		t.Fatalf("dag.Validate: %v", err)
	}
	if len(dag.Edges) != 1 || dag.Edges[0].Source != mega.Stages[0].RegionName() || dag.Edges[0].Target != mega.Stages[1].RegionName() {
		t.Fatalf("dag.Edges = %+v, want [%s -> %s]", dag.Edges, mega.Stages[0].RegionName(), mega.Stages[1].RegionName())
	}

	r := rand.New(rand.NewPCG(51, 52))
	env := randEnv(r,
		Tensor{"x", BF16, []int{tokens, kDim}},
		Tensor{"w", BF16, []int{nOut, kDim}},
	)
	outs, _, profBytes, err := runTracedMegakernelEpochs(t, mega, src, []map[string]Value{env})
	if err != nil {
		t.Fatalf("runTracedMegakernelEpochs: %v", err)
	}
	wantOut, err := Eval(expr, env)
	if err != nil {
		t.Fatal(err)
	}
	agree(t, "dag_megakernel", BF16, outs[0], wantOut.Data)

	info, err := mega.IKETLaunchInfo()
	if err != nil {
		t.Fatal(err)
	}
	trace, err := iket.Decode(profBytes, info)
	if err != nil {
		t.Fatalf("Decode: %v", err)
	}

	summaries, violations, err := dag.CheckTraceScoped(trace, iket.ScopeGrid)
	if err != nil {
		t.Fatalf("CheckTraceScoped on valid trace: %v", err)
	}
	if len(violations) != 0 {
		t.Fatalf("CheckTraceScoped on valid trace reported %d violations: %+v", len(violations), violations)
	}
	if len(summaries) == 0 || summaries[0].Count == 0 {
		t.Fatalf("CheckTraceScoped summaries = %+v, want Count > 0", summaries)
	}

	// Mutation 1: invert stage 1 timestamps so consumer starts before producer finishes.
	var traceBuf bytes.Buffer
	if err := trace.WriteJSON(&traceBuf); err != nil {
		t.Fatal(err)
	}
	mutTrace1, err := iket.ParseTrace(bytes.NewReader(traceBuf.Bytes()))
	if err != nil {
		t.Fatal(err)
	}
	stage0Region := mega.Stages[0].RegionName()
	stage1Region := mega.Stages[1].RegionName()
	var minStage0Start uint64 = math.MaxUint64
	for _, rng := range mutTrace1.Launches[0].Ranges {
		if mutTrace1.StringTable[rng.RangeNameIdx] == stage0Region && rng.StartTs < minStage0Start {
			minStage0Start = rng.StartTs
		}
	}
	for i := range mutTrace1.Launches[0].Ranges {
		rng := &mutTrace1.Launches[0].Ranges[i]
		if mutTrace1.StringTable[rng.RangeNameIdx] == stage1Region {
			rng.StartTs = minStage0Start / 2
			rng.EndTs = minStage0Start/2 + 1
		}
	}
	_, mutViolations1, err := dag.CheckTraceScoped(mutTrace1, iket.ScopeGrid)
	if err != nil {
		t.Fatalf("CheckTraceScoped on timestamp-inverted trace: %v", err)
	}
	if len(mutViolations1) == 0 {
		t.Fatal("CheckTraceScoped on timestamp-inverted trace reported 0 violations, want ViolationOrdering")
	}
	hasOrdering := false
	for _, v := range mutViolations1 {
		if v.Kind == iket.ViolationOrdering {
			hasOrdering = true
			break
		}
	}
	if !hasOrdering {
		t.Fatalf("expected ViolationOrdering on timestamp-inverted trace, got %+v", mutViolations1)
	}

	// Mutation 2: drop stage 0 producer ranges so stage 1 consumer dependency is unsatisfied.
	mutTrace2, err := iket.ParseTrace(bytes.NewReader(traceBuf.Bytes()))
	if err != nil {
		t.Fatal(err)
	}
	var keptRanges []iket.Range
	for _, rng := range mutTrace2.Launches[0].Ranges {
		if mutTrace2.StringTable[rng.RangeNameIdx] != stage0Region {
			rng.RangeID = len(keptRanges)
			keptRanges = append(keptRanges, rng)
		}
	}
	mutTrace2.Launches[0].Ranges = keptRanges
	_, mutViolations2, err := dag.CheckTraceScoped(mutTrace2, iket.ScopeGrid)
	if err != nil {
		t.Fatalf("CheckTraceScoped on dependency-dropped trace: %v", err)
	}
	if len(mutViolations2) == 0 {
		t.Fatal("CheckTraceScoped on dependency-dropped trace reported 0 violations, want violation")
	}
}
