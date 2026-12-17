package qwen3

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cuda"
)

func TestDefaultConfigParamCounts(t *testing.T) {
	cfg := DefaultConfig()
	if err := cfg.Validate(); err != nil {
		t.Fatalf("DefaultConfig().Validate() = %v", err)
	}
	nonEmbed, total := cfg.ParamCounts()
	if nonEmbed != 22820096 {
		t.Errorf("nonEmbed = %d, want 22820096", nonEmbed)
	}
	if total != 154154240 {
		t.Errorf("total = %d, want 154154240", total)
	}

	var sum int64
	var muonN, headN, adamN int64
	for _, s := range TensorSpecs(cfg) {
		n := int64(s.Numel())
		sum += n
		switch s.Group {
		case GroupMuon:
			muonN += n
		case GroupHead:
			headN += n
		case GroupAdam:
			adamN += n
		default:
			t.Fatalf("tensor %s has unknown group %d", s.Name, s.Group)
		}
	}
	if sum != total {
		t.Errorf("TensorSpecs sum = %d, want %d", sum, total)
	}
	if headN != int64(cfg.Vocab)*int64(cfg.Hidden) {
		t.Errorf("head group params = %d, want %d", headN, int64(cfg.Vocab)*int64(cfg.Hidden))
	}
	if muonN == 0 || adamN == 0 {
		t.Errorf("unexpected zero group: muon=%d adam=%d", muonN, adamN)
	}
}

func TestDocBoundaries(t *testing.T) {
	tests := []struct {
		name         string
		ids          []int32
		B, T         int
		disableReset bool
		wantCU       []int32
		wantMax      int
	}{
		{
			name:    "single_window_no_eos",
			ids:     []int32{1, 2, 3, 4},
			B:       1,
			T:       4,
			wantCU:  []int32{0, 4},
			wantMax: 4,
		},
		{
			name:    "mid_window_eos",
			ids:     []int32{1, EOSID, 3, 4, 5, 6},
			B:       1,
			T:       6,
			wantCU:  []int32{0, 2, 6},
			wantMax: 4,
		},
		{
			name:         "mid_window_eos_disabled_mutant",
			ids:          []int32{1, EOSID, 3, 4, 5, 6},
			B:            1,
			T:            6,
			disableReset: true,
			wantCU:       []int32{0, 6},
			wantMax:      6,
		},
		{
			name:    "two_windows_and_trailing_eos",
			ids:     []int32{1, 2, EOSID, 4, EOSID, 6},
			B:       2,
			T:       3,
			wantCU:  []int32{0, 3, 5, 6},
			wantMax: 3,
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			cu, mx := DocBoundaries(tc.ids, tc.B, tc.T, tc.disableReset)
			if mx != tc.wantMax {
				t.Errorf("maxSeqLen = %d, want %d", mx, tc.wantMax)
			}
			if len(cu) != len(tc.wantCU) {
				t.Fatalf("cu = %v, want %v", cu, tc.wantCU)
			}
			for i := range cu {
				if cu[i] != tc.wantCU[i] {
					t.Errorf("cu[%d] = %d, want %d (full %v)", i, cu[i], tc.wantCU[i], cu)
				}
			}
		})
	}
}

func TestRoPEForwardBackward(t *testing.T) {
	const B, T, H, hd = 2, 7, 3, 8
	cos, sin := RoPETables(T, hd, 500000.0)
	rng := rand.New(rand.NewPCG(1, 2))
	x := make([]float32, B*T*H*hd)
	for i := range x {
		x[i] = float32(rng.NormFloat64())
	}
	y := make([]float32, len(x))
	xRec := make([]float32, len(x))
	applyRoPECPU(y, x, cos, sin, B, T, H, hd, 1.0)
	applyRoPECPU(xRec, y, cos, sin, B, T, H, hd, -1.0)

	var maxErr float64
	for i := range x {
		if d := math.Abs(float64(x[i] - xRec[i])); d > maxErr {
			maxErr = d
		}
	}
	if maxErr > 1e-6 {
		t.Errorf("RoPE inverse maxErr = %.3e, want <= 1e-6", maxErr)
	}

	// Verify negate-sin mutant changes output at non-zero positions.
	yMut := make([]float32, len(x))
	applyRoPECPU(yMut, x, cos, sin, B, T, H, hd, -1.0)
	var mutDiff float64
	for i := range y {
		mutDiff += math.Abs(float64(y[i] - yMut[i]))
	}
	if mutDiff < 1e-3 {
		t.Errorf("negate-sin mutant had negligible diff %.3e", mutDiff)
	}
}

func TestLRFactor(t *testing.T) {
	tests := []struct {
		step, total int
		want        float32
	}{
		{0, 100, 1.0},
		{19, 100, 1.0},
		{20, 100, 1.0},
		{60, 100, 0.5},
		{100, 100, 0.0},
		{120, 100, 0.0},
	}
	for _, tc := range tests {
		got := LRFactor(tc.step, tc.total, 0.8)
		if math.Abs(float64(got-tc.want)) > 1e-6 {
			t.Errorf("LRFactor(%d, %d, 0.8) = %g, want %g", tc.step, tc.total, got, tc.want)
		}
	}
}

func randomWeights(t *testing.T, cfg Config, seed uint64) *Weights {
	t.Helper()
	w, err := NewWeights(cfg)
	if err != nil {
		t.Fatalf("NewWeights: %v", err)
	}
	rng := rand.New(rand.NewPCG(seed, seed^0x9e3779b97f4a7c15))
	for _, s := range TensorSpecs(cfg) {
		sl, _ := w.Tensor(s.Name)
		if s.NDim == 1 {
			for i := range sl {
				sl[i] = float32(0.8 + 0.4*rng.Float64())
			}
			continue
		}
		scale := 1.0 / math.Sqrt(float64(s.Cols))
		if s.Name == "embed.weight" {
			scale = 1.0 / float64(cfg.Hidden)
		}
		for i := range sl {
			sl[i] = float32(rng.NormFloat64() * scale)
		}
	}
	return w
}

func TestCPUTrainerGradCheck(t *testing.T) {
	cfg := Config{
		Vocab:     16,
		Hidden:    8,
		Inter:     12,
		Layers:    2,
		Heads:     4,
		KVHeads:   2, // exercise GQA mapping as well
		HeadDim:   4,
		RoPETheta: 10000.0,
		Eps:       1e-5,
		SeqLen:    6,
	}
	w := randomWeights(t, cfg, 42)
	tr, err := NewCPUTrainer(cfg, DefaultOptimizerConfig(), w, Mutation{})
	if err != nil {
		t.Fatalf("NewCPUTrainer: %v", err)
	}
	ids := []int32{1, 3, 5, 2, 7, 4, 6, 8, 1, 9, 10, 2}
	const B, T = 2, 6

	loss, grads, err := tr.ForwardBackward(ids, B, T)
	if err != nil {
		t.Fatalf("ForwardBackward: %v", err)
	}
	if math.IsNaN(float64(loss)) || math.IsInf(float64(loss), 0) {
		t.Fatalf("non-finite loss: %v", loss)
	}

	const eps = float32(1e-3)
	checked := 0
	for _, spec := range TensorSpecs(cfg) {
		p, _ := w.Tensor(spec.Name)
		g, _ := grads.Tensor(spec.Name)
		// Sample up to 3 indices per tensor across every tensor in the model.
		step := max(1, len(p)/3)
		for idx := 0; idx < len(p); idx += step {
			orig := p[idx]
			p[idx] = orig + eps
			lPlus, _, err := tr.ForwardBackward(ids, B, T)
			if err != nil {
				t.Fatal(err)
			}
			p[idx] = orig - eps
			lMinus, _, err := tr.ForwardBackward(ids, B, T)
			if err != nil {
				t.Fatal(err)
			}
			p[idx] = orig

			numGrad := float64(lPlus-lMinus) / (2.0 * float64(eps))
			anaGrad := float64(g[idx])
			diff := math.Abs(numGrad - anaGrad)
			denom := math.Max(1.0, math.Max(math.Abs(numGrad), math.Abs(anaGrad)))
			if diff/denom > 2e-2 && diff > 2e-3 {
				t.Errorf("gradcheck %s[%d]: analytic=%.6f numeric=%.6f diff=%.3e",
					spec.Name, idx, anaGrad, numGrad, diff)
			}
			checked++
		}
	}
	if checked < 40 {
		t.Fatalf("checked only %d parameters, expected >= 40", checked)
	}
}

func TestCPUTrainerOptimizerAndMutations(t *testing.T) {
	// Include EOSID in vocab so we can test real document-boundary mutation.
	cfg := Config{
		Vocab:     int(EOSID) + 4,
		Hidden:    8,
		Inter:     12,
		Layers:    2,
		Heads:     2,
		KVHeads:   2,
		HeadDim:   4,
		RoPETheta: 500000.0,
		Eps:       1e-5,
		SeqLen:    8,
	}
	wInit := randomWeights(t, cfg, 7)

	// Record initial Frobenius norms of MuonH and AdamH tensors.
	initNorms := make(map[string]float32)
	for _, s := range TensorSpecs(cfg) {
		if s.Group == GroupMuon || s.Group == GroupHead {
			p, _ := wInit.Tensor(s.Name)
			initNorms[s.Name] = frobNormCPU(p)
		}
	}

	// Batch with mid-window EOSID to exercise document boundary masking.
	ids := []int32{1, 2, EOSID, 3, 4, 5, 6, 7}
	const B, T = 1, 8

	runSteps := func(mut Mutation) ([]StepStats, *Weights) {
		w := wInit.Clone()
		tr, err := NewCPUTrainer(cfg, DefaultOptimizerConfig(), w, mut)
		if err != nil {
			t.Fatalf("NewCPUTrainer: %v", err)
		}
		out := make([]StepStats, 4)
		for s := 0; s < 4; s++ {
			st, err := tr.Step(ids, B, T, 0.02, 0.008)
			if err != nil {
				t.Fatalf("Step %d: %v", s+1, err)
			}
			out[s] = st
		}
		return out, w
	}

	baseStats, baseW := runSteps(Mutation{})
	if !(baseStats[3].Loss < baseStats[0].Loss) {
		t.Errorf("expected loss to decrease: step1=%.6f step4=%.6f", baseStats[0].Loss, baseStats[3].Loss)
	}

	// Check Frobenius norm preservation for MuonH and AdamH.
	for name, wantNorm := range initNorms {
		p, _ := baseW.Tensor(name)
		gotNorm := frobNormCPU(p)
		if rel := math.Abs(float64(gotNorm-wantNorm)) / math.Max(float64(wantNorm), 1e-12); rel > 1e-5 {
			t.Errorf("norm preservation %s: got %.6f want %.6f (rel=%.3e)", name, gotNorm, wantNorm, rel)
		}
	}

	// Build oracle trace from baseStats and verify mutations turn CompareTrace RED.
	oracle := make([]OracleStep, len(baseStats))
	for i, s := range baseStats {
		oracle[i] = OracleStep{
			Step: s.Step, Loss: s.Loss,
			GNormMuon: s.GNormMuon, GNormHead: s.GNormHead, GNormAdam: s.GNormAdam,
			LR: s.LR, AdamLR: s.AdamLR,
		}
	}
	tol := Tier1Tolerance()
	if err := CompareTrace(baseStats, oracle, tol); err != nil {
		t.Fatalf("unmutated baseline failed CompareTrace: %v", err)
	}

	mutants := []struct {
		name string
		mut  Mutation
	}{
		{"disable_doc_boundary_reset", Mutation{DisableDocBoundaryReset: true}},
		{"newton_schulz_4_steps", Mutation{NewtonSchulzSteps: 4}},
		{"disable_q_norm", Mutation{DisableQNorm: true}},
		{"negate_rope_sin", Mutation{NegateRoPESin: true}},
	}
	for _, tc := range mutants {
		t.Run("mutant_"+tc.name, func(t *testing.T) {
			mStats, _ := runSteps(tc.mut)
			err := CompareTrace(mStats, oracle, tol)
			if err == nil {
				t.Fatalf("mutant %s unexpectedly passed CompareTrace", tc.name)
			}
			t.Logf("mutant %s rejected as expected: %v", tc.name, err)
		})
	}
}

func TestFixtureRoundTripAndValidation(t *testing.T) {
	cfg := Config{
		Vocab:     16,
		Hidden:    8,
		Inter:     12,
		Layers:    1,
		Heads:     2,
		KVHeads:   2,
		HeadDim:   4,
		RoPETheta: 500000.0,
		Eps:       1e-5,
		SeqLen:    4,
	}
	wInit := randomWeights(t, cfg, 99)
	batches := [][]int32{
		{1, 2, 3, 4},
		{4, 3, 2, 1},
	}

	// Produce ground truth via CPUTrainer.
	wRun := wInit.Clone()
	tr, err := NewCPUTrainer(cfg, DefaultOptimizerConfig(), wRun, Mutation{})
	if err != nil {
		t.Fatalf("NewCPUTrainer: %v", err)
	}
	var trace []OracleStep
	for s, ids := range batches {
		st, err := tr.Step(ids, 1, 4, 0.01, 0.004)
		if err != nil {
			t.Fatalf("Step %d: %v", s+1, err)
		}
		trace = append(trace, OracleStep{
			Step: st.Step, Loss: st.Loss,
			GNormMuon: st.GNormMuon, GNormHead: st.GNormHead, GNormAdam: st.GNormAdam,
			LR: st.LR, AdamLR: st.AdamLR,
		})
	}

	dir := t.TempDir()
	writeWeights := func(name string, w *Weights) ([]TensorEntry, string) {
		var buf []byte
		var entries []TensorEntry
		for _, spec := range TensorSpecs(cfg) {
			sl, _ := w.Tensor(spec.Name)
			off := int64(len(buf))
			for _, v := range sl {
				buf = binary.LittleEndian.AppendUint32(buf, math.Float32bits(v))
			}
			shape := []int{spec.Rows}
			if spec.NDim == 2 {
				shape = []int{spec.Rows, spec.Cols}
			}
			entries = append(entries, TensorEntry{
				Name:   spec.Name,
				Shape:  shape,
				Offset: off,
				Bytes:  int64(len(sl) * 4),
			})
		}
		if err := os.WriteFile(filepath.Join(dir, name), buf, 0o644); err != nil {
			t.Fatal(err)
		}
		sum := sha256.Sum256(buf)
		return entries, hex.EncodeToString(sum[:])
	}

	entries, initSHA := writeWeights("init_weights.bin", wInit)
	_, finalSHA := writeWeights("final_weights.bin", wRun)

	var batchBuf []byte
	for _, b := range batches {
		for _, id := range b {
			batchBuf = binary.LittleEndian.AppendUint32(batchBuf, uint32(id))
		}
	}
	if err := os.WriteFile(filepath.Join(dir, "batches.bin"), batchBuf, 0o644); err != nil {
		t.Fatal(err)
	}
	bSum := sha256.Sum256(batchBuf)

	var traceLines strings.Builder
	for _, st := range trace {
		b, _ := json.Marshal(st)
		traceLines.Write(b)
		traceLines.WriteByte('\n')
	}
	if err := os.WriteFile(filepath.Join(dir, "oracle_trace.jsonl"), []byte(traceLines.String()), 0o644); err != nil {
		t.Fatal(err)
	}

	man := FixtureManifest{
		Model:         cfg,
		Optimizer:     DefaultOptimizerConfig(),
		BatchSize:     1,
		SeqLen:        4,
		Steps:         2,
		TotalSteps:    10,
		LRMult:        0.5,
		AllowTF32:     false,
		Precision:     "fp32",
		InitSHA256:    initSHA,
		BatchesSHA256: hex.EncodeToString(bSum[:]),
		FinalSHA256:   finalSHA,
		Tensors:       entries,
	}
	manJSON, _ := json.MarshalIndent(man, "", "  ")
	if err := os.WriteFile(filepath.Join(dir, "manifest.json"), manJSON, 0o644); err != nil {
		t.Fatal(err)
	}

	fix, err := LoadFixture(dir)
	if err != nil {
		t.Fatalf("LoadFixture: %v", err)
	}
	if err := CompareWeights(wRun, fix.Final, Tier1Tolerance()); err != nil {
		t.Fatalf("CompareWeights: %v", err)
	}

	// Negative control: corrupt SHA-256 in manifest must fail.
	badMan := man
	badMan.InitSHA256 = strings.Repeat("0", 64)
	badJSON, _ := json.Marshal(badMan)
	if err := os.WriteFile(filepath.Join(dir, "manifest.json"), badJSON, 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := LoadFixture(dir); err == nil || !strings.Contains(err.Error(), "sha256 mismatch") {
		t.Errorf("corrupted sha256: got %v, want sha256 mismatch", err)
	}
}

func TestCUDAKernelSources(t *testing.T) {
	for _, name := range cudaKernelNames {
		decl := "__global__ void " + name + "("
		if n := strings.Count(cudaKernelSource, decl); n != 1 {
			t.Errorf("kernel %s declaration %q count = %d, want 1", name, decl, n)
		}
	}
}

func TestCPUFixtureLossMatch(t *testing.T) {
	dir := os.Getenv("SWE_PRETRAIN_CPU_FIXTURE_DIR")
	if dir == "" {
		t.Skip("SWE_PRETRAIN_CPU_FIXTURE_DIR not set")
	}
	fix, err := LoadFixture(dir)
	if err != nil {
		t.Fatalf("LoadFixture: %v", err)
	}
	tr, err := NewCPUTrainer(fix.Manifest.Model, fix.Manifest.Optimizer, fix.Init.Clone(), Mutation{})
	if err != nil {
		t.Fatalf("NewCPUTrainer: %v", err)
	}
	got := make([]StepStats, fix.Manifest.Steps)
	for s := 0; s < fix.Manifest.Steps; s++ {
		w := fix.Trace[s]
		st, err := tr.Step(fix.Batches[s], fix.Manifest.BatchSize, fix.Manifest.SeqLen, w.LR, w.AdamLR)
		if err != nil {
			t.Fatalf("Step %d: %v", s+1, err)
		}
		got[s] = st
		t.Logf("step %2d: go_loss=%.7f py_loss=%.7f |diff|=%.3e gnorm(m/h/a)=%.5f/%.5f/%.5f vs %.5f/%.5f/%.5f",
			s+1, st.Loss, w.Loss, math.Abs(float64(st.Loss-w.Loss)),
			st.GNormMuon, st.GNormHead, st.GNormAdam,
			w.GNormMuon, w.GNormHead, w.GNormAdam)
	}
	tol := Tier1Tolerance()
	if err := CompareTrace(got, fix.Trace, tol); err != nil {
		t.Fatalf("CompareTrace: %v", err)
	}
	if fix.Final != nil {
		if err := CompareWeights(tr.Weights(), fix.Final, tol); err != nil {
			t.Fatalf("CompareWeights: %v", err)
		}
		m, h, a, _ := GroupRelL2Diff(tr.Weights(), fix.Final)
		t.Logf("final weight rel L2 diff: muon=%.3e head=%.3e adam=%.3e", m, h, a)
	}
}

func TestScoreMethodsCPU(t *testing.T) {
	cfg := Config{
		Vocab:     32,
		Hidden:    8,
		Inter:     12,
		Layers:    2,
		Heads:     2,
		KVHeads:   2,
		HeadDim:   4,
		RoPETheta: 500000.0,
		Eps:       1e-5,
		SeqLen:    10,
	}
	w := randomWeights(t, cfg, 77)
	opt := DefaultOptimizerConfig()
	opt.CEChunk = 3
	tr, err := NewCPUTrainer(cfg, opt, w, Mutation{})
	if err != nil {
		t.Fatalf("NewCPUTrainer: %v", err)
	}
	x1 := []int32{1, 2, 3, 4, 5, 6, 7, 8}
	x2 := []int32{1, 2, 3, 4, 5, 19, 20, 21}

	diff, err := tr.MaxLogitDiff(x1, x2, 5)
	if err != nil {
		t.Fatalf("MaxLogitDiff: %v", err)
	}
	if diff != 0 {
		t.Errorf("causal MaxLogitDiff = %g, want 0", diff)
	}

	bits, err := tr.WindowBits(x1, 1, x1[2:])
	if err != nil {
		t.Fatalf("WindowBits: %v", err)
	}
	logits, err := tr.Logits(x1, 1, len(x1))
	if err != nil {
		t.Fatalf("Logits: %v", err)
	}
	for k, tgt := range x1[2:] {
		row := logits[(1+k)*cfg.Vocab : (2+k)*cfg.Vocab]
		mx := float64(row[0])
		for _, v := range row[1:] {
			if float64(v) > mx {
				mx = float64(v)
			}
		}
		var sum float64
		for _, v := range row {
			sum += math.Exp(float64(v) - mx)
		}
		want := (mx + math.Log(sum) - float64(row[tgt])) / math.Ln2
		if math.Abs(bits[k]-want) > 1e-6 {
			t.Errorf("bits[%d] = %.8f, want %.8f", k, bits[k], want)
		}
	}
}

// Nil weights stop construction before the first CUDA call.
func TestCUDAHeadDim(t *testing.T) {
	dev := new(cuda.Device)
	for _, tt := range []struct {
		dim  int
		want string
	}{
		{256, "weights"},
		{258, "head_dim"},
	} {
		cfg := DefaultConfig()
		cfg.HeadDim = tt.dim
		if err := cfg.Validate(); err != nil {
			t.Fatalf("general config with head_dim %d: %v", tt.dim, err)
		}
		_, fp32 := NewCUDATrainer(dev, cfg, OptimizerConfig{}, nil, Mutation{})
		_, bf16 := NewBF16Trainer(dev, cfg, OptimizerConfig{}, nil, Mutation{})
		for name, err := range map[string]error{"fp32": fp32, "bf16": bf16} {
			if err == nil || !strings.Contains(err.Error(), tt.want) {
				t.Errorf("%s head_dim %d: got %v, want error mentioning %q", name, tt.dim, err, tt.want)
			}
		}
	}
}
