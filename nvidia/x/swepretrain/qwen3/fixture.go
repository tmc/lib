package qwen3

import (
	"bufio"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strings"
)

// TensorEntry describes one FP32 little-endian tensor inside init_weights.bin
// or final_weights.bin.
type TensorEntry struct {
	Name   string `json:"name"`
	Shape  []int  `json:"shape"`
	Offset int64  `json:"offset"` // byte offset from start of binary file
	Bytes  int64  `json:"bytes"`  // byte length (4 * numel)
}

// FixtureManifest describes a deterministic PyTorch oracle bundle produced
// for Phase B Step 6 loss-matching (PROTOCOL.md §2.2).
type FixtureManifest struct {
	Model         Config          `json:"model"`
	Optimizer     OptimizerConfig `json:"optimizer"`
	BatchSize     int             `json:"batch_size"`
	SeqLen        int             `json:"seq_len"`
	Steps         int             `json:"steps"`
	TotalSteps    int             `json:"total_steps"`
	LRMult        float32         `json:"lr_mult"`
	AllowTF32     bool            `json:"allow_tf32"`
	Precision     string          `json:"precision"` // "fp32" or "bf16"
	InitSHA256    string          `json:"init_sha256"`
	BatchesSHA256 string          `json:"batches_sha256"`
	FinalSHA256   string          `json:"final_sha256,omitempty"`
	Tensors       []TensorEntry   `json:"tensors"`
}

// OracleStep is one line of oracle_trace.jsonl emitted by PyTorch.
type OracleStep struct {
	Step      int     `json:"step"`
	Loss      float32 `json:"loss"`
	GNormMuon float32 `json:"gnorm_muon"`
	GNormHead float32 `json:"gnorm_head"`
	GNormAdam float32 `json:"gnorm_adam"`
	LR        float32 `json:"lr"`
	AdamLR    float32 `json:"adam_lr"`
}

// Fixture holds a validated PyTorch oracle bundle loaded from disk.
type Fixture struct {
	Manifest FixtureManifest
	Init     *Weights
	Final    *Weights  // nil if final_weights.bin is absent
	Batches  [][]int32 // [Steps][BatchSize * SeqLen]
	Trace    []OracleStep
}

// TraceTolerance holds the pre-registered tolerances from PROTOCOL.md §2.3.
type TraceTolerance struct {
	Step1LossAbs   float64
	Step1GNormRel  float64
	MaxStepsLoss   float64
	FinalWeightRel float64
}

// Tier1Tolerance returns the pre-registered FP32 exact-match tolerances
// (allow_tf32=False, SDPBackend.MATH) from PROTOCOL.md §2.3.
func Tier1Tolerance() TraceTolerance {
	return TraceTolerance{
		Step1LossAbs:   1e-5,
		Step1GNormRel:  1e-4,
		MaxStepsLoss:   1e-4,
		FinalWeightRel: 1e-4,
	}
}

// Tier2Tolerance returns the pre-registered BF16 production tolerances
// from PROTOCOL.md §2.3.
func Tier2Tolerance() TraceTolerance {
	return TraceTolerance{
		Step1LossAbs:   5e-3,
		Step1GNormRel:  2e-2,
		MaxStepsLoss:   2e-2,
		FinalWeightRel: 2e-2,
	}
}

// LoadFixture reads and validates a Step 6 oracle fixture directory containing
// manifest.json, init_weights.bin, batches.bin, oracle_trace.jsonl, and
// optionally final_weights.bin.
func LoadFixture(dir string) (*Fixture, error) {
	manBytes, err := os.ReadFile(filepath.Join(dir, "manifest.json"))
	if err != nil {
		return nil, fmt.Errorf("qwen3 fixture: read manifest: %w", err)
	}
	var man FixtureManifest
	if err := json.Unmarshal(manBytes, &man); err != nil {
		return nil, fmt.Errorf("qwen3 fixture: parse manifest: %w", err)
	}
	if err := man.Model.Validate(); err != nil {
		return nil, fmt.Errorf("qwen3 fixture: invalid model config: %w", err)
	}
	if man.BatchSize <= 0 || man.SeqLen <= 0 || man.Steps <= 0 {
		return nil, fmt.Errorf("qwen3 fixture: invalid batch=%d seq_len=%d steps=%d", man.BatchSize, man.SeqLen, man.Steps)
	}

	initW, err := loadWeightsBin(filepath.Join(dir, "init_weights.bin"), man.Model, man.Tensors, man.InitSHA256)
	if err != nil {
		return nil, fmt.Errorf("qwen3 fixture: init_weights.bin: %w", err)
	}

	var finalW *Weights
	finalPath := filepath.Join(dir, "final_weights.bin")
	if _, statErr := os.Stat(finalPath); statErr == nil {
		finalW, err = loadWeightsBin(finalPath, man.Model, man.Tensors, man.FinalSHA256)
		if err != nil {
			return nil, fmt.Errorf("qwen3 fixture: final_weights.bin: %w", err)
		}
	}

	batches, err := loadBatchesBin(filepath.Join(dir, "batches.bin"), man.Steps, man.BatchSize*man.SeqLen, man.Model.Vocab, man.BatchesSHA256)
	if err != nil {
		return nil, fmt.Errorf("qwen3 fixture: batches.bin: %w", err)
	}

	trace, err := loadOracleTrace(filepath.Join(dir, "oracle_trace.jsonl"), man.Steps)
	if err != nil {
		return nil, fmt.Errorf("qwen3 fixture: oracle_trace.jsonl: %w", err)
	}

	return &Fixture{
		Manifest: man,
		Init:     initW,
		Final:    finalW,
		Batches:  batches,
		Trace:    trace,
	}, nil
}

func loadWeightsBin(path string, cfg Config, entries []TensorEntry, wantSHA string) (*Weights, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	if wantSHA != "" {
		sum := sha256.Sum256(raw)
		got := hex.EncodeToString(sum[:])
		if !strings.EqualFold(got, wantSHA) {
			return nil, fmt.Errorf("sha256 mismatch: got %s, want %s", got, wantSHA)
		}
	}
	w, err := NewWeights(cfg)
	if err != nil {
		return nil, err
	}
	expected := make(map[string]TensorSpec)
	for _, s := range TensorSpecs(cfg) {
		expected[s.Name] = s
	}
	seen := make(map[string]bool, len(expected))
	var prevEnd int64
	for _, e := range entries {
		spec, ok := expected[e.Name]
		if !ok {
			return nil, fmt.Errorf("unexpected tensor %q", e.Name)
		}
		if seen[e.Name] {
			return nil, fmt.Errorf("duplicate tensor %q", e.Name)
		}
		seen[e.Name] = true
		wantBytes := int64(spec.Numel()) * 4
		if e.Bytes != wantBytes {
			return nil, fmt.Errorf("tensor %q bytes=%d, want %d", e.Name, e.Bytes, wantBytes)
		}
		if e.Offset < 0 || e.Offset < prevEnd || e.Offset+e.Bytes > int64(len(raw)) {
			return nil, fmt.Errorf("tensor %q offset=%d bytes=%d out of range or overlapping (prevEnd=%d, fileSize=%d)",
				e.Name, e.Offset, e.Bytes, prevEnd, len(raw))
		}
		prevEnd = e.Offset + e.Bytes
		dst, _ := w.Tensor(e.Name)
		buf := raw[e.Offset : e.Offset+e.Bytes]
		for i := range dst {
			v := math.Float32frombits(binary.LittleEndian.Uint32(buf[i*4 : (i+1)*4]))
			if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
				return nil, fmt.Errorf("tensor %q[%d] is non-finite (%v)", e.Name, i, v)
			}
			dst[i] = v
		}
	}
	for name := range expected {
		if !seen[name] {
			return nil, fmt.Errorf("missing required tensor %q", name)
		}
	}
	return w, nil
}

func loadBatchesBin(path string, steps, tokensPerStep, vocab int, wantSHA string) ([][]int32, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	if wantSHA != "" {
		sum := sha256.Sum256(raw)
		got := hex.EncodeToString(sum[:])
		if !strings.EqualFold(got, wantSHA) {
			return nil, fmt.Errorf("sha256 mismatch: got %s, want %s", got, wantSHA)
		}
	}
	wantBytes := int64(steps) * int64(tokensPerStep) * 4
	if int64(len(raw)) != wantBytes {
		return nil, fmt.Errorf("size %d != expected %d (%d steps x %d tokens x 4)", len(raw), wantBytes, steps, tokensPerStep)
	}
	batches := make([][]int32, steps)
	off := 0
	for s := 0; s < steps; s++ {
		ids := make([]int32, tokensPerStep)
		for i := 0; i < tokensPerStep; i++ {
			id := int32(binary.LittleEndian.Uint32(raw[off : off+4]))
			off += 4
			if id < 0 || int(id) >= vocab {
				return nil, fmt.Errorf("step %d token[%d]=%d out of range [0, %d)", s+1, i, id, vocab)
			}
			ids[i] = id
		}
		batches[s] = ids
	}
	return batches, nil
}

func loadOracleTrace(path string, wantSteps int) ([]OracleStep, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()

	var trace []OracleStep
	sc := bufio.NewScanner(f)
	for sc.Scan() {
		line := strings.TrimSpace(sc.Text())
		if line == "" {
			continue
		}
		var st OracleStep
		if err := json.Unmarshal([]byte(line), &st); err != nil {
			return nil, fmt.Errorf("line %d: %w", len(trace)+1, err)
		}
		if st.Step != len(trace)+1 {
			return nil, fmt.Errorf("step order mismatch: got %d, want %d", st.Step, len(trace)+1)
		}
		for _, v := range []float32{st.Loss, st.GNormMuon, st.GNormHead, st.GNormAdam, st.LR, st.AdamLR} {
			if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
				return nil, fmt.Errorf("step %d contains non-finite value", st.Step)
			}
		}
		trace = append(trace, st)
	}
	if err := sc.Err(); err != nil {
		return nil, err
	}
	if len(trace) != wantSteps {
		return nil, fmt.Errorf("trace has %d steps, want %d", len(trace), wantSteps)
	}
	return trace, nil
}

// CompareTrace checks Go training step outputs against the PyTorch oracle
// trace under tol.
func CompareTrace(got []StepStats, want []OracleStep, tol TraceTolerance) error {
	if len(got) != len(want) || len(got) == 0 {
		return fmt.Errorf("qwen3 trace: length mismatch got %d, want %d", len(got), len(want))
	}
	relDiff := func(a, b float32) float64 {
		den := math.Abs(float64(b))
		if den < 1e-12 {
			den = 1e-12
		}
		return math.Abs(float64(a)-float64(b)) / den
	}

	// Step 1 strict checks.
	d0 := math.Abs(float64(got[0].Loss) - float64(want[0].Loss))
	if math.IsNaN(d0) || d0 > tol.Step1LossAbs {
		return fmt.Errorf("step 1 loss mismatch: got %.7f want %.7f (|diff|=%.3e > %.3e)",
			got[0].Loss, want[0].Loss, d0, tol.Step1LossAbs)
	}
	for _, check := range []struct {
		name string
		g, w float32
	}{
		{"gnorm_muon", got[0].GNormMuon, want[0].GNormMuon},
		{"gnorm_head", got[0].GNormHead, want[0].GNormHead},
		{"gnorm_adam", got[0].GNormAdam, want[0].GNormAdam},
	} {
		rd := relDiff(check.g, check.w)
		if math.IsNaN(rd) || rd > tol.Step1GNormRel {
			return fmt.Errorf("step 1 %s mismatch: got %.7f want %.7f (rel=%.3e > %.3e)",
				check.name, check.g, check.w, rd, tol.Step1GNormRel)
		}
	}

	// Steps 1..K max loss diff.
	for i := range got {
		d := math.Abs(float64(got[i].Loss) - float64(want[i].Loss))
		if math.IsNaN(d) || d > tol.MaxStepsLoss {
			return fmt.Errorf("step %d loss mismatch: got %.7f want %.7f (|diff|=%.3e > %.3e)",
				i+1, got[i].Loss, want[i].Loss, d, tol.MaxStepsLoss)
		}
	}
	return nil
}

// CompareWeights checks final weights against the PyTorch oracle under tol.
func CompareWeights(got, want *Weights, tol TraceTolerance) error {
	muon, head, adam, err := GroupRelL2Diff(got, want)
	if err != nil {
		return err
	}
	if muon > tol.FinalWeightRel || head > tol.FinalWeightRel || adam > tol.FinalWeightRel {
		return fmt.Errorf("final weight rel L2 mismatch: muon=%.3e head=%.3e adam=%.3e (tol=%.3e)",
			muon, head, adam, tol.FinalWeightRel)
	}
	return nil
}
