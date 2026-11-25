package eval

import (
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"slices"
	"strings"
	"testing"
)

func TestPerturbationEnv(t *testing.T) {
	tests := []struct {
		name     string
		p        Perturbation
		wantKeys map[string]string
	}{
		{
			name: "launch_order_trial_0",
			p:    Perturbation{Kind: PerturbLaunchOrder, Seed: 7, Trial: 0},
			wantKeys: map[string]string{
				"EVAL_PERTURB_KIND":       "launch_order",
				"EVAL_PERTURB_SEED":       "7",
				"EVAL_PERTURB_TRIAL":      "0",
				"CUDA_LAUNCH_BLOCKING":    "0",
				"CUBLAS_WORKSPACE_CONFIG": ":4096:8",
			},
		},
		{
			name: "launch_order_trial_1",
			p:    Perturbation{Kind: PerturbLaunchOrder, Seed: 7, Trial: 1},
			wantKeys: map[string]string{
				"CUDA_LAUNCH_BLOCKING": "1",
			},
		},
		{
			name: "reduction_order",
			p:    Perturbation{Kind: PerturbReductionOrder, Seed: 11, Trial: 0},
			wantKeys: map[string]string{
				"CUBLAS_WORKSPACE_CONFIG": ":16:8",
				"EVAL_REDUCTION_ORDER":    "reverse",
			},
		},
		{
			name: "split_k",
			p:    Perturbation{Kind: PerturbSplitK, Seed: 13, Trial: 2},
			wantKeys: map[string]string{
				"CUBLAS_WORKSPACE_CONFIG": ":4096:8",
				"EVAL_SPLIT_K":            "8",
			},
		},
		{
			name: "batch_order_override",
			p: Perturbation{
				Kind:  PerturbBatchOrder,
				Seed:  17,
				Trial: 1,
				Knobs: map[string]string{
					"EVAL_BATCH_ORDER":        "custom",
					"CUBLAS_WORKSPACE_CONFIG": ":0:0",
				},
			},
			wantKeys: map[string]string{
				"EVAL_BATCH_ORDER":        "custom",
				"CUBLAS_WORKSPACE_CONFIG": ":0:0",
			},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			env := tt.p.Env()
			for k, want := range tt.wantKeys {
				if got := env[k]; got != want {
					t.Errorf("Env()[%q] = %q, want %q", k, got, want)
				}
			}
		})
	}
}

func TestDeterminismAuditDeterministic(t *testing.T) {
	runner := func(enabled []string, p Perturbation) ([]StageDump, error) {
		in := []float32{1.0, -2.5, 0.25, 4.0}
		s1 := []float32{2.0, -5.0, 0.5, 8.0}
		s2 := []float32{1.5, -4.5, 0.0, 7.5}
		return []StageDump{
			{Name: "rmsnorm", Input: in, Output: s1},
			{Name: "qkv_proj", Input: s1, Output: s2},
			{Name: "lm_head", Input: s2, Output: []float32{0.1, 0.2, 0.3, 0.4}},
		}, nil
	}

	rep, err := DeterminismAudit([]string{"pdl.attn"}, DeterminismConfig{Trials: 2, Seed: 42}, runner)
	if err != nil {
		t.Fatalf("DeterminismAudit: %v", err)
	}
	if !rep.Deterministic {
		t.Fatalf("Deterministic = false, want true\n%s", rep)
	}
	if len(rep.Flagged) != 0 || len(rep.RootCauses) != 0 || len(rep.Propagated) != 0 {
		t.Fatalf("unexpected flagged=%v root=%v prop=%v", rep.Flagged, rep.RootCauses, rep.Propagated)
	}
	if len(rep.Perturbations) != 8 {
		t.Fatalf("len(Perturbations) = %d, want 8 (4 kinds x 2 trials)", len(rep.Perturbations))
	}
	if !strings.Contains(rep.String(), "deterministic: true") {
		t.Errorf("String() missing deterministic: true:\n%s", rep)
	}
	raw, err := json.Marshal(rep)
	if err != nil {
		t.Fatalf("json.Marshal: %v", err)
	}
	var roundTrip DeterminismReport
	if err := json.Unmarshal(raw, &roundTrip); err != nil {
		t.Fatalf("json.Unmarshal: %v", err)
	}
	if !roundTrip.Deterministic || !slices.Equal(roundTrip.Stages, []string{"rmsnorm", "qkv_proj", "lm_head"}) {
		t.Fatalf("round-trip mismatch: %+v", roundTrip)
	}
}

func TestDeterminismAuditSingleNondeterministicReduction(t *testing.T) {
	makeRunner := func(includeInputs bool) StageRunner {
		return func(enabled []string, p Perturbation) ([]StageDump, error) {
			in := []float32{1.0, 2.0, 3.0, 4.0}
			norm := []float32{0.5, 1.0, 1.5, 2.0}
			qkv := []float32{1.0, -1.0, 2.0, -2.0}

			// Simulate a 1-ULP atomicAdd / split-K reduction nondeterminism
			// under PerturbReductionOrder.
			red := []float32{1.0, 2.0, 3.0, 4.0}
			if p.Kind == PerturbReductionOrder {
				red[3] = math.Float32frombits(math.Float32bits(red[3]) + 1)
			}

			// Downstream kernels consume previous stage's output deterministically.
			silu := make([]float32, len(red))
			for i, v := range red {
				silu[i] = v * 0.5
			}
			logits := make([]float32, len(silu))
			for i, v := range silu {
				logits[i] = v + 1.0
			}

			dumps := []StageDump{
				{Name: "rmsnorm", Output: norm},
				{Name: "qkv_proj", Output: qkv},
				{Name: "splitk_reduce", Output: red},
				{Name: "silu_mul", Output: silu},
				{Name: "lm_head", Output: logits},
			}
			if includeInputs {
				dumps[0].Input = in
				dumps[1].Input = norm
				dumps[2].Input = qkv
				dumps[3].Input = red
				dumps[4].Input = silu
			}
			return dumps, nil
		}
	}

	for _, tt := range []struct {
		name          string
		includeInputs bool
	}{
		{"with_inputs", true},
		{"outputs_only", false},
	} {
		t.Run(tt.name, func(t *testing.T) {
			cfg := DeterminismConfig{
				Kinds:  []PerturbationKind{PerturbLaunchOrder, PerturbReductionOrder},
				Trials: 1,
				Seed:   99,
			}
			rep, err := DeterminismAudit(nil, cfg, makeRunner(tt.includeInputs))
			if err != nil {
				t.Fatalf("DeterminismAudit: %v", err)
			}
			if rep.Deterministic {
				t.Fatalf("Deterministic = true, want false")
			}
			if !slices.Equal(rep.RootCauses, []string{"splitk_reduce"}) {
				t.Fatalf("RootCauses = %v, want [splitk_reduce]", rep.RootCauses)
			}
			if !slices.Equal(rep.Propagated, []string{"silu_mul", "lm_head"}) {
				t.Fatalf("Propagated = %v, want [silu_mul lm_head]", rep.Propagated)
			}
			if len(rep.Flagged) != 3 {
				t.Fatalf("len(Flagged) = %d, want 3: %+v", len(rep.Flagged), rep.Flagged)
			}

			root := rep.Flagged[0]
			if root.Stage != "splitk_reduce" || !root.RootCause || root.Propagated {
				t.Errorf("root entry = %+v, want root-cause splitk_reduce", root)
			}
			if root.Perturbation != PerturbReductionOrder {
				t.Errorf("root.Perturbation = %q, want %q", root.Perturbation, PerturbReductionOrder)
			}
			if root.BitDiffs != 1 || root.MaxULPDiff != 1 || root.FirstDiffIndex != 3 {
				t.Errorf("root diffs = (bits=%d ulp=%d first=%d), want (1, 1, 3)",
					root.BitDiffs, root.MaxULPDiff, root.FirstDiffIndex)
			}
			if root.BaselineHash == "" || root.PerturbedHash == "" || root.BaselineHash == root.PerturbedHash {
				t.Errorf("hashes = (%q, %q), want distinct non-empty hashes", root.BaselineHash, root.PerturbedHash)
			}
			if root.MaxAbsDiff <= 0 {
				t.Errorf("root.MaxAbsDiff = %g, want > 0", root.MaxAbsDiff)
			}
			if tt.includeInputs && (!root.InputsChecked || !root.InputsIdentical) {
				t.Errorf("root inputs = (checked=%v identical=%v), want (true, true)", root.InputsChecked, root.InputsIdentical)
			}

			for _, prop := range rep.Flagged[1:] {
				if prop.RootCause || !prop.Propagated || prop.UpstreamStage != "splitk_reduce" {
					t.Errorf("propagated entry = %+v, want propagated from splitk_reduce", prop)
				}
				if tt.includeInputs && (!prop.InputsChecked || prop.InputsIdentical) {
					t.Errorf("propagated inputs = (checked=%v identical=%v), want (true, false)", prop.InputsChecked, prop.InputsIdentical)
				}
			}

			s := rep.String()
			if !strings.Contains(s, "splitk_reduce") || !strings.Contains(s, "root-cause") || !strings.Contains(s, "propagated") {
				t.Errorf("String() missing expected summary:\n%s", s)
			}
		})
	}
}

func TestDeterminismAuditIndependentSecondRootCause(t *testing.T) {
	runner := func(enabled []string, p Perturbation) ([]StageDump, error) {
		inA := []float32{1.0, 2.0}
		outA := []float32{1.0, 2.0}
		inB := []float32{3.0, 4.0}
		outB := []float32{3.0, 4.0}
		if p.Kind == PerturbSplitK {
			outA[0] = math.Float32frombits(math.Float32bits(outA[0]) + 1)
			outB[1] = math.Float32frombits(math.Float32bits(outB[1]) + 2)
		}
		return []StageDump{
			{Name: "branch_a", Input: inA, Output: outA},
			{Name: "branch_b", Input: inB, Output: outB},
		}, nil
	}

	rep, err := DeterminismAudit(nil, DeterminismConfig{Kinds: []PerturbationKind{PerturbSplitK}}, runner)
	if err != nil {
		t.Fatalf("DeterminismAudit: %v", err)
	}
	if !slices.Equal(rep.RootCauses, []string{"branch_a", "branch_b"}) {
		t.Fatalf("RootCauses = %v, want [branch_a branch_b]", rep.RootCauses)
	}
	if len(rep.Propagated) != 0 {
		t.Fatalf("Propagated = %v, want empty", rep.Propagated)
	}
}

func TestDeterminismAuditBitSpecialCases(t *testing.T) {
	posZero := float32(0.0)
	negZero := math.Float32frombits(1 << 31)
	nanA := math.Float32frombits(0x7fc00001)
	nanB := math.Float32frombits(0x7fc00002)
	posInf := float32(math.Inf(1))
	negInf := float32(math.Inf(-1))

	t.Run("signed_zero", func(t *testing.T) {
		runner := func(_ []string, p Perturbation) ([]StageDump, error) {
			v := posZero
			if p.Kind != "" {
				v = negZero
			}
			return []StageDump{{Name: "zero_kernel", Output: []float32{1.0, v}}}, nil
		}
		rep, err := DeterminismAudit(nil, DeterminismConfig{Kinds: []PerturbationKind{PerturbLaunchOrder}}, runner)
		if err != nil {
			t.Fatal(err)
		}
		if rep.Deterministic || len(rep.Flagged) != 1 {
			t.Fatalf("want 1 flagged kernel for +0.0 vs -0.0, got %+v", rep)
		}
		f := rep.Flagged[0]
		if f.BitDiffs != 1 || f.FirstDiffIndex != 1 || f.MaxULPDiff != 0 || f.MaxAbsDiff != 0 {
			t.Errorf("signed zero diff = %+v", f)
		}
		if f.BaselineBits != 0x00000000 || f.PerturbedBits != 0x80000000 {
			t.Errorf("bits = (%#08x, %#08x), want (0x00000000, 0x80000000)", f.BaselineBits, f.PerturbedBits)
		}
	})

	t.Run("identical_nan_payload", func(t *testing.T) {
		runner := func(_ []string, p Perturbation) ([]StageDump, error) {
			return []StageDump{{Name: "nan_same", Output: []float32{nanA}}}, nil
		}
		rep, err := DeterminismAudit(nil, DeterminismConfig{Kinds: []PerturbationKind{PerturbReductionOrder}}, runner)
		if err != nil {
			t.Fatal(err)
		}
		if !rep.Deterministic {
			t.Fatalf("identical NaN payloads should be bit-identical, got %+v", rep)
		}
	})

	t.Run("different_nan_payload", func(t *testing.T) {
		runner := func(_ []string, p Perturbation) ([]StageDump, error) {
			v := nanA
			if p.Kind != "" {
				v = nanB
			}
			return []StageDump{{Name: "nan_diff", Output: []float32{v}}}, nil
		}
		rep, err := DeterminismAudit(nil, DeterminismConfig{Kinds: []PerturbationKind{PerturbReductionOrder}}, runner)
		if err != nil {
			t.Fatal(err)
		}
		if rep.Deterministic || len(rep.Flagged) != 1 {
			t.Fatalf("want 1 flagged kernel for differing NaN payloads, got %+v", rep)
		}
		f := rep.Flagged[0]
		if !f.HasNaNDiff || f.BitDiffs != 1 || f.BaselineBits != 0x7fc00001 || f.PerturbedBits != 0x7fc00002 {
			t.Errorf("nan payload diff = %+v", f)
		}
		if _, err := json.Marshal(rep); err != nil {
			t.Errorf("json.Marshal failed on NaN diff report: %v", err)
		}
	})

	t.Run("inf_diff_json_safe", func(t *testing.T) {
		runner := func(_ []string, p Perturbation) ([]StageDump, error) {
			v := posInf
			if p.Kind != "" {
				v = negInf
			}
			return []StageDump{{Name: "inf_diff", Output: []float32{v}}}, nil
		}
		rep, err := DeterminismAudit(nil, DeterminismConfig{Kinds: []PerturbationKind{PerturbSplitK}}, runner)
		if err != nil {
			t.Fatal(err)
		}
		if rep.Deterministic || len(rep.Flagged) != 1 || !rep.Flagged[0].HasInfDiff {
			t.Fatalf("want HasInfDiff=true, got %+v", rep)
		}
		if _, err := json.Marshal(rep); err != nil {
			t.Errorf("json.Marshal failed on Inf diff report: %v", err)
		}
	})

	t.Run("raw_bytes", func(t *testing.T) {
		runner := func(_ []string, p Perturbation) ([]StageDump, error) {
			out := []byte{0x01, 0x02, 0x03, 0x04}
			if p.Kind != "" {
				out[2] = 0xff
			}
			return []StageDump{{Name: "raw_kernel", InputRaw: []byte{0xaa}, OutputRaw: out}}, nil
		}
		rep, err := DeterminismAudit(nil, DeterminismConfig{Kinds: []PerturbationKind{PerturbBatchOrder}}, runner)
		if err != nil {
			t.Fatal(err)
		}
		if rep.Deterministic || len(rep.Flagged) != 1 {
			t.Fatalf("want 1 flagged raw kernel, got %+v", rep)
		}
		f := rep.Flagged[0]
		if f.BitDiffs != 1 || f.FirstDiffIndex != 2 || !f.RootCause || !f.InputsIdentical {
			t.Errorf("raw diff = %+v", f)
		}
	})
}

func TestBisectWithConfigDeterminism(t *testing.T) {
	t.Run("deterministic_parity_bug", func(t *testing.T) {
		trial, _ := race([]string{"pdl.down"}, 1.0, 1)
		stageRunner := func(enabled []string, p Perturbation) ([]StageDump, error) {
			out := []float32{1.0, 2.0, 3.0}
			if slices.Contains(enabled, "pdl.down") {
				out[0] = 99.0 // deterministic wrong value
			}
			return []StageDump{{Name: "mlp_down", Output: out}}, nil
		}
		res, err := BisectWithConfig(attrs, BisectConfig{
			Repeats:     2,
			Determinism: &DeterminismConfig{Kinds: []PerturbationKind{PerturbLaunchOrder, PerturbReductionOrder}},
			StageRunner: stageRunner,
		}, trial)
		if err != nil {
			t.Fatalf("BisectWithConfig: %v", err)
		}
		if !slices.Equal(res.Minimal, []string{"pdl.down"}) {
			t.Fatalf("Minimal = %v, want [pdl.down]", res.Minimal)
		}
		if res.Determinism == nil || !res.Determinism.Deterministic {
			t.Fatalf("Determinism = %+v, want Deterministic=true", res.Determinism)
		}
		if res.Classification != "deterministic_parity_bug" {
			t.Errorf("Classification = %q, want deterministic_parity_bug", res.Classification)
		}
	})

	t.Run("nondeterministic_kernel", func(t *testing.T) {
		trial, _ := race([]string{"pdl.attn"}, 0.5, 3)
		stageRunner := func(enabled []string, p Perturbation) ([]StageDump, error) {
			in := []float32{0.25, 0.5, 0.75}
			attn := []float32{1.0, 2.0, 3.0}
			if slices.Contains(enabled, "pdl.attn") && p.Kind == PerturbReductionOrder {
				attn[1] = math.Float32frombits(math.Float32bits(attn[1]) + 1)
			}
			proj := []float32{attn[0] * 2, attn[1] * 2, attn[2] * 2}
			return []StageDump{
				{Name: "flash_attn_reduce", Input: in, Output: attn},
				{Name: "o_proj", Input: attn, Output: proj},
			}, nil
		}
		res, err := BisectWithConfig(attrs, BisectConfig{
			Repeats:     16,
			Determinism: &DeterminismConfig{Kinds: []PerturbationKind{PerturbLaunchOrder, PerturbReductionOrder}},
			StageRunner: stageRunner,
		}, trial)
		if err != nil {
			t.Fatalf("BisectWithConfig: %v", err)
		}
		if !slices.Equal(res.Minimal, []string{"pdl.attn"}) {
			t.Fatalf("Minimal = %v, want [pdl.attn]", res.Minimal)
		}
		if res.Determinism == nil || res.Determinism.Deterministic {
			t.Fatalf("Determinism = %+v, want Deterministic=false", res.Determinism)
		}
		if !slices.Equal(res.Determinism.RootCauses, []string{"flash_attn_reduce"}) {
			t.Errorf("RootCauses = %v, want [flash_attn_reduce]", res.Determinism.RootCauses)
		}
		if res.Classification != "nondeterministic_kernel" {
			t.Errorf("Classification = %q, want nondeterministic_kernel", res.Classification)
		}
		if !strings.Contains(res.String(), "nondeterministic_kernel") {
			t.Errorf("BisectResult.String() missing classification:\n%s", res)
		}
	})

	t.Run("bisect_determinism", func(t *testing.T) {
		stageRunner := func(enabled []string, p Perturbation) ([]StageDump, error) {
			out := []float32{1.0, 2.0}
			if slices.Contains(enabled, "pdl.gate") && p.Kind == PerturbSplitK {
				out[0] = math.Float32frombits(math.Float32bits(out[0]) + 1)
			}
			return []StageDump{{Name: "gate_splitk", Output: out}}, nil
		}
		res, err := BisectDeterminism(attrs, DeterminismConfig{Kinds: []PerturbationKind{PerturbSplitK}}, stageRunner)
		if err != nil {
			t.Fatalf("BisectDeterminism: %v", err)
		}
		if !slices.Equal(res.Minimal, []string{"pdl.gate"}) {
			t.Fatalf("Minimal = %v, want [pdl.gate]", res.Minimal)
		}
		if res.Determinism == nil || !slices.Equal(res.Determinism.RootCauses, []string{"gate_splitk"}) {
			t.Fatalf("Determinism = %+v, want RootCauses=[gate_splitk]", res.Determinism)
		}
		if res.Classification != "nondeterministic_kernel" {
			t.Errorf("Classification = %q, want nondeterministic_kernel", res.Classification)
		}
	})

	t.Run("errors", func(t *testing.T) {
		if _, err := DeterminismAudit(nil, DeterminismConfig{}, nil); err == nil {
			t.Error("nil StageRunner: want error")
		}
		boom := errors.New("runner boom")
		if _, err := DeterminismAudit(nil, DeterminismConfig{}, func([]string, Perturbation) ([]StageDump, error) {
			return nil, boom
		}); !errors.Is(err, boom) {
			t.Errorf("runner error = %v, want %v", err, boom)
		}
		mismatchRunner := func(_ []string, p Perturbation) ([]StageDump, error) {
			if p.Kind == "" {
				return []StageDump{{Name: "a", Output: []float32{1}}}, nil
			}
			return []StageDump{{Name: "b", Output: []float32{1}}}, nil
		}
		if _, err := DeterminismAudit(nil, DeterminismConfig{Kinds: []PerturbationKind{PerturbLaunchOrder}}, mismatchRunner); err == nil {
			t.Error("stage name mismatch: want error")
		}
		trial, _ := race([]string{"pdl.down"}, 1.0, 1)
		if _, err := BisectWithConfig(attrs, BisectConfig{
			Repeats:     1,
			Determinism: &DeterminismConfig{},
		}, trial); err == nil {
			t.Error("BisectWithConfig with Determinism != nil and nil StageRunner: want error")
		}
	})
}

func ExampleDeterminismAudit() {
	runner := func(enabled []string, p Perturbation) ([]StageDump, error) {
		in := []float32{1, 2, 3, 4}
		red := []float32{1, 2, 3, 4}
		if p.Kind == PerturbReductionOrder {
			red[3] = math.Float32frombits(math.Float32bits(red[3]) + 1)
		}
		out := []float32{red[0] * 2, red[1] * 2, red[2] * 2, red[3] * 2}
		return []StageDump{
			{Name: "splitk_reduce", Input: in, Output: red},
			{Name: "lm_head", Input: red, Output: out},
		}, nil
	}
	rep, err := DeterminismAudit(nil, DeterminismConfig{
		Kinds: []PerturbationKind{PerturbLaunchOrder, PerturbReductionOrder},
	}, runner)
	if err != nil {
		panic(err)
	}
	fmt.Println("deterministic:", rep.Deterministic)
	fmt.Println("root causes:", rep.RootCauses)
	fmt.Println("propagated:", rep.Propagated)
	// Output:
	// deterministic: false
	// root causes: [splitk_reduce]
	// propagated: [lm_head]
}
