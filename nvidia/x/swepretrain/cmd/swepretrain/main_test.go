package main

import (
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"testing"

	"github.com/tmc/lib/nvidia/x/swepretrain/qwen3"
)

func TestResumeRoundTrip(t *testing.T) {
	cfg := qwen3.Config{
		Vocab:     128,
		Hidden:    32,
		Inter:     64,
		Layers:    2,
		Heads:     2,
		KVHeads:   2,
		HeadDim:   16,
		RoPETheta: 500000.0,
		Eps:       1e-5,
		SeqLen:    64,
	}
	w, err := qwen3.InitWeights(cfg, 7)
	if err != nil {
		t.Fatal(err)
	}
	ost := &qwen3.OptimizerState{
		Step:    42,
		MuonBuf: make(map[string][]float32),
		HeadMu:  make([]float32, cfg.Vocab*cfg.Hidden),
		HeadNu:  make([]float32, cfg.Vocab*cfg.Hidden),
		AdamM:   make(map[string][]float32),
		AdamV:   make(map[string][]float32),
	}
	for _, s := range qwen3.TensorSpecs(cfg) {
		switch s.Group {
		case qwen3.GroupMuon:
			b := make([]float32, s.Numel())
			b[0] = 0.25
			ost.MuonBuf[s.Name] = b
		case qwen3.GroupAdam:
			m := make([]float32, s.Numel())
			v := make([]float32, s.Numel())
			m[0] = -0.5
			v[0] = 0.125
			ost.AdamM[s.Name] = m
			ost.AdamV[s.Name] = v
		}
	}
	ost.HeadMu[0] = 0.75
	ost.HeadNu[0] = 0.0625

	dir := filepath.Join(t.TempDir(), "resume")
	wantMeta := resumeMeta{Step: 42, ClockS: 123.45, LossFirst: 12.25, Seed: 7}
	if err := saveResume(dir, w, ost, wantMeta); err != nil {
		t.Fatalf("saveResume: %v", err)
	}

	gotW, gotOpt, gotMeta, err := loadResume(dir, cfg)
	if err != nil {
		t.Fatalf("loadResume: %v", err)
	}
	if gotMeta != wantMeta {
		t.Fatalf("meta = %+v, want %+v", gotMeta, wantMeta)
	}
	m, h, a, err := qwen3.GroupRelL2Diff(gotW, w)
	if err != nil || m != 0 || h != 0 || a != 0 {
		t.Fatalf("weights diff = (%g, %g, %g, %v), want exact 0", m, h, a, err)
	}
	if gotOpt.HeadMu[0] != 0.75 || gotOpt.HeadNu[0] != 0.0625 {
		t.Fatalf("head opt mismatch: (%g, %g)", gotOpt.HeadMu[0], gotOpt.HeadNu[0])
	}
	if gotOpt.AdamM["embed.weight"][0] != -0.5 || gotOpt.AdamV["embed.weight"][0] != 0.125 {
		t.Fatalf("embed adam opt mismatch")
	}
}

func TestLRFactorSchedule(t *testing.T) {
	// Default linear(0.8) must match qwen3.LRFactor bit-for-bit.
	for step := 0; step <= 300; step++ {
		got, err := lrFactorSchedule(step, 300, "linear", 0.8)
		if err != nil {
			t.Fatalf("step %d: %v", step, err)
		}
		want := qwen3.LRFactor(step, 300, 0.8)
		if got != want {
			t.Fatalf("linear step %d: got %g, want %g", step, got, want)
		}
	}

	cases := []struct {
		name      string
		schedule  string
		decayFrac float64
		step      int
		total     int
		want      float64
		tol       float64
		wantErr   bool
	}{
		{"wsd_stable", "wsd", 0.30, 100, 200, 1.0, 1e-6, false},
		{"wsd_mid", "wsd", 0.30, 155, 200, 1.0 - math.Sqrt(15.0/60.0), 1e-6, false},
		{"wsd_end", "wsd", 0.30, 200, 200, 0.0, 1e-6, false},
		{"cosine_stable", "cosine", 0.50, 50, 200, 1.0, 1e-6, false},
		{"cosine_mid", "cosine", 0.50, 150, 200, 0.5, 1e-6, false},
		{"cosine_end", "cosine", 0.50, 200, 200, 0.0, 1e-6, false},
		{"bad_schedule", "poly", 0.5, 0, 100, 0, 0, true},
		{"bad_decay_neg", "linear", -0.1, 0, 100, 0, 0, true},
		{"bad_decay_gt1", "linear", 1.1, 0, 100, 0, 0, true},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got, err := lrFactorSchedule(tc.step, tc.total, tc.schedule, tc.decayFrac)
			if tc.wantErr {
				if err == nil {
					t.Fatalf("expected error, got %g", got)
				}
				return
			}
			if err != nil {
				t.Fatalf("unexpected error: %v", err)
			}
			if math.Abs(float64(got)-tc.want) > tc.tol {
				t.Fatalf("got %g, want %g (tol %g)", got, tc.want, tc.tol)
			}
		})
	}
}

func TestSWAAccumulator(t *testing.T) {
	cfg := qwen3.Config{
		Vocab: 64, Hidden: 16, Inter: 32, Layers: 1,
		Heads: 4, KVHeads: 2, HeadDim: 4, RoPETheta: 500000.0, Eps: 1e-5, SeqLen: 32,
	}
	w1, err := qwen3.NewWeights(cfg)
	if err != nil {
		t.Fatal(err)
	}
	w2, err := qwen3.NewWeights(cfg)
	if err != nil {
		t.Fatal(err)
	}
	for _, s := range qwen3.TensorSpecs(cfg) {
		a, _ := w1.Tensor(s.Name)
		b, _ := w2.Tensor(s.Name)
		for i := range a {
			a[i] = 1.0
			b[i] = 3.0
		}
	}
	swa := newSWAAccumulator(cfg)
	if err := swa.Add(w1); err != nil {
		t.Fatal(err)
	}
	if err := swa.Add(w2); err != nil {
		t.Fatal(err)
	}
	if swa.Count() != 2 {
		t.Fatalf("count = %d, want 2", swa.Count())
	}
	mean, err := swa.Mean()
	if err != nil {
		t.Fatal(err)
	}
	for _, s := range qwen3.TensorSpecs(cfg) {
		got, _ := mean.Tensor(s.Name)
		for i, v := range got {
			if math.Abs(float64(v)-2.0) > 1e-6 {
				t.Fatalf("%s[%d] = %g, want 2.0", s.Name, i, v)
			}
		}
	}
}

func TestSaveWeightsCkptWritesConfigJSON(t *testing.T) {
	cfg := qwen3.Config{
		Vocab: 64, Hidden: 32, Inter: 96, Layers: 1,
		Heads: 6, KVHeads: 2, HeadDim: 8, RoPETheta: 500000.0, Eps: 1e-5, SeqLen: 64,
	}
	w, err := qwen3.InitWeights(cfg, 3)
	if err != nil {
		t.Fatal(err)
	}
	dir := filepath.Join(t.TempDir(), "step_0200")
	if err := saveWeightsCkpt(dir, w, map[string]any{"step": 200}); err != nil {
		t.Fatalf("saveWeightsCkpt: %v", err)
	}
	raw, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		t.Fatalf("read config.json: %v", err)
	}
	var payload struct {
		Model qwen3.Config `json:"model"`
	}
	if err := json.Unmarshal(raw, &payload); err != nil {
		t.Fatalf("unmarshal config.json: %v", err)
	}
	if payload.Model != cfg {
		t.Fatalf("config.json model = %+v, want %+v", payload.Model, cfg)
	}
}

func TestResolveShortCurriculum(t *testing.T) {
	b, mb, err := resolveShortCurriculum(16, 1, 32768, 8192, 60)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if b != 64 || mb != 4 || b*8192 != 16*32768 || mb*8192 != 1*32768 {
		t.Fatalf("got (B=%d, mb=%d), want (64, 4)", b, mb)
	}
	if _, _, err := resolveShortCurriculum(16, 1, 32768, 0, 0); err != nil {
		t.Fatalf("disabled curriculum failed: %v", err)
	}
	for _, tc := range []struct {
		sT, sSteps int
	}{
		{0, 10},
		{32768, 10},
		{10000, 10},
		{-1, 10},
		{8192, -1},
	} {
		if _, _, err := resolveShortCurriculum(16, 1, 32768, tc.sT, tc.sSteps); err == nil {
			t.Fatalf("expected error for shortSeqLen=%d shortSteps=%d", tc.sT, tc.sSteps)
		}
	}
}
