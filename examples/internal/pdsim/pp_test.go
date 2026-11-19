package pdsim

import (
	"errors"
	"math"
	"strings"
	"testing"

	"github.com/tmc/lib/examples/internal/pdcost"
)

func testLlama1BShape() PPModelShape {
	return PPModelShape{
		Layers:           16,
		HiddenSize:       2048,
		IntermediateSize: 8192,
		QHeads:           32,
		KVHeads:          8,
		HeadDim:          64,
		VocabSize:        128256,
		WeightBytes:      2,
		KVElementBytes:   2,
		ActivationBytes:  4,
		TiedEmbeddings:   true,
	}
}

func testGB10Profile() PPOpProfile {
	return PPOpProfile{
		Receipt: PPReceipt{
			GPU:           "NVIDIA GB10 (sm_121)",
			Driver:        "580.178.04",
			CUDA:          "13.0",
			Commit:        "a1ff854ae4",
			Model:         "Llama-3.2-1B-Instruct",
			DType:         "bf16",
			SourcePath:    "test-fixture:gb10-per-op-capture.jsonl",
			SHA256:        strings.Repeat("ab", 32),
			DecodeRows:    0,
			PromptRows:    512,
			ContextTokens: 2048,
		},
		OpMS: map[string]float64{
			"embed":          0.20,
			"norm":           1.60,
			"qkv":            4.80,
			"rope-store":     0.80,
			"tile-attention": 3.20,
			"o":              3.20,
			"gate-up":        6.40,
			"swiglu":         0.80,
			"down":           4.80,
			"final-norm":     0.10,
			"lm-head":        0.90,
			"argmax":         0.05,
		},
		HostMS: 0.30,
	}
}

func TestPPBubbleFraction(t *testing.T) {
	tests := []struct {
		name         string
		stages       int
		microbatches int
		want         float64
		wantErr      bool
	}{
		{"single stage", 1, 1, 0.0, false},
		{"single stage many microbatches", 1, 8, 0.0, false},
		{"2 stages 1 microbatch", 2, 1, 0.5, false},
		{"2 stages 4 microbatches", 2, 4, 0.2, false},
		{"4 stages 8 microbatches", 4, 8, 3.0 / 11.0, false},
		{"8 stages 16 microbatches", 8, 16, 7.0 / 23.0, false},
		{"zero stages", 0, 4, 0, true},
		{"zero microbatches", 2, 0, 0, true},
		{"negative stages", -1, 4, 0, true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := PPBubbleFraction(tt.stages, tt.microbatches)
			if (err != nil) != tt.wantErr {
				t.Fatalf("PPBubbleFraction(%d, %d) err = %v, wantErr %v", tt.stages, tt.microbatches, err, tt.wantErr)
			}
			if !tt.wantErr && math.Abs(got-tt.want) > 1e-12 {
				t.Errorf("PPBubbleFraction(%d, %d) = %.12f, want %.12f", tt.stages, tt.microbatches, got, tt.want)
			}
		})
	}
}

func TestPPHandoffBytes(t *testing.T) {
	llama1B := testLlama1BShape()
	llama1BDefaultAct := llama1B
	llama1BDefaultAct.ActivationBytes = 0
	llama1BBF16Act := llama1B
	llama1BBF16Act.ActivationBytes = 2

	tests := []struct {
		name    string
		shape   PPModelShape
		rows    int
		want    int64
		wantErr bool
	}{
		{"1B 512 rows fp32", llama1B, 512, 512 * 2048 * 4, false},
		{"1B 1 row default fp32", llama1BDefaultAct, 1, 2048 * 4, false},
		{"1B 256 rows bf16", llama1BBF16Act, 256, 256 * 2048 * 2, false},
		{"zero rows", llama1B, 0, 0, true},
		{"negative rows", llama1B, -4, 0, true},
		{"invalid shape", PPModelShape{}, 64, 0, true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := PPHandoffBytes(tt.shape, tt.rows)
			if (err != nil) != tt.wantErr {
				t.Fatalf("PPHandoffBytes err = %v, wantErr %v", err, tt.wantErr)
			}
			if !tt.wantErr && got != tt.want {
				t.Errorf("PPHandoffBytes = %d, want %d", got, tt.want)
			}
		})
	}
}

func TestPartitionLayers(t *testing.T) {
	tests := []struct {
		name    string
		layers  int
		stages  int
		want    []PPStageRange
		wantErr bool
	}{
		{"16/1", 16, 1, []PPStageRange{{0, 16}}, false},
		{"16/2", 16, 2, []PPStageRange{{0, 8}, {8, 16}}, false},
		{"16/3 uneven", 16, 3, []PPStageRange{{0, 6}, {6, 11}, {11, 16}}, false},
		{"28/3 uneven", 28, 3, []PPStageRange{{0, 10}, {10, 19}, {19, 28}}, false},
		{"4/4", 4, 4, []PPStageRange{{0, 1}, {1, 2}, {2, 3}, {3, 4}}, false},
		{"stages exceed layers", 4, 5, nil, true},
		{"zero stages", 16, 0, nil, true},
		{"zero layers", 0, 2, nil, true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := PartitionLayers(tt.layers, tt.stages)
			if (err != nil) != tt.wantErr {
				t.Fatalf("PartitionLayers(%d, %d) err = %v, wantErr %v", tt.layers, tt.stages, err, tt.wantErr)
			}
			if tt.wantErr {
				return
			}
			if len(got) != len(tt.want) {
				t.Fatalf("len = %d, want %d", len(got), len(tt.want))
			}
			for i := range got {
				if got[i] != tt.want[i] {
					t.Errorf("stage %d = %+v, want %+v", i, got[i], tt.want[i])
				}
			}
		})
	}
}

func TestPPStageMemory(t *testing.T) {
	shape := testLlama1BShape()
	// Full 1B KV per token: 16 * 2 * 8 * 64 * 2 = 32768 bytes (matches DefaultL4Llama1BCostModel).
	fullKV, err := PPStageKVBytesPerToken(shape, shape.Layers)
	if err != nil {
		t.Fatal(err)
	}
	if fullKV != 32768 {
		t.Fatalf("full KV bytes/token = %d, want 32768", fullKV)
	}
	halfKV, err := PPStageKVBytesPerToken(shape, 8)
	if err != nil {
		t.Fatal(err)
	}
	if halfKV != 16384 {
		t.Fatalf("half KV bytes/token = %d, want 16384", halfKV)
	}

	// Single-stage tied embeddings counts vocab table once; 2-stage duplicates
	// embed on stage 0 and lm-head on stage 1 because they live on separate GPUs.
	w1, err := PPStageWeightBytes(shape, PPStageRange{0, 16}, 1)
	if err != nil {
		t.Fatal(err)
	}
	w2s0, err := PPStageWeightBytes(shape, PPStageRange{0, 8}, 2)
	if err != nil {
		t.Fatal(err)
	}
	w2s1, err := PPStageWeightBytes(shape, PPStageRange{8, 16}, 2)
	if err != nil {
		t.Fatal(err)
	}
	vocabBytes := int64(shape.VocabSize) * int64(shape.HiddenSize) * int64(shape.WeightBytes)
	finalNormBytes := int64(shape.HiddenSize) * 2
	if got := (w2s0 + w2s1) - w1; got != vocabBytes {
		t.Errorf("2-stage tied weight delta = %d, want %d (one vocab table)", got, vocabBytes)
	}
	if got := w2s1 - w2s0; got != finalNormBytes {
		t.Errorf("stage1 - stage0 weight delta = %d, want %d (final RMSNorm)", got, finalNormBytes)
	}

	// Middle stage in 3-stage split holds neither embed nor lm-head/final-norm.
	w3mid, err := PPStageWeightBytes(shape, PPStageRange{6, 11}, 3)
	if err != nil {
		t.Fatal(err)
	}
	w3s0, err := PPStageWeightBytes(shape, PPStageRange{0, 5}, 3)
	if err != nil {
		t.Fatal(err)
	}
	if got := w3s0 - w3mid; got != vocabBytes {
		t.Errorf("stage0(5L) - middle(5L) = %d, want %d (embed table)", got, vocabBytes)
	}
}

func TestPPReceiptValidation(t *testing.T) {
	tests := []struct {
		name    string
		edit    func(*PPOpProfile)
		wantErr bool
		wantOwe bool
	}{
		{"valid", func(*PPOpProfile) {}, false, false},
		{"missing gpu", func(p *PPOpProfile) { p.Receipt.GPU = "" }, true, true},
		{"missing commit", func(p *PPOpProfile) { p.Receipt.Commit = "" }, true, true},
		{"missing source path", func(p *PPOpProfile) { p.Receipt.SourcePath = "" }, true, true},
		{"short sha256", func(p *PPOpProfile) { p.Receipt.SHA256 = "abcd" }, true, true},
		{"non-hex sha256", func(p *PPOpProfile) { p.Receipt.SHA256 = strings.Repeat("zz", 32) }, true, true},
		{"no ops", func(p *PPOpProfile) { p.OpMS = nil }, true, true},
		{"zero composition", func(p *PPOpProfile) { p.Receipt.DecodeRows, p.Receipt.PromptRows = 0, 0 }, true, false},
		{"negative op time", func(p *PPOpProfile) { p.OpMS["qkv"] = -1 }, true, false},
		{"nan host time", func(p *PPOpProfile) { p.HostMS = math.NaN() }, true, false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			p := testGB10Profile()
			tt.edit(&p)
			err := p.Validate()
			if (err != nil) != tt.wantErr {
				t.Fatalf("Validate() err = %v, wantErr %v", err, tt.wantErr)
			}
			if tt.wantOwe && !errors.Is(err, ErrOwed) {
				t.Errorf("Validate() err = %v, want wrapping ErrOwed", err)
			}
		})
	}
}

func TestPPOpProfileFromPDCost(t *testing.T) {
	sha := strings.Repeat("cd", 32)
	makeModel := func(kind string) *pdcost.Model {
		return &pdcost.Model{
			Version: 1,
			Provenance: pdcost.Provenance{
				Kind:     kind,
				Commit:   "a1ff854ae4",
				GPU:      "NVIDIA GB10 (sm_121)",
				Driver:   "580.178.04",
				Workload: "prefill-512",
				Shape: pdcost.Shape{
					ConfigSHA256: sha,
					Model:        "Llama-3.2-1B-Instruct",
					DType:        "bf16",
					Layers:       16,
					KVHeads:      8,
					HeadDim:      64,
					ElementBytes: 2,
				},
				Sources: []pdcost.Source{{Path: "gb10-spans.jsonl", SHA256: sha}},
			},
			TrainingIDs:    []string{"s1"},
			TrainingHashes: []string{sha},
			Pieces: []pdcost.Piece{
				{
					MaxDecodeRows: 16,
					Min:           pdcost.Composition{DecodeRows: 0, PromptRows: 64, ContextTokens: 512},
					Max:           pdcost.Composition{DecodeRows: 16, PromptRows: 512, ContextTokens: 4096},
					HostMS:        0.25,
					Ops: map[string]pdcost.Coefficients{
						"embed":   {0.10, 0, 0.0002, 0},
						"qkv":     {1.00, 0, 0.0080, 0},
						"lm-head": {0.40, 0, 0.0010, 0},
					},
				},
			},
		}
	}

	inEnv := pdcost.Composition{DecodeRows: 0, PromptRows: 512, ContextTokens: 2048}
	prof, err := PPOpProfileFromPDCost(makeModel(pdcost.MeasurementNative), inEnv)
	if err != nil {
		t.Fatalf("native in-envelope failed: %v", err)
	}
	if prof.Receipt.GPU != "NVIDIA GB10 (sm_121)" || prof.Receipt.SHA256 != sha {
		t.Errorf("unexpected receipt: %+v", prof.Receipt)
	}
	if !prof.Fitted {
		t.Errorf("PPOpProfileFromPDCost Fitted = false, want true")
	}
	if len(prof.OpMS) != 3 {
		t.Errorf("got %d ops, want 3", len(prof.OpMS))
	}

	// Evaluating a pdcost-fitted profile must tag all compute rows [derived]
	// (never [measured]) with receipt citation and the derivation rule.
	rep, err := EvaluatePP(PPConfig{
		Shape:         testLlama1BShape(),
		Stages:        2,
		Microbatches:  4,
		StepRows:      512,
		ContextTokens: 2048,
		OpProfile:     prof,
	})
	if err != nil {
		t.Fatalf("EvaluatePP(pdcost profile): %v", err)
	}
	var stageDerivedCount int
	for _, row := range rep.Rows {
		if row.Basis == PPBasisMeasured {
			t.Errorf("pdcost-fitted row %q must not be tagged [measured]", row.Metric)
		}
		switch row.Metric {
		case "total_step_compute_ms":
			if row.Basis != PPBasisDerived || row.Receipt == "" || row.Rule != "pdcost fit" {
				t.Errorf("total_step_compute_ms = %+v, want [derived] with receipt and rule %q", row, "pdcost fit")
			}
		case "stage_compute_ms":
			stageDerivedCount++
			const wantRule = "layer-proportional split of pdcost fit"
			if row.Basis != PPBasisDerived || row.Receipt == "" || row.Rule != wantRule {
				t.Errorf("stage_compute_ms = %+v, want [derived] with receipt and rule %q", row, wantRule)
			}
		case "bottleneck_stage_compute_ms":
			if row.Basis != PPBasisDerived || row.Receipt == "" || !strings.Contains(row.Rule, "layer-proportional split of pdcost fit") {
				t.Errorf("bottleneck_stage_compute_ms = %+v, want [derived] with receipt and split rule", row)
			}
		}
	}
	if stageDerivedCount != 2 {
		t.Errorf("saw %d stage_compute_ms rows, want 2", stageDerivedCount)
	}
	table, err := FormatPPReport(rep)
	if err != nil {
		t.Fatalf("FormatPPReport(pdcost profile): %v", err)
	}
	if !strings.Contains(table, string(PPBasisDerived)) || !strings.Contains(table, "rule=layer-proportional split of pdcost fit") {
		t.Errorf("formatted pdcost report missing [derived] tag or rule:\n%s", table)
	}

	// Synthetic pdcost models must be rejected with ErrOwed.
	if _, err := PPOpProfileFromPDCost(makeModel(pdcost.MeasurementSynthetic), inEnv); !errors.Is(err, ErrOwed) {
		t.Errorf("synthetic model err = %v, want ErrOwed", err)
	}

	// Extrapolated compositions must be rejected with ErrOwed.
	outEnv := pdcost.Composition{DecodeRows: 0, PromptRows: 1024, ContextTokens: 2048}
	if _, err := PPOpProfileFromPDCost(makeModel(pdcost.MeasurementNative), outEnv); !errors.Is(err, ErrOwed) {
		t.Errorf("extrapolated err = %v, want ErrOwed", err)
	}
}

func TestEvaluatePP(t *testing.T) {
	shape := testLlama1BShape()
	prof := testGB10Profile()
	// Per-layer total in testGB10Profile: 1.60+4.80+0.80+3.20+3.20+6.40+0.80+4.80 = 25.60 ms (1.60 ms/layer).
	// First-stage op (embed): 0.20 ms.
	// Last-stage ops (final-norm + lm-head + argmax): 0.10 + 0.90 + 0.05 = 1.05 ms.
	// Total measured op time: 26.85 ms.
	const (
		perLayerMS = 1.60
		firstMS    = 0.20
		lastMS     = 1.05
		totalMS    = 26.85
	)

	tests := []struct {
		name         string
		stages       int
		ranges       []PPStageRange
		microbatches int
		stepRows     int
		ctxTokens    int
		link         *PPLinkSpec
		wantBubble   float64
		wantCompute  []float64
	}{
		{
			name:         "2-stage balanced no link",
			stages:       2,
			microbatches: 4,
			stepRows:     512,
			ctxTokens:    2048,
			wantBubble:   0.2,
			wantCompute:  []float64{8*perLayerMS + firstMS, 8*perLayerMS + lastMS},
		},
		{
			name:         "3-stage uneven with unverified link",
			stages:       3,
			microbatches: 6,
			stepRows:     512,
			ctxTokens:    4096,
			link:         &PPLinkSpec{Name: "pcie-gen5-x16-assumed", BandwidthGBps: 50.0, LatencyMS: 0.02},
			wantBubble:   2.0 / 8.0,
			wantCompute:  []float64{6*perLayerMS + firstMS, 5 * perLayerMS, 5*perLayerMS + lastMS},
		},
		{
			name:         "custom asymmetric 2-stage",
			stages:       2,
			ranges:       []PPStageRange{{0, 4}, {4, 16}},
			microbatches: 8,
			stepRows:     256,
			ctxTokens:    1024,
			wantBubble:   1.0 / 9.0,
			wantCompute:  []float64{4*perLayerMS + firstMS, 12*perLayerMS + lastMS},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			cfg := PPConfig{
				Shape:         shape,
				Stages:        tt.stages,
				StageRanges:   tt.ranges,
				Microbatches:  tt.microbatches,
				StepRows:      tt.stepRows,
				ContextTokens: tt.ctxTokens,
				OpProfile:     prof,
				Link:          tt.link,
			}
			rep, err := EvaluatePP(cfg)
			if err != nil {
				t.Fatalf("EvaluatePP: %v", err)
			}
			if math.Abs(rep.BubbleFraction-tt.wantBubble) > 1e-12 {
				t.Errorf("BubbleFraction = %g, want %g", rep.BubbleFraction, tt.wantBubble)
			}
			wantHandoff := int64(tt.stepRows) * int64(shape.HiddenSize) * 4
			if rep.HandoffBytes != wantHandoff {
				t.Errorf("HandoffBytes = %d, want %d", rep.HandoffBytes, wantHandoff)
			}
			if math.Abs(rep.TotalOpMS-totalMS) > 1e-9 {
				t.Errorf("TotalOpMS = %g, want %g", rep.TotalOpMS, totalMS)
			}

			var sumCompute float64
			var sumKVPerTok int64
			var maxStage float64
			for i, sr := range rep.StageReports {
				if math.Abs(sr.ComputeMS-tt.wantCompute[i]) > 1e-9 {
					t.Errorf("stage %d ComputeMS = %g, want %g", i, sr.ComputeMS, tt.wantCompute[i])
				}
				sumCompute += sr.ComputeMS
				sumKVPerTok += sr.KVBytesPerToken
				if sr.ComputeMS > maxStage {
					maxStage = sr.ComputeMS
				}
			}
			if math.Abs(sumCompute-totalMS) > 1e-9 {
				t.Errorf("stage compute sum = %g, want %g (conservation violated)", sumCompute, totalMS)
			}
			if math.Abs(rep.BottleneckStageMS-maxStage) > 1e-9 {
				t.Errorf("BottleneckStageMS = %g, want %g", rep.BottleneckStageMS, maxStage)
			}
			if sumKVPerTok != 32768 {
				t.Errorf("stage KV/token sum = %d, want 32768", sumKVPerTok)
			}

			// Verify every row carries a valid basis tag and proper receipt/rule/unverified semantics.
			seenLinkRow := false
			for _, row := range rep.Rows {
				if !row.Basis.Valid() {
					t.Errorf("row %q has invalid basis %q", row.Metric, row.Basis)
				}
				if row.Basis == PPBasisMeasured && row.Receipt == "" {
					t.Errorf("measured row %q missing receipt", row.Metric)
				}
				if row.Basis == PPBasisDerived {
					if row.Receipt == "" {
						t.Errorf("derived row %q missing receipt", row.Metric)
					}
					if row.Rule == "" {
						t.Errorf("derived row %q missing rule", row.Metric)
					}
				}
				switch row.Metric {
				case "total_step_compute_ms":
					if row.Basis != PPBasisMeasured {
						t.Errorf("raw capture total_step_compute_ms basis = %q, want %q", row.Basis, PPBasisMeasured)
					}
				case "stage_compute_ms", "bottleneck_stage_compute_ms":
					if row.Basis != PPBasisDerived {
						t.Errorf("split row %q basis = %q, want %q", row.Metric, row.Basis, PPBasisDerived)
					}
				}
				if row.Metric == "handoff_link_time_ms" {
					seenLinkRow = true
					if row.Basis != PPBasisUnverified {
						t.Errorf("handoff_link_time_ms basis = %q, want %q", row.Basis, PPBasisUnverified)
					}
					if tt.link == nil && row.Value != "owed" {
						t.Errorf("handoff_link_time_ms without link = %q, want \"owed\"", row.Value)
					}
					if tt.link != nil {
						wantTime := tt.link.LatencyMS + float64(wantHandoff)/(tt.link.BandwidthGBps*1e6)
						if rep.HandoffTimeMS == nil || math.Abs(*rep.HandoffTimeMS-wantTime) > 1e-9 {
							t.Errorf("HandoffTimeMS = %v, want %g", rep.HandoffTimeMS, wantTime)
						}
					}
				}
			}
			if !seenLinkRow {
				t.Error("missing handoff_link_time_ms row")
			}

			// Verify formatted markdown output carries basis tag on every data row
			// and never prints a TP-vs-PP crossover.
			table, err := FormatPPReport(rep)
			if err != nil {
				t.Fatalf("FormatPPReport: %v", err)
			}
			lower := strings.ToLower(table)
			for _, forbidden := range []string{"crossover", "tp-vs-pp", "tp vs pp"} {
				if strings.Contains(lower, forbidden) {
					t.Errorf("formatted report must not print TP-vs-PP crossover (found %q)", forbidden)
				}
			}
			lines := strings.Split(strings.TrimSpace(table), "\n")
			if len(lines) != len(rep.Rows)+2 {
				t.Fatalf("table lines = %d, want %d", len(lines), len(rep.Rows)+2)
			}
			for _, line := range lines[2:] {
				hasTag := strings.Contains(line, string(PPBasisMeasured)) ||
					strings.Contains(line, string(PPBasisDerived)) ||
					strings.Contains(line, string(PPBasisModel)) ||
					strings.Contains(line, string(PPBasisUnverified))
				if !hasTag {
					t.Errorf("formatted row lacks basis tag: %s", line)
				}
			}
		})
	}
}

func TestFormatPPReportRejectsMissingBasisOrReceipt(t *testing.T) {
	receipt := "gpu=GB10 commit=a1ff854ae4 sha256=abababababab src=gb10.jsonl"
	tests := []struct {
		name string
		row  PPRow
	}{
		{"empty basis", PPRow{Metric: "pipeline_bubble", Stage: -1, Value: "0.2", Basis: ""}},
		{"unknown basis", PPRow{Metric: "pipeline_bubble", Stage: -1, Value: "0.2", Basis: "[spec]"}},
		{"measured without receipt", PPRow{Metric: "total_step_compute_ms", Stage: -1, Value: "26.85", Basis: PPBasisMeasured}},
		{"measured on stage split row", PPRow{Metric: "stage_compute_ms", Stage: 0, Value: "12.0", Basis: PPBasisMeasured, Receipt: receipt}},
		{"measured on bottleneck split row", PPRow{Metric: "bottleneck_stage_compute_ms", Stage: -1, Value: "12.0", Basis: PPBasisMeasured, Receipt: receipt}},
		{"derived without receipt", PPRow{Metric: "stage_compute_ms", Stage: 0, Value: "12.0", Basis: PPBasisDerived, Rule: "layer-proportional split of pdcost fit"}},
		{"derived without rule", PPRow{Metric: "stage_compute_ms", Stage: 0, Value: "12.0", Basis: PPBasisDerived, Receipt: receipt}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			rep := &PPReport{Rows: []PPRow{tt.row}}
			if _, err := FormatPPReport(rep); err == nil {
				t.Errorf("FormatPPReport accepted invalid row %+v", tt.row)
			}
		})
	}

	// Valid [derived] row with receipt and rule must succeed and render both.
	validRep := &PPReport{Rows: []PPRow{{
		Metric:  "stage_compute_ms",
		Stage:   0,
		Value:   "12.0000",
		Unit:    "ms",
		Basis:   PPBasisDerived,
		Receipt: receipt,
		Rule:    "layer-proportional split of pdcost fit",
	}}}
	got, err := FormatPPReport(validRep)
	if err != nil {
		t.Fatalf("FormatPPReport rejected valid [derived] row: %v", err)
	}
	if !strings.Contains(got, string(PPBasisDerived)) || !strings.Contains(got, receipt) || !strings.Contains(got, "rule=layer-proportional split of pdcost fit") {
		t.Errorf("formatted valid [derived] row missing tag, receipt, or rule:\n%s", got)
	}
}
