package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"math/rand/v2"
	"strings"
	"testing"

	"github.com/tmc/lib/examples/internal/pdcost"
)

// chunkInput returns split input for chunk-size configurations whose gemm
// costs 0.5 + 0.02/decode row + 0.004/prompt row with 1% noise.
func chunkInput(t *testing.T, split pdcost.Split, chunks ...int) []byte {
	t.Helper()
	var in struct {
		Split    pdcost.Split           `json:"split"`
		Captures []pdcost.ConfigCapture `json:"captures"`
	}
	in.Split = split
	for _, chunk := range chunks {
		name := fmt.Sprintf("chunk%d", chunk)
		r := rand.New(rand.NewPCG(uint64(chunk), 1))
		c := pdcost.Capture{Provenance: pdcost.Provenance{
			Kind: pdcost.MeasurementSynthetic, Commit: "synthetic", GPU: "test-gpu", Driver: "synthetic", Workload: name,
			Shape:   pdcost.Shape{ConfigSHA256: strings.Repeat("b", 64), Model: "tiny", DType: "bf16", Layers: 1, KVHeads: 1, HeadDim: 1, ElementBytes: 2},
			Sources: []pdcost.Source{{Path: name, SHA256: fmt.Sprintf("%064x", chunk)}},
		}}
		for _, d := range []int{1, 2, 4, 8, 16} {
			for _, p := range []int{0, chunk} {
				gemm := (.5 + .02*float64(d) + .004*float64(p)) * (1 + .01*(2*r.Float64()-1))
				c.Samples = append(c.Samples, pdcost.Sample{ID: fmt.Sprint(d, "/", p), Composition: pdcost.Composition{DecodeRows: d, PromptRows: p, ContextTokens: 128}, HostMS: .1, StepMS: .15 + gemm, OpMS: map[string]float64{"gemm": gemm}})
			}
		}
		in.Captures = append(in.Captures, pdcost.ConfigCapture{Config: pdcost.Config{Name: name, Axes: map[string]float64{"chunk_tokens": float64(chunk)}}, Capture: c})
	}
	data, err := json.Marshal(in)
	if err != nil {
		t.Fatal(err)
	}
	return data
}

func TestRunSplit(t *testing.T) {
	split := pdcost.Split{Name: "chunk", Fit: []string{"chunk512", "chunk2048"}, HeldOut: []string{"chunk1024"}}
	far := pdcost.Split{Name: "far", Fit: []string{"chunk512", "chunk2048"}, HeldOut: []string{"chunk4096"}}
	for _, tt := range []struct {
		name        string
		input       []byte
		seed        uint64
		median, p90 float64
		want        string // error substring; empty for success
	}{
		{"held out", chunkInput(t, split, 512, 2048, 1024), 0, 10, 20, ""},
		{"shuffled control", chunkInput(t, split, 512, 2048, 1024), 1, 10, 20, "exceeds"},
		{"shuffled control median", chunkInput(t, split, 512, 2048, 1024), 1, 10, -1, "median step error"},
		{"shuffled control p90", chunkInput(t, split, 512, 2048, 1024), 1, -1, 20, "p90 step error"},
		{"nothing inside", chunkInput(t, far, 512, 2048, 4096), 0, 10, 20, "no held-out configuration inside"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			var out bytes.Buffer
			model, err := runSplit(bytes.NewReader(tt.input), []int{64}, tt.seed, tt.median, tt.p90, &out)
			if tt.want == "" && err != nil || tt.want != "" && (err == nil || !strings.Contains(err.Error(), tt.want)) {
				t.Fatalf("runSplit error %v, want %q\n%s", err, tt.want, out.Bytes())
			}
			if model == nil || model.Split == nil || !strings.Contains(out.String(), `"split_sha256"`) {
				t.Fatalf("no model or report:\n%s", out.Bytes())
			}
		})
	}
	bad := bytes.Replace(chunkInput(t, split, 512, 2048, 1024), []byte(`"split":{`), []byte(`"split":{"extra":1,`), 1)
	if _, err := runSplit(bytes.NewReader(bad), []int{64}, 0, -1, -1, new(bytes.Buffer)); err == nil {
		t.Fatal("accepted an unknown field")
	}
}
