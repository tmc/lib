package main

import (
	"bytes"
	"crypto/sha256"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestBatchArgmaxCampaignOracle(t *testing.T) {
	for _, vocab := range []int{2, 257, 513, 128256} {
		logits := make([]float32, vocab)
		for trial, want := range batchArgmaxCampaignExpected(vocab) {
			batchArgmaxCampaignLogits(logits, trial)
			best := 0
			for i := 1; i < len(logits); i++ {
				if logits[i] > logits[best] {
					best = i
				}
			}
			if int32(best) != want {
				t.Fatalf("vocab %d trial %d reference = %d, want %d", vocab, trial, best, want)
			}
			if trial == 1 && (best == vocab-1 || logits[best] != logits[vocab-1]) {
				t.Fatalf("vocab %d should select the smaller tied token", vocab)
			}
		}
	}
	var b bytes.Buffer
	if err := runBatchArgmaxCampaign([]string{"-oracle", "-vocab=513"}, &b); err != nil {
		t.Fatal(err)
	}
	const want = "batch-argmax-ok vocab=513 iterations=2 output_sha256="
	if !strings.HasPrefix(b.String(), want) || b.Len() != len(want)+65 {
		t.Fatalf("oracle output %q", b.String())
	}
	for _, args := range [][]string{
		{"-oracle", "-vocab=1"},
		{"-oracle", "-vocab=4194305"},
		{"-oracle", "-output-digest-file=ignored"},
		{"-prepare-dir=new"},
		{"-prepare-dir=new", "-prepare-baseline-only", "-candidate-source=both"},
		{"-prepare-baseline-only"},
		{"-cubin=file", "-artifact-sha256s=both", "-pilot-baseline-sha256=one", "-output-digest-file=out"},
		{"-cubin=file"},
	} {
		if err := runBatchArgmaxCampaign(args, &b); err == nil {
			t.Errorf("accepted %v", args)
		}
	}
}

func TestBatchArgmaxCampaignRefusesUnauditedImage(t *testing.T) {
	path := filepath.Join(t.TempDir(), "candidate.cubin")
	data := []byte("not a cubin")
	if err := os.WriteFile(path, data, 0600); err != nil {
		t.Fatal(err)
	}
	hash := fmt.Sprintf("%x", sha256.Sum256(data))
	other := strings.Repeat("1", 64)
	tests := []struct {
		pins, errorText string
	}{
		{hash + "," + hash, "two distinct"},
		{other + "," + strings.Repeat("2", 64), "differs from the audited arms"},
		{hash + "," + other, "EOF"},
	}
	for _, tt := range tests {
		if _, err := readBatchArgmaxCampaignImage(path, tt.pins, ""); err == nil || !strings.Contains(err.Error(), tt.errorText) {
			t.Errorf("%s: read error %v, want %s", tt.pins, err, tt.errorText)
		}
	}
}

func TestBatchArgmaxCampaignCandidateSource(t *testing.T) {
	var out bytes.Buffer
	if err := runBatchArgmaxCampaign([]string{"-emit-candidate-source", "-max-registers=48"}, &out); err != nil {
		t.Fatal(err)
	}
	const injected = "__maxnreg__(48) "
	changed := out.String()
	if strings.Count(changed, injected) != 1 || strings.Replace(changed, injected, "", 1) != ForwardKernelsCUDA ||
		!strings.Contains(changed, injected+"BatchArgmax(") {
		t.Fatal("candidate changed bytes outside the BatchArgmax qualifier")
	}
	for _, invalid := range []string{
		strings.Replace(ForwardKernelsCUDA, "void BatchArgmax(", "void __launch_bounds__(256) BatchArgmax(", 1),
		ForwardKernelsCUDA + ForwardKernelsCUDA,
	} {
		if _, err := batchArgmaxCandidateSource(invalid, 48); err == nil {
			t.Fatal("accepted a changed or ambiguous BatchArgmax declaration")
		}
	}
	for _, args := range [][]string{
		{"-emit-candidate-source"},
		{"-emit-candidate-source", "-max-registers=256"},
		{"-emit-candidate-source", "-max-registers=48", "-oracle"},
		{"-oracle", "-max-registers=48"},
	} {
		out.Reset()
		if err := runBatchArgmaxCampaign(args, &out); err == nil || out.Len() != 0 {
			t.Errorf("invalid arguments %v produced output or did not fail", args)
		}
	}
}
