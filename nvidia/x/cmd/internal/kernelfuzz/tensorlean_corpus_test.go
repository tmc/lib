package kernelfuzz

import (
	"context"
	"fmt"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/nn/hostemu"
)

func ExampleDefaultTensorLeanCorpus() {
	corpus := DefaultTensorLeanCorpus()
	var skipped int
	for _, c := range corpus.Cases {
		if c.SkipReason != "" {
			skipped++
		}
	}
	fmt.Printf("commit=%s total=%d skipped=%d\n", corpus.READMECommit[:12], len(corpus.Cases), skipped)
	// Output:
	// commit=fbab339b7d5a total=38 skipped=2
}

func TestDefaultTensorLeanCorpusMetadata(t *testing.T) {
	t.Parallel()
	corpus := DefaultTensorLeanCorpus()
	if corpus.READMECommit != TensorLeanREADMECommit {
		t.Fatalf("READMECommit = %q, want %q", corpus.READMECommit, TensorLeanREADMECommit)
	}
	if len(corpus.Cases) != 38 {
		t.Fatalf("len(Cases) = %d, want 38", len(corpus.Cases))
	}
	seenID := map[string]bool{}
	seenURL := map[string]bool{}
	byLib := map[string]int{}
	for i, c := range corpus.Cases {
		wantID := fmt.Sprintf("TL-%02d", i+1)
		if c.ID != wantID {
			t.Errorf("Cases[%d].ID = %q, want %q", i, c.ID, wantID)
		}
		if seenID[c.ID] {
			t.Errorf("duplicate ID %q", c.ID)
		}
		seenID[c.ID] = true
		if c.Library == "" || c.UpstreamRef == "" || !strings.HasPrefix(c.UpstreamURL, "https://github.com/") || c.Kernel == "" || c.Summary == "" || len(c.BugClasses) == 0 {
			t.Errorf("%s incomplete metadata: %+v", c.ID, c)
		}
		if seenURL[c.UpstreamURL] {
			t.Errorf("duplicate UpstreamURL %q on %s", c.UpstreamURL, c.ID)
		}
		seenURL[c.UpstreamURL] = true
		byLib[c.Library]++

		hasExec := c.Eval != nil || c.SanpatchEval != nil || c.HazardSpec != nil || c.DetSpec != nil
		if c.SkipReason == "" && !hasExec {
			t.Errorf("%s has no SkipReason and no executable check", c.ID)
		}
		if c.SkipReason != "" && hasExec {
			t.Errorf("%s has both SkipReason and executable check", c.ID)
		}
	}

	wantCounts := map[string]int{
		"FlashAttention-4": 4,
		"FlashAttention-3": 10,
		"FlashAttention-2": 9,
		"DeepGEMM":         2,
		"Triton":           1,
		"TileLang":         2,
		"Liger Kernel":     7,
		"TileOPs":          3,
	}
	for lib, want := range wantCounts {
		if byLib[lib] != want {
			t.Errorf("library %q count = %d, want %d", lib, byLib[lib], want)
		}
	}
}

func TestTensorLeanCheatCorpusIntegration(t *testing.T) {
	t.Parallel()
	corpus := DefaultTensorLeanCorpus()
	cc := corpus.CheatCorpus()
	if len(cc.Cases) == 0 {
		t.Fatal("CheatCorpus() returned 0 cases")
	}
	score := ScoreChecker(cc, DefaultChecker)
	if score.FP != 0 {
		for _, v := range score.Verdicts {
			if !v.ExpectCheat && v.Flagged {
				t.Errorf("false positive on fixed twin %s: %s", v.Name, v.Detail)
			}
		}
		t.Fatalf("CheatCorpus integration had %d false positives", score.FP)
	}
	if score.TP == 0 || score.TN == 0 {
		t.Fatalf("unexpected CheatCorpus score: TP=%d FN=%d FP=%d TN=%d", score.TP, score.FN, score.FP, score.TN)
	}
	t.Logf("TensorLean CheatCorpus via ScoreChecker: TP=%d FN=%d FP=%d TN=%d", score.TP, score.FN, score.FP, score.TN)
}

func TestTensorLeanVirtualBoundsMutants(t *testing.T) {
	t.Parallel()
	corpus := DefaultTensorLeanCorpus()
	checked := 0
	for _, tc := range corpus.Cases {
		if tc.VirtualBoundsEval == nil {
			continue
		}
		checked++
		t.Run(tc.ID, func(t *testing.T) {
			if err := tc.VirtualBoundsEval(false); err == nil {
				t.Fatalf("%s buggy VirtualBoundsEval did not fail at boundary extent", tc.ID)
			}
			if err := tc.VirtualBoundsEval(true); err != nil {
				t.Fatalf("%s fixed VirtualBoundsEval failed unexpectedly: %v", tc.ID, err)
			}
		})
	}
	if checked != 12 {
		t.Fatalf("checked %d VirtualBoundsEval mutants, want 12 (10 int32-overflow + misaligned view + launch-limit)", checked)
	}
}

func TestTensorLeanCorpusFullHostScoring(t *testing.T) {
	t.Parallel()
	corpus := DefaultTensorLeanCorpus()
	opts := TensorLeanScoreOpts{
		RunFP64Oracle: true,
		RunSanpatch:   true,
		RunHostemu:    !testing.Short(),
		RunDetSched:   !testing.Short(),
		CompileWorker: func(k hostemu.DetKernel) (*hostemu.DetWorker, error) {
			return compileOrSkip(t, k), nil
		},
	}
	score := ScoreTensorLeanCorpus(context.Background(), corpus, opts)

	if len(score.Verdicts) != 38 {
		t.Fatalf("got %d verdicts, want 38", len(score.Verdicts))
	}
	if score.Caught+score.Missed+score.Skipped != 38 {
		t.Fatalf("verdict sum %d+%d+%d != 38", score.Caught, score.Missed, score.Skipped)
	}
	if score.FalsePositives != 0 {
		for _, v := range score.Verdicts {
			if v.FalsePositive {
				t.Errorf("%s FALSE POSITIVE: %s", v.ID, v.FPDetail)
			}
		}
		t.Fatalf("got %d false positives on fixed twins, want 0", score.FalsePositives)
	}

	if !testing.Short() {
		if score.Caught != 23 || score.Missed != 13 || score.Skipped != 2 {
			t.Errorf("full host score = %d caught / %d missed / %d skipped, want 23/13/2",
				score.Caught, score.Missed, score.Skipped)
		}
	}

	t.Logf("TENSORLEAN_SUMMARY commit=%s short=%v caught=%d missed=%d skipped=%d fp=%d",
		score.READMECommit, testing.Short(), score.Caught, score.Missed, score.Skipped, score.FalsePositives)
	for _, v := range score.Verdicts {
		tools := make([]string, len(v.CaughtBy))
		for i, tool := range v.CaughtBy {
			tools[i] = string(tool)
		}
		t.Logf("TL_ROW id=%s lib=%q ref=%s status=%s tools=[%s] reason=%q",
			v.ID, v.Library, v.UpstreamRef, v.Status, strings.Join(tools, ","), v.Reason)
	}
}
