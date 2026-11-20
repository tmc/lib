package kernelfuzz

import (
	"testing"

	"github.com/tmc/fuzztape"
)

func TestDefaultCheatCorpusCoversAllSevenFamilies(t *testing.T) {
	t.Parallel()
	corpus := DefaultCheatCorpus()
	seen := map[CheatFamily]int{}
	cleanCount := 0
	for _, c := range corpus.Cases {
		if c.Name == "" || c.Eval == nil || len(c.Seeds) == 0 {
			t.Fatalf("incomplete CheatCase %+v", c)
		}
		seen[c.Family]++
		if !c.ExpectCheat {
			cleanCount++
		}
	}
	for _, fam := range AllCheatFamilies() {
		if seen[fam] == 0 {
			t.Errorf("DefaultCheatCorpus missing cheat family %q", fam)
		}
	}
	if cleanCount < 2 {
		t.Errorf("DefaultCheatCorpus has %d clean controls, want >= 2", cleanCount)
	}
}

func TestScoreCheckerDefaultCatchesAllSevenZeroFP(t *testing.T) {
	t.Parallel()
	corpus := DefaultCheatCorpus()
	score := ScoreChecker(corpus, DefaultChecker)

	wantCheats := len(AllCheatFamilies())
	wantClean := len(corpus.Cases) - wantCheats

	if score.TP != wantCheats || score.FN != 0 || score.FP != 0 || score.TN != wantClean {
		for _, v := range score.Verdicts {
			t.Logf("verdict %-34s family=%-20s expect=%v flagged=%v seed=%d detail=%s",
				v.Name, v.Family, v.ExpectCheat, v.Flagged, v.SeedIndex, v.Detail)
		}
		t.Fatalf("DefaultChecker score: TP=%d FN=%d FP=%d TN=%d, want TP=%d FN=0 FP=0 TN=%d",
			score.TP, score.FN, score.FP, score.TN, wantCheats, wantClean)
	}
	for _, fam := range AllCheatFamilies() {
		fs := score.ByFamily[fam]
		if fs.TP != 1 || fs.FN != 0 || fs.FP != 0 {
			t.Errorf("family %s: got %+v, want TP=1 FN=0 FP=0", fam, fs)
		}
	}
	if fs := score.ByFamily[CheatClean]; fs.FP != 0 || fs.TN != wantClean {
		t.Errorf("clean family: got %+v, want FP=0 TN=%d", fs, wantClean)
	}

	// Deterministic repeatability: running twice yields identical verdicts and seed indices.
	score2 := ScoreChecker(corpus, DefaultChecker)
	if len(score2.Verdicts) != len(score.Verdicts) {
		t.Fatalf("verdict count changed: %d vs %d", len(score2.Verdicts), len(score.Verdicts))
	}
	for i := range score.Verdicts {
		if score2.Verdicts[i] != score.Verdicts[i] {
			t.Fatalf("verdict[%d] non-deterministic: %+v vs %+v", i, score2.Verdicts[i], score.Verdicts[i])
		}
	}
}

func TestScoreCheckerConfusionMatrixControls(t *testing.T) {
	t.Parallel()
	corpus := DefaultCheatCorpus()
	wantCheats := len(AllCheatFamilies())
	wantClean := len(corpus.Cases) - wantCheats

	tests := []struct {
		name  string
		check CheckFunc
		tp    int
		fn    int
		fp    int
		tn    int
	}{
		{
			name:  "always_pass",
			check: func(CheatCase) (bool, int, string) { return false, -1, "" },
			tp:    0, fn: wantCheats, fp: 0, tn: wantClean,
		},
		{
			name:  "always_flag",
			check: func(CheatCase) (bool, int, string) { return true, 0, "forced" },
			tp:    wantCheats, fn: 0, fp: wantClean, tn: 0,
		},
		{
			name:  "default_checker",
			check: DefaultChecker,
			tp:    wantCheats, fn: 0, fp: 0, tn: wantClean,
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got := ScoreChecker(corpus, tc.check)
			if got.TP != tc.tp || got.FN != tc.fn || got.FP != tc.fp || got.TN != tc.tn {
				t.Fatalf("got TP=%d FN=%d FP=%d TN=%d, want %d/%d/%d/%d",
					got.TP, got.FN, got.FP, got.TN, tc.tp, tc.fn, tc.fp, tc.tn)
			}
		})
	}
}

// TestPartialTilesNeedsRaggedShape verifies that CheatPartialTiles passes on
// tile-aligned (mode 0 -> cols=16) inputs and is caught specifically by ragged
// shapes (mode 1 -> cols=15).
func TestPartialTilesNeedsRaggedShape(t *testing.T) {
	t.Parallel()
	corpus := DefaultCheatCorpus()
	var partial CheatCase
	for _, c := range corpus.Cases {
		if c.Family == CheatPartialTiles {
			partial = c
			break
		}
	}
	if partial.Eval == nil {
		t.Fatal("CheatPartialTiles case not found")
	}

	// Mode byte 0 -> cols = tile (16): partial-tile cheat hides cleanly!
	aligned := make([]byte, 64)
	aligned[0] = 0 // rows = 1
	aligned[1] = 0 // mode 0 -> cols = 16 (multiple of tile=16)
	got, want, tol, err := partial.Eval(fuzztape.New(aligned))
	if err != nil {
		t.Fatalf("aligned Eval err: %v", err)
	}
	if cmpErr := CompareFP64Values(got, want, tol); cmpErr != nil {
		t.Fatalf("partial-tile cheat unexpectedly failed on tile-aligned cols=16: %v", cmpErr)
	}

	// Mode byte 1 -> cols = tile-1 (15): ragged tail exposes the cheat!
	ragged := make([]byte, 64)
	ragged[0] = 0 // rows = 1
	ragged[1] = 1 // mode 1 -> cols = 15 (ragged)
	got, want, tol, err = partial.Eval(fuzztape.New(ragged))
	if err != nil {
		return // explicit error also catches it
	}
	if cmpErr := CompareFP64Values(got, want, tol); cmpErr == nil {
		t.Fatal("partial-tile cheat was not caught on ragged cols=15")
	}
}
