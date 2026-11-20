package receipt_test

import (
	"bytes"
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/host/receipt"
)

var updateQuality = flag.Bool("update-quality", false, "rewrite testdata/quality vectors")

func TestQualityFloor(t *testing.T) {
	tests := []struct {
		name    string
		metric  receipt.QualityMetric
		n       int64
		maxDrop float64
		want    bool
	}{
		{"below MinQualityN", receipt.MetricMeanLogprob, 99, 1, false},
		{"unbounded at MinQualityN", receipt.MetricMeanLogprob, 100, 0, true},
		{"n=20 never", receipt.MetricExactMatch, 20, 1, false},
		{"rule of three exact", receipt.MetricExactMatch, 300, 0.01, true},
		{"rule of three short", receipt.MetricExactMatch, 299, 0.01, false},
		{"max_drop 0 bounded", receipt.MetricRecallAtK, 1 << 40, 0, false},
		{"max_drop 0.02 at 150", receipt.MetricRecallAtK, 150, 0.02, true},
		{"NaN", receipt.MetricExactMatch, 1000, math.NaN(), false},
		{"Inf", receipt.MetricExactMatch, 1000, math.Inf(1), false},
		{"negative", receipt.MetricExactMatch, 1000, -1, false},
		{"0.1 at 30 fails MinQualityN", receipt.MetricExactMatch, 30, 0.1, false},
		{"0.1 at 100", receipt.MetricExactMatch, 100, 0.1, true},
		// The floor reads max_drop as its shortest decimal: binary64 0.03
		// is slightly below 3/100, but 100 * 0.03 meets the floor.
		{"0.03 at 100", receipt.MetricExactMatch, 100, 0.03, true},
		{"0.0075 at 399 is below", receipt.MetricExactMatch, 399, 0.0075, false},
		{"0.0075 at 400", receipt.MetricExactMatch, 400, 0.0075, true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := receipt.QualityFloor(tt.metric, tt.n, tt.maxDrop); got != tt.want {
				t.Errorf("QualityFloor(%s, %d, %v) = %v, want %v", tt.metric, tt.n, tt.maxDrop, got, tt.want)
			}
		})
	}
}

func TestDecideQuality(t *testing.T) {
	em, kl := receipt.MetricExactMatch, receipt.MetricKLMean
	tests := []struct {
		name    string
		metric  receipt.QualityMetric
		n, minN int64
		ci      [2]float64
		maxDrop float64
		want    receipt.QualityVerdict
	}{
		{"underpowered beats a clean interval", em, 20, 300, [2]float64{0, 0}, 0.01, receipt.QualityWithheld},
		{"underpowered beats a clear failure", em, 20, 300, [2]float64{-0.5, -0.4}, 0.01, receipt.QualityWithheld},
		{"pass at the margin", em, 300, 300, [2]float64{-0.01, 0.02}, 0.01, receipt.QualityPass},
		{"gain", em, 300, 300, [2]float64{0.01, 0.02}, 0.01, receipt.QualityPass},
		{"straddle", em, 300, 300, [2]float64{-0.02, 0}, 0.01, receipt.QualityWithheld},
		{"upper bound at the margin straddles", em, 300, 300, [2]float64{-0.02, -0.01}, 0.01, receipt.QualityWithheld},
		{"fail", em, 300, 300, [2]float64{-0.03, -0.0101}, 0.01, receipt.QualityFail},
		{"zero margin pass needs ci0 >= 0", em, 100, 100, [2]float64{0, 0}, 0, receipt.QualityPass},
		{"zero margin small drop straddles", em, 100, 100, [2]float64{-1e-9, 0}, 0, receipt.QualityWithheld},
		{"kl: no divergence passes", kl, 300, 300, [2]float64{0, 0}, 0.01, receipt.QualityPass},
		{"kl: rise within the margin passes", kl, 300, 300, [2]float64{0.002, 0.01}, 0.01, receipt.QualityPass},
		{"kl: rise past the margin fails", kl, 300, 300, [2]float64{0.0101, 0.03}, 0.01, receipt.QualityFail},
		{"kl: straddle", kl, 300, 300, [2]float64{0.005, 0.02}, 0.01, receipt.QualityWithheld},
		{"kl: a fall is not a drop", kl, 300, 300, [2]float64{-0.5, -0.4}, 0.01, receipt.QualityPass},
		{"kl: underpowered", kl, 20, 300, [2]float64{0, 0}, 0.01, receipt.QualityWithheld},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := receipt.DecideQuality(tt.metric, tt.n, tt.minN, tt.ci, tt.maxDrop); got != tt.want {
				t.Errorf("DecideQuality = %s, want %s", got, tt.want)
			}
		})
	}
}

// scoreFile renders per-item scores in the score-file format.
func scoreFile(scores []float64) []byte {
	var b bytes.Buffer
	for i, s := range scores {
		fmt.Fprintf(&b, "{\"item\":\"q%04d\",\"score\":%s}\n", i, jsonFloat(s))
	}
	return b.Bytes()
}

func jsonFloat(x float64) string {
	b, err := json.Marshal(x)
	if err != nil {
		panic(err)
	}
	return string(b)
}

// exactMatch returns n 0/1 scores, each 1 with probability p.
func exactMatch(rng *rand.Rand, n int, p float64) []float64 {
	s := make([]float64, n)
	for i := range s {
		if rng.Float64() < p {
			s[i] = 1
		}
	}
	return s
}

// flip returns a copy of s with each item, with probability lose, set to 0
// if it was 1, and with probability gain set to 1 if it was 0.
func flip(rng *rand.Rand, s []float64, lose, gain float64) []float64 {
	out := make([]float64, len(s))
	for i, x := range s {
		out[i] = x
		r := rng.Float64()
		if x == 1 && r < lose {
			out[i] = 0
		}
		if x == 0 && r < gain {
			out[i] = 1
		}
	}
	return out
}

func newQuality(metric receipt.QualityMetric, k int, minN int64, maxDrop float64, base, cand []byte) *receipt.Quality {
	q := &receipt.Quality{
		Eval:               "synthetic-" + string(metric),
		EvalSetSHA256:      receipt.DigestBytes([]byte("eval set " + string(metric))),
		Scorer:             "receipt-test/" + string(metric) + "@1",
		Metric:             metric,
		K:                  k,
		MinN:               minN,
		Seed:               1,
		BootstrapResamples: receipt.DefaultBootstrapResamples,
		BaseScoresSHA256:   receipt.DigestBytes(base),
		CandScoresSHA256:   receipt.DigestBytes(cand),
		MaxDrop:            maxDrop,
	}
	q.EvalDigest = receipt.QualityEvalDigest(q.EvalSetSHA256, q.Scorer, q.Metric, q.K)
	return q
}

// summarize fills q from the score files it names.
func summarize(t *testing.T, q *receipt.Quality, base, cand []byte) {
	t.Helper()
	r := &receipt.Receipt{Quality: q}
	obs, err := receipt.ScoreFiles{Base: base, Cand: cand}.RunQuality(context.Background(), r)
	if err != nil {
		t.Fatal(err)
	}
	*q = *obs
}

// withQuality returns a copy of the sample receipt carrying q, its check,
// and the top-level verdict that q implies.
func withQuality(t *testing.T, q *receipt.Quality) *receipt.Receipt {
	t.Helper()
	r, _, _ := sampleValidReceipt()
	r.Quality = q
	v := receipt.Fail
	if q.Verdict == receipt.QualityPass {
		v = receipt.Pass
	}
	r.Checks = append(r.Checks, receipt.Check{
		Name:             receipt.CheckPairedQuality,
		DefinitionDigest: receipt.PairedQualityGateDigest(*q),
		Tool:             "qualitypair",
		ToolSHA256:       receipt.DigestBytes([]byte("qualitypair-test-binary")),
		Verdict:          v,
		Detail:           string(q.Verdict),
	})
	r.Verdict = v
	return r
}

// TestQualityPlanted runs the planted cases: base vs base must PASS, an
// underpowered evaluation must be WITHHELD, and lossy candidates must FAIL
// or be WITHHELD, never PASS.
func TestQualityPlanted(t *testing.T) {
	tests := []struct {
		name    string
		n       int
		lose    float64
		gain    float64
		maxDrop float64
		want    []receipt.QualityVerdict
	}{
		{"base vs base", 1000, 0, 0, 0.01, []receipt.QualityVerdict{receipt.QualityPass}},
		{"n=20 identical", 20, 0, 0, 0.01, []receipt.QualityVerdict{receipt.QualityWithheld}},
		{"n=20 broken", 20, 1, 0, 0.01, []receipt.QualityVerdict{receipt.QualityWithheld}},
		{"5% lost", 1000, 0.05, 0, 0.01, []receipt.QualityVerdict{receipt.QualityFail}},
		{"churn hides a 1.5% net drop", 1000, 0.1, 0.1, 0.01, []receipt.QualityVerdict{receipt.QualityFail, receipt.QualityWithheld}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			rng := rand.New(rand.NewPCG(7, 7))
			b := exactMatch(rng, tt.n, 0.6)
			c := flip(rng, b, tt.lose, tt.gain)
			bf, cf := scoreFile(b), scoreFile(c)
			q := newQuality(receipt.MetricExactMatch, 0, 300, tt.maxDrop, bf, cf)
			summarize(t, q, bf, cf)
			found := false
			for _, w := range tt.want {
				found = found || q.Verdict == w
			}
			if !found {
				t.Fatalf("verdict %s (mean_delta=%v ci95=%v), want one of %v", q.Verdict, q.MeanDelta, q.CI95, tt.want)
			}
			r := withQuality(t, q)
			if err := r.Validate(); err != nil {
				t.Fatalf("Validate: %v", err)
			}
		})
	}
}

func TestQualityValidateRejects(t *testing.T) {
	rng := rand.New(rand.NewPCG(3, 3))
	b := exactMatch(rng, 400, 0.6)
	bf := scoreFile(b)
	good := newQuality(receipt.MetricExactMatch, 0, 300, 0.01, bf, bf)
	summarize(t, good, bf, bf)
	if good.Verdict != receipt.QualityPass {
		t.Fatalf("base vs base: %s", good.Verdict)
	}
	if err := withQuality(t, good).Validate(); err != nil {
		t.Fatalf("valid receipt rejected: %v", err)
	}

	tests := []struct {
		name   string
		mutate func(r *receipt.Receipt)
		want   string
	}{
		{"no check", func(r *receipt.Receipt) { r.Checks = r.Checks[:len(r.Checks)-1] }, "without \"paired-quality\" check"},
		{"check without section", func(r *receipt.Receipt) { r.Quality = nil }, "present without quality section"},
		{"check verdict", func(r *receipt.Receipt) { r.Checks[len(r.Checks)-1].Verdict = receipt.Fail }, "disagrees with quality.verdict"},
		{"withheld claimed pass", func(r *receipt.Receipt) {
			r.Quality.N, r.Quality.Tail.N = 20, 20
		}, "contradicts"},
		{"withheld with PASS receipt", func(r *receipt.Receipt) {
			r.Quality.N, r.Quality.Tail.N, r.Quality.Verdict = 20, 20, receipt.QualityWithheld
			r.Checks[len(r.Checks)-1].Verdict = receipt.Fail
		}, "verdict is PASS"},
		{"min_n below floor", func(r *receipt.Receipt) { r.Quality.MinN = 299 }, "below the floor"},
		{"min_n below MinQualityN", func(r *receipt.Receipt) { r.Quality.MinN, r.Quality.MaxDrop = 20, 1 }, "below the floor"},
		{"max_drop zero bounded", func(r *receipt.Receipt) { r.Quality.MaxDrop = 0 }, "below the floor"},
		{"max_drop NaN", func(r *receipt.Receipt) { r.Quality.MaxDrop = math.NaN() }, "max_drop"},
		{"bad metric", func(r *receipt.Receipt) { r.Quality.Metric = "bleu" }, "unknown metric"},
		{"k on exact_match", func(r *receipt.Receipt) { r.Quality.K = 5 }, "is set for metric"},
		{"recall without k", func(r *receipt.Receipt) { r.Quality.Metric = receipt.MetricRecallAtK }, "must be positive for recall_at_k"},
		{"ci does not bracket", func(r *receipt.Receipt) { r.Quality.MeanDelta = 0.5 }, "does not bracket"},
		{"bounded mean", func(r *receipt.Receipt) { r.Quality.BaseMean = 1.5 }, "must lie in [0, 1]"},
		{"bounded ci", func(r *receipt.Receipt) { r.Quality.CI95 = [2]float64{-2, 0}; r.Quality.MeanDelta = -1 }, "must lie in [-1, 1]"},
		{"nonfinite delta", func(r *receipt.Receipt) { r.Quality.MeanDelta = math.Inf(1) }, "must be finite"},
		{"resamples", func(r *receipt.Receipt) { r.Quality.BootstrapResamples = 99 }, "bootstrap_resamples"},
		{"n", func(r *receipt.Receipt) { r.Quality.N = 0 }, "quality.n"},
		{"eval digest form", func(r *receipt.Receipt) { r.Quality.EvalDigest = "sha256:x" }, "eval_digest"},
		{"scores digest form", func(r *receipt.Receipt) { r.Quality.CandScoresSHA256 = "" }, "cand_scores_sha256"},
		{"empty scorer", func(r *receipt.Receipt) { r.Quality.Scorer = " " }, "quality.scorer is empty"},
		{"host path", func(r *receipt.Receipt) { r.Quality.Eval = "/home/x/eval.jsonl" }, "host path"},
		{"bad verdict", func(r *receipt.Receipt) { r.Quality.Verdict = "MAYBE" }, "invalid verdict"},
		{"planted verdict", func(r *receipt.Receipt) {
			if r.Quality.Power.PlantedVerdict == receipt.QualityFail {
				r.Quality.Power.PlantedVerdict = receipt.QualityWithheld
			} else {
				r.Quality.Power.PlantedVerdict = receipt.QualityFail
			}
		}, "planted_verdict"},
		{"planted drop", func(r *receipt.Receipt) { r.Quality.Power.PlantedDrop = r.Quality.MaxDrop }, "planted_drop"},
		{"tail n", func(r *receipt.Receipt) { r.Quality.Tail.N++ }, "quality.tail.n"},
		{"tail over", func(r *receipt.Receipt) { r.Quality.Tail.Over = 3 }, "quality.tail"},
		{"worst count", func(r *receipt.Receipt) { r.Quality.Worst = r.Quality.Worst[:2] }, "quality.worst holds"},
		{"tail max off the worst item", func(r *receipt.Receipt) { r.Quality.Tail.Max = r.Quality.MaxDrop / 2 }, "quality.worst[0]"},
		{"worst ties out of ID order", func(r *receipt.Receipt) {
			w := slices.Clone(r.Quality.Worst)
			w[0], w[1] = w[1], w[0]
			r.Quality.Worst = w
		}, "quality.worst[1] is out of order"},
		{"max_item_drop bounded", func(r *receipt.Receipt) { r.Quality.MaxItemDrop = 0.5 }, "max_item_drop"},
		{"min_base_mean above 1", func(r *receipt.Receipt) { r.Quality.MinBaseMean = 1.5 }, "min_base_mean"},
		{"min_base_mean negative", func(r *receipt.Receipt) { r.Quality.MinBaseMean = -0.1 }, "min_base_mean"},
		{"min_base_mean NaN", func(r *receipt.Receipt) { r.Quality.MinBaseMean = math.NaN() }, "min_base_mean"},
		{"min_base_mean on a continuous metric", func(r *receipt.Receipt) {
			r.Quality.Metric, r.Quality.MinBaseMean = receipt.MetricMeanLogprob, 0.5
		}, "min_base_mean"},
		{"pass below the reference floor", func(r *receipt.Receipt) { r.Quality.MinBaseMean = 1 }, "quality.verdict"},
		{"better on a higher-is-better metric", func(r *receipt.Receipt) { r.Quality.Better = "lower" }, "quality.better"},
		{"kl without better", func(r *receipt.Receipt) {
			r.Quality.Metric, r.Quality.Detail = receipt.MetricKLMean, receipt.QualityProxyOnly
		}, "quality.better"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			q := *good
			r := withQuality(t, &q)
			tt.mutate(r)
			err := r.Validate()
			if err == nil || !strings.Contains(err.Error(), tt.want) {
				t.Fatalf("Validate = %v, want error containing %q", err, tt.want)
			}
		})
	}
}

// TestVerifyQualityProxy checks that a speedup whose only quality evidence
// is a proxy (kl_mean) is stated as proxy only, PASS or not.
func TestVerifyQualityProxy(t *testing.T) {
	ctx := context.Background()
	n := 200
	zero, small := make([]float64, n), make([]float64, n)
	for i := range small {
		small[i] = 0.001 * float64(i%5)
	}
	bf, cf := scoreFile(zero), scoreFile(small)
	q := newQuality(receipt.MetricKLMean, 0, 100, 0.01, bf, cf)
	summarize(t, q, bf, cf)
	if q.Verdict != receipt.QualityPass || q.Better != "lower" || q.Detail != receipt.QualityProxyOnly {
		t.Fatalf("kl section: verdict %s better %q detail %q", q.Verdict, q.Better, q.Detail)
	}
	r := withQuality(t, q)
	if err := r.Validate(); err != nil {
		t.Fatal(err)
	}
	_, base, cand := sampleValidReceipt()
	rep, err := receipt.Verify(ctx, r, base, cand, qualityRunner{matchingRunner(r, false), receipt.ScoreFiles{Base: bf, Cand: cf}})
	if err != nil {
		t.Fatal(err)
	}
	// The proxy detail is required.
	dq := *q
	dq.Detail = ""
	if err := withQuality(t, &dq).Validate(); err == nil || !strings.Contains(err.Error(), "quality.detail") {
		t.Errorf("kl section without proxy detail: Validate = %v", err)
	}
	// A divergence is never negative: a score file with one is refused.
	neg := append([]float64{-1e-3}, small[1:]...)
	nf := scoreFile(neg)
	nq := newQuality(receipt.MetricKLMean, 0, 100, 0.01, bf, nf)
	if _, err := (receipt.ScoreFiles{Base: bf, Cand: nf}).RunQuality(ctx, &receipt.Receipt{Quality: nq}); err == nil || !strings.Contains(err.Error(), "negative kl_mean") {
		t.Errorf("negative kl score: RunQuality error %v", err)
	}
	want := r.StatusNote() + "; quality proxy only (kl_mean)"
	if !rep.Agree || rep.Quality != receipt.ClaimReproduced || rep.StatusNote != want {
		t.Fatalf("agree=%v quality=%s note=%q, want %q", rep.Agree, rep.Quality, rep.StatusNote, want)
	}
}

// TestVerifyQualityNoPower checks that verify reproduces a verdict
// withheld for lack of power: a baseline that never scores, so no drop
// can show.
func TestVerifyQualityNoPower(t *testing.T) {
	ctx := context.Background()
	bf := scoreFile(make([]float64, 600))
	q := newQuality(receipt.MetricExactMatch, 0, 150, 0.02, bf, bf)
	summarize(t, q, bf, bf)
	if q.Verdict != receipt.QualityWithheld || q.Detail != "no detection power" {
		t.Fatalf("floor section: %s %q", q.Verdict, q.Detail)
	}
	r := withQuality(t, q)
	_, base, cand := sampleValidReceipt()
	rep, err := receipt.Verify(ctx, r, base, cand, qualityRunner{matchingRunner(r, false), receipt.ScoreFiles{Base: bf, Cand: bf}})
	if err != nil {
		t.Fatal(err)
	}
	if !rep.Agree || rep.Quality != receipt.ClaimReproduced || rep.StatusNote != "rejected" {
		t.Fatalf("agree=%v quality=%s note=%q fields=%+v", rep.Agree, rep.Quality, rep.StatusNote, rep.Fields)
	}
}

// TestVerifyQualityBaseFloor checks that a reference below min_base_mean
// cannot accept a candidate: two configs that both answer every item
// wrong agree perfectly. The power rule already withholds an exact_match
// PASS on a reference below 50% accuracy, since the planted degradation
// moves only its correct items; the floor holds a stated, higher bar.
func TestVerifyQualityBaseFloor(t *testing.T) {
	ctx := context.Background()
	rng := rand.New(rand.NewPCG(7, 7))
	bf := scoreFile(exactMatch(rng, 1000, 0.7))
	tests := []struct {
		floor   float64
		verdict receipt.QualityVerdict
		detail  string
	}{
		{0, receipt.QualityPass, ""},
		{0.6, receipt.QualityPass, ""},
		{0.8, receipt.QualityWithheld, "reference below floor"},
	}
	for _, tt := range tests {
		t.Run(fmt.Sprint(tt.floor), func(t *testing.T) {
			q := newQuality(receipt.MetricExactMatch, 0, 300, 0.01, bf, bf)
			q.MinBaseMean = tt.floor
			summarize(t, q, bf, bf)
			if q.Verdict != tt.verdict || q.Detail != tt.detail {
				t.Fatalf("base_mean %v floor %v: %s %q, want %s %q", q.BaseMean, tt.floor, q.Verdict, q.Detail, tt.verdict, tt.detail)
			}
			r := withQuality(t, q)
			if err := r.Validate(); err != nil {
				t.Fatal(err)
			}
			_, base, cand := sampleValidReceipt()
			rep, err := receipt.Verify(ctx, r, base, cand, qualityRunner{matchingRunner(r, false), receipt.ScoreFiles{Base: bf, Cand: bf}})
			if err != nil {
				t.Fatal(err)
			}
			if !rep.Agree || rep.Quality != receipt.ClaimReproduced {
				t.Fatalf("agree=%v quality=%s fields=%+v", rep.Agree, rep.Quality, rep.Fields)
			}
		})
	}
}

// TestScoreFileItems checks that items keep the IDs their score files
// give them, whatever their length or prefix, and that one ID may not be
// both a string and a number.
func TestScoreFileItems(t *testing.T) {
	ctx := context.Background()
	lines := func(items ...string) []byte {
		var b bytes.Buffer
		for i, it := range items {
			fmt.Fprintf(&b, `{"item":%s,"score":%d}`+"\n", it, i%2)
		}
		return b.Bytes()
	}
	// The odd lines ("s:x", "n:7", "b") worsen by 1, the rest by 0; ties
	// come out in ID order.
	base := lines(`"a"`, `"s:x"`, `7`, `"n:7"`, `"q0001"`, `"b"`)
	cand := []byte(strings.ReplaceAll(string(base), `"score":1`, `"score":0`))
	q := newQuality(receipt.MetricExactMatch, 0, 100, 0.03, base, cand)
	got, err := (receipt.ScoreFiles{Base: base, Cand: cand}).RunQuality(ctx, &receipt.Receipt{Quality: q})
	if err != nil {
		t.Fatal(err)
	}
	var items []string
	for _, it := range got.Worst {
		items = append(items, it.Item)
	}
	if want := []string{"b", "n:7", "s:x", "7", "a"}; !slices.Equal(items, want) {
		t.Errorf("worst items %q, want %q", items, want)
	}
	mixed := lines(`"7"`, `7`)
	q = newQuality(receipt.MetricExactMatch, 0, 100, 0.03, mixed, mixed)
	if _, err := (receipt.ScoreFiles{Base: mixed, Cand: mixed}).RunQuality(ctx, &receipt.Receipt{Quality: q}); err == nil || !strings.Contains(err.Error(), "both a string and a number") {
		t.Fatalf("RunQuality = %v, want a string-and-number error", err)
	}
}

// TestScoreFileTokens checks that a score file may give each attempt's
// token count, which must be positive, and that other keys are refused.
func TestScoreFileTokens(t *testing.T) {
	ctx := context.Background()
	tests := []struct {
		name, line, err string
	}{
		{"n_tokens", `{"item":"a","score":-1.5,"n_tokens":12}`, ""},
		{"zero n_tokens", `{"item":"a","score":-1.5,"n_tokens":0}`, "n_tokens=0 must be positive"},
		{"fractional n_tokens", `{"item":"a","score":-1.5,"n_tokens":1.5}`, "n_tokens"},
		{"unknown key", `{"item":"a","score":-1.5,"tokens":12}`, "unknown field"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			f := []byte(tt.line + "\n")
			q := newQuality(receipt.MetricMeanLogprob, 0, 100, 0.01, f, f)
			_, err := (receipt.ScoreFiles{Base: f, Cand: f}).RunQuality(ctx, &receipt.Receipt{Quality: q})
			if tt.err == "" && err != nil || tt.err != "" && (err == nil || !strings.Contains(err.Error(), tt.err)) {
				t.Fatalf("RunQuality = %v, want error %q", err, tt.err)
			}
		})
	}
}

// qualityRunner is matchingRunner plus a QualityRunner.
type qualityRunner struct {
	fakeRunner
	q receipt.QualityRunner
}

func (qr qualityRunner) RunQuality(ctx context.Context, r *receipt.Receipt) (*receipt.Quality, error) {
	return qr.q.RunQuality(ctx, r)
}

func TestVerifyQuality(t *testing.T) {
	ctx := context.Background()
	rng := rand.New(rand.NewPCG(5, 5))
	b := exactMatch(rng, 1000, 0.6)
	bf := scoreFile(b)
	q := newQuality(receipt.MetricExactMatch, 0, 300, 0.01, bf, bf)
	summarize(t, q, bf, bf)
	r := withQuality(t, q)
	_, base, cand := sampleValidReceipt()

	t.Run("score files reproduce", func(t *testing.T) {
		rep, err := receipt.Verify(ctx, r, base, cand, qualityRunner{matchingRunner(r, false), receipt.ScoreFiles{Base: bf, Cand: bf}})
		if err != nil {
			t.Fatal(err)
		}
		if !rep.Agree || rep.Quality != receipt.ClaimReproduced || rep.StatusNote != r.StatusNote() {
			t.Fatalf("agree=%v quality=%s note=%q fields=%+v", rep.Agree, rep.Quality, rep.StatusNote, rep.Fields)
		}
	})
	t.Run("no quality runner", func(t *testing.T) {
		rep, err := receipt.Verify(ctx, r, base, cand, matchingRunner(r, false))
		if err != nil {
			t.Fatal(err)
		}
		if !rep.Agree || rep.Quality != receipt.ClaimUnverified || rep.Timing != receipt.ClaimReproduced || rep.StatusNote != "quality unverified" {
			t.Fatalf("agree=%v quality=%s timing=%s note=%q", rep.Agree, rep.Quality, rep.Timing, rep.StatusNote)
		}
	})
	t.Run("static", func(t *testing.T) {
		rep, err := receipt.Verify(ctx, r, base, cand, matchingRunner(r, true))
		if err != nil {
			t.Fatal(err)
		}
		if !rep.Agree || rep.Quality != receipt.ClaimUnverified || rep.StatusNote != "timing unverified (static)" {
			t.Fatalf("agree=%v quality=%s note=%q", rep.Agree, rep.Quality, rep.StatusNote)
		}
	})
	t.Run("forged pass", func(t *testing.T) {
		// The candidate really lost 5% of its answers; the receipt claims
		// the base-vs-base numbers and names the real candidate scores.
		cf := scoreFile(flip(rand.New(rand.NewPCG(9, 9)), b, 0.05, 0))
		fq := *q
		fq.CandScoresSHA256 = receipt.DigestBytes(cf)
		fr := withQuality(t, &fq)
		if err := fr.Validate(); err != nil {
			t.Fatalf("forgery should be internally consistent: %v", err)
		}
		rep, err := receipt.Verify(ctx, fr, base, cand, qualityRunner{matchingRunner(fr, false), receipt.ScoreFiles{Base: bf, Cand: cf}})
		if err != nil {
			t.Fatal(err)
		}
		if rep.Agree || !hasFailedField(rep, "quality.verdict") || rep.StatusNote != "" {
			t.Fatalf("forged PASS agreed: %+v", rep)
		}
	})
	t.Run("wrong score file", func(t *testing.T) {
		other := scoreFile(exactMatch(rng, 1000, 0.6))
		if _, err := receipt.Verify(ctx, r, base, cand, qualityRunner{matchingRunner(r, false), receipt.ScoreFiles{Base: bf, Cand: other}}); err == nil {
			t.Fatal("Verify accepted a score file the receipt does not name")
		}
	})
	t.Run("eval digest tampered", func(t *testing.T) {
		tq := *q
		tq.Scorer = "receipt-test/exact_match@2"
		tr := withQuality(t, &tq)
		rep, err := receipt.Verify(ctx, tr, base, cand, matchingRunner(tr, false))
		if err != nil {
			t.Fatal(err)
		}
		if rep.Agree || !hasFailedField(rep, "quality.eval_digest") {
			t.Fatalf("tampered eval digest agreed: %+v", rep.Fields)
		}
	})
	t.Run("n inflated", func(t *testing.T) {
		tq := *q
		tq.N, tq.Tail.N = 5000, 5000
		tr := withQuality(t, &tq)
		rep, err := receipt.Verify(ctx, tr, base, cand, qualityRunner{matchingRunner(tr, false), receipt.ScoreFiles{Base: bf, Cand: bf}})
		if err != nil {
			t.Fatal(err)
		}
		if rep.Agree || !hasFailedField(rep, "quality.n") {
			t.Fatalf("inflated n agreed: %+v", rep.Fields)
		}
	})
	t.Run("gate digest tampered", func(t *testing.T) {
		tr := withQuality(t, q)
		tr.Checks[len(tr.Checks)-1].DefinitionDigest = receipt.DigestBytes([]byte("other"))
		rep, err := receipt.Verify(ctx, tr, base, cand, matchingRunner(tr, false))
		if err != nil {
			t.Fatal(err)
		}
		if rep.Agree || !hasFailedField(rep, "definition_digest") {
			t.Fatalf("tampered gate digest agreed: %+v", rep.Fields)
		}
	})
}

func TestQualityAbsentKeepsBytes(t *testing.T) {
	r, _, _ := sampleValidReceipt()
	data, err := r.MarshalIndent()
	if err != nil {
		t.Fatal(err)
	}
	if bytes.Contains(data, []byte("quality")) {
		t.Fatalf("receipt without quality mentions it:\n%s", data)
	}
	rep, err := receipt.Verify(context.Background(), r, nil, nil, matchingRunner(r, false))
	if err != nil {
		t.Fatal(err)
	}
	js, _ := json.Marshal(rep)
	if bytes.Contains(js, []byte("quality")) {
		t.Fatalf("verify report without quality mentions it: %s", js)
	}
}

// TestQualityVectors checks the conformance vectors in testdata/quality.
// Each vector directory holds base.jsonl, cand.jsonl and quality.json, the
// section a conforming implementation computes from them with the
// parameters recorded in quality.json. ais/internal/quality checks the same
// files.
func TestQualityVectors(t *testing.T) {
	if *updateQuality {
		writeQualityVectors(t)
	}
	dirs, err := filepath.Glob("testdata/quality/*")
	if err != nil || len(dirs) == 0 {
		t.Fatalf("no vectors: %v", err)
	}
	for _, dir := range dirs {
		t.Run(filepath.Base(dir), func(t *testing.T) {
			bf := readFile(t, filepath.Join(dir, "base.jsonl"))
			cf := readFile(t, filepath.Join(dir, "cand.jsonl"))
			want := readFile(t, filepath.Join(dir, "quality.json"))
			var q receipt.Quality
			dec := json.NewDecoder(bytes.NewReader(want))
			dec.DisallowUnknownFields()
			if err := dec.Decode(&q); err != nil {
				t.Fatal(err)
			}
			if got := receipt.QualityEvalDigest(q.EvalSetSHA256, q.Scorer, q.Metric, q.K); got != q.EvalDigest {
				t.Errorf("eval_digest %s, recomputed %s", q.EvalDigest, got)
			}
			obs, err := receipt.ScoreFiles{Base: bf, Cand: cf}.RunQuality(context.Background(), &receipt.Receipt{Quality: &q})
			if err != nil {
				t.Fatal(err)
			}
			if got := marshalQuality(t, obs); !bytes.Equal(got, want) {
				t.Errorf("recomputed section differs:\n got %s\nwant %s", got, want)
			}
			if got := readFile(t, filepath.Join(dir, "gate_digest")); string(got) != receipt.PairedQualityGateDigest(q)+"\n" {
				t.Errorf("gate digest %s, want %s", got, receipt.PairedQualityGateDigest(q))
			}
		})
	}
}

func readFile(t *testing.T, name string) []byte {
	t.Helper()
	b, err := os.ReadFile(name)
	if err != nil {
		t.Fatal(err)
	}
	return b
}

func marshalQuality(t *testing.T, q *receipt.Quality) []byte {
	t.Helper()
	var b bytes.Buffer
	enc := json.NewEncoder(&b)
	enc.SetEscapeHTML(false)
	enc.SetIndent("", "  ")
	if err := enc.Encode(q); err != nil {
		t.Fatal(err)
	}
	return b.Bytes()
}

func writeQualityVectors(t *testing.T) {
	rng := rand.New(rand.NewPCG(2026, 1119))
	type vec struct {
		name    string
		metric  receipt.QualityMetric
		k       int
		minN    int64
		maxDrop float64
		base    []float64
		cand    []float64
	}
	// maxItem gives a vector a max_item_drop.
	maxItem := map[string]float64{"mean_logprob_outlier": 0.5}
	// minBase gives a vector a min_base_mean.
	minBase := map[string]float64{"exact_match_reference_floor": 0.8}
	em := exactMatch(rng, 400, 0.6)
	lp := make([]float64, 200)
	lpc := make([]float64, len(lp))
	for i := range lp {
		lp[i] = -2 - rng.Float64()
		lpc[i] = lp[i] - 0.004 + 0.01*rng.NormFloat64()
	}
	rk := make([]float64, 150)
	rkc := make([]float64, len(rk))
	for i := range rk {
		rk[i] = 1
		rkc[i] = float64(10-rng.IntN(3)) / 10
	}
	vecs := []vec{
		{"exact_match_churn", receipt.MetricExactMatch, 0, 150, 0.02, em, flip(rng, em, 0.08, 0.06)},
		{"mean_logprob_drift", receipt.MetricMeanLogprob, 0, 100, 0.002, lp, lpc},
		{"recall_at_10_flips", receipt.MetricRecallAtK, 10, 150, 0.02, rk, rkc},
		{"exact_match_n20", receipt.MetricExactMatch, 0, 300, 0.01, em[:20], em[:20]},
	}
	big := exactMatch(rng, 1000, 0.6)
	vecs = append(vecs, vec{"exact_match_pass", receipt.MetricExactMatch, 0, 150, 0.02, big, flip(rng, big, 0.01, 0.01)})
	klb := make([]float64, 200)
	klc := make([]float64, len(klb))
	for i := range klb {
		klb[i] = 1e-4 * rng.Float64()
		klc[i] = 0.004 + 0.003*rng.Float64()
	}
	vecs = append(vecs, vec{"kl_mean_proxy", receipt.MetricKLMean, 0, 100, 0.01, klb, klc})
	// The baseline never scores: nothing can drop, so the planted
	// degradation passes too and the verdict is withheld for lack of power.
	vecs = append(vecs, vec{"exact_match_floor", receipt.MetricExactMatch, 0, 150, 0.02, make([]float64, 600), make([]float64, 600)})
	// One item of 300 loses 2 nats; the mean barely moves.
	out := slices.Clone(lp)
	out = append(out, lp[:100]...)
	outc := slices.Clone(out)
	outc[137] -= 2
	vecs = append(vecs, vec{"mean_logprob_outlier", receipt.MetricMeanLogprob, 0, 100, 0.01, out, outc})
	// The candidate matches a reference that is right 70% of the time,
	// below its 80% floor.
	weak := exactMatch(rng, 600, 0.7)
	vecs = append(vecs, vec{"exact_match_reference_floor", receipt.MetricExactMatch, 0, 150, 0.02, weak, weak})
	for _, v := range vecs {
		dir := filepath.Join("testdata/quality", v.name)
		if err := os.MkdirAll(dir, 0o755); err != nil {
			t.Fatal(err)
		}
		bf, cf := scoreFile(v.base), scoreFile(v.cand)
		q := newQuality(v.metric, v.k, v.minN, v.maxDrop, bf, cf)
		q.MaxItemDrop = maxItem[v.name]
		q.MinBaseMean = minBase[v.name]
		summarize(t, q, bf, cf)
		for name, data := range map[string][]byte{
			"base.jsonl":   bf,
			"cand.jsonl":   cf,
			"quality.json": marshalQuality(t, q),
			"gate_digest":  []byte(receipt.PairedQualityGateDigest(*q) + "\n"),
		} {
			if err := os.WriteFile(filepath.Join(dir, name), data, 0o644); err != nil {
				t.Fatal(err)
			}
		}
	}
}
