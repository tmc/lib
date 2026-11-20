package receipt

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"math/big"
	"math/rand/v2"
	"slices"
	"strconv"
	"strings"
)

// CheckPairedQuality is the standard check that backs a [Quality] section.
const CheckPairedQuality = "paired-quality"

// MinQualityN is the smallest number of evaluation items for which a
// [Quality] section may PASS, whatever the metric.
const MinQualityN = 100

// A QualityMetric names how each evaluation item is scored. Every metric's
// score is higher-is-better except [MetricKLMean]'s, which is
// lower-is-better; a section with that metric says so in its Better field.
type QualityMetric string

const (
	// MetricExactMatch scores an item 1 when the output equals the
	// reference answer and 0 otherwise.
	MetricExactMatch QualityMetric = "exact_match"
	// MetricMeanLogprob scores an item by the mean natural-log probability
	// per token the model assigns to a fixed text. Perplexity is
	// exp(-score).
	MetricMeanLogprob QualityMetric = "mean_logprob"
	// MetricRecallAtK scores a query by the fraction of its k nearest
	// neighbours (by the baseline's embeddings) that the candidate's
	// embeddings also place in the top k.
	MetricRecallAtK QualityMetric = "recall_at_k"
	// MetricKLMean scores an item by the mean per-token KL divergence
	// KL(reference || model), in nats, of the next-token distributions on a
	// fixed text, teacher-forced; the reference is the baseline. Lower is
	// better. It is a proxy for downstream quality, not a measure of it: a
	// section with this metric records [QualityProxyOnly] as its detail.
	MetricKLMean QualityMetric = "kl_mean"
)

// QualityProxyOnly is the detail of every section whose metric is a proxy
// ([QualityMetric.Proxy]): its verdict, PASS included, says nothing about
// a downstream evaluation.
const QualityProxyOnly = "proxy only"

// Valid reports whether m is a defined [QualityMetric].
func (m QualityMetric) Valid() bool {
	return m == MetricExactMatch || m == MetricMeanLogprob || m == MetricRecallAtK || m == MetricKLMean
}

// HigherIsBetter reports whether a larger score under m is better.
func (m QualityMetric) HigherIsBetter() bool { return m != MetricKLMean }

// Proxy reports whether m stands in for a downstream evaluation rather
// than being one.
func (m QualityMetric) Proxy() bool { return m == MetricKLMean }

// better returns the Better field a section with metric m records.
func (m QualityMetric) better() string {
	if m.HigherIsBetter() {
		return ""
	}
	return "lower"
}

// Bounded reports whether every item's score under m lies in [0, 1].
func (m QualityMetric) Bounded() bool {
	return m == MetricExactMatch || m == MetricRecallAtK
}

// A QualityVerdict is the outcome of a [Quality] comparison. Unlike
// [Verdict] it has a third value, [QualityWithheld], for an evaluation that
// cannot decide.
type QualityVerdict string

const (
	QualityPass     QualityVerdict = "PASS"
	QualityFail     QualityVerdict = "FAIL"
	QualityWithheld QualityVerdict = "WITHHELD"
)

// Valid reports whether v is [QualityPass], [QualityFail] or
// [QualityWithheld].
func (v QualityVerdict) Valid() bool {
	return v == QualityPass || v == QualityFail || v == QualityWithheld
}

// Quality records a paired comparison of the baseline's and the
// candidate's scores on the same evaluation items. It is the evidence for a
// lossy candidate: one whose outputs differ from the baseline's on purpose.
//
// MeanDelta is the mean over items of candidate score minus baseline score,
// and CI95 is a percentile bootstrap interval of that mean. Better is
// "lower" for a lower-is-better metric, where a drop in quality is a rise
// in MeanDelta, and empty otherwise. See [DecideQuality] for the verdict.
type Quality struct {
	Eval               string         `json:"eval"`
	EvalSetSHA256      string         `json:"eval_set_sha256"`
	Scorer             string         `json:"scorer"`
	EvalDigest         string         `json:"eval_digest"`
	Metric             QualityMetric  `json:"metric"`
	Better             string         `json:"better,omitempty"`
	K                  int            `json:"k,omitempty"`
	N                  int64          `json:"n"`
	MinN               int64          `json:"min_n"`
	Seed               uint64         `json:"seed"`
	BootstrapResamples int            `json:"bootstrap_resamples"`
	BaseScoresSHA256   string         `json:"base_scores_sha256"`
	CandScoresSHA256   string         `json:"cand_scores_sha256"`
	BaseMean           float64        `json:"base_mean"`
	CandMean           float64        `json:"cand_mean"`
	MeanDelta          float64        `json:"mean_delta"`
	CI95               [2]float64     `json:"ci95"`
	MaxDrop            float64        `json:"max_drop"`
	Verdict            QualityVerdict `json:"verdict"`
	Detail             string         `json:"detail,omitempty"`
}

// QualityEvalDigest returns the digest that pins an evaluation: the
// SHA-256 of the evaluation set's bytes, the scorer's name and version, the
// metric, and k (for [MetricRecallAtK]).
func QualityEvalDigest(evalSetSHA256, scorer string, metric QualityMetric, k int) string {
	p := map[string]string{
		"eval_set": evalSetSHA256,
		"metric":   string(metric),
		"scorer":   scorer,
	}
	if k != 0 {
		p["k"] = strconv.Itoa(k)
	}
	return GateDefinitionDigest("quality-eval", p)
}

// PairedQualityGateDigest returns the canonical definition digest for the
// standard [CheckPairedQuality] gate parameterized by q.
func PairedQualityGateDigest(q Quality) string {
	p := map[string]string{
		"bootstrap_resamples": strconv.Itoa(q.BootstrapResamples),
		"eval_digest":         q.EvalDigest,
		"max_drop":            strconv.FormatFloat(q.MaxDrop, 'g', -1, 64),
		"metric":              string(q.Metric),
		"min_n":               strconv.FormatInt(q.MinN, 10),
		"n":                   strconv.FormatInt(q.N, 10),
		"pcg_stream":          "0x9e3779b97f4a7c15",
		"seed":                strconv.FormatUint(q.Seed, 10),
		"statistic":           "mean_paired_delta_ci95_percentile",
	}
	if q.K != 0 {
		p["k"] = strconv.Itoa(q.K)
	}
	return GateDefinitionDigest(CheckPairedQuality, p)
}

// QualityFloor reports whether n items are enough for a [Quality] section
// under metric to PASS with largest accepted drop maxDrop: n >= [MinQualityN]
// and, for a bounded metric, n * maxDrop >= 3, computed exactly.
//
// The second condition is the rule of three. When no item changes, the
// bootstrap interval collapses to [0, 0], yet zero changes in n items still
// allow a rate of change up to about 3/n at 95% confidence. So a bounded
// metric cannot show a drop of at most maxDrop unless 3/n <= maxDrop. With
// maxDrop = 0 it can never PASS.
func QualityFloor(metric QualityMetric, n int64, maxDrop float64) bool {
	if n < MinQualityN {
		return false
	}
	if !metric.Bounded() {
		return true
	}
	if math.IsNaN(maxDrop) || math.IsInf(maxDrop, 0) || maxDrop <= 0 {
		return false
	}
	x := new(big.Rat).SetFloat64(maxDrop)
	x.Mul(x, new(big.Rat).SetInt64(n))
	return x.Cmp(big.NewRat(3, 1)) >= 0
}

// DecideQuality returns the verdict for n items with interval ci95 of the
// mean paired change under metric, against the largest accepted drop
// maxDrop. For a higher-is-better metric it is
//
//   - WITHHELD when n < minN, whatever the interval;
//   - PASS when ci95[0] >= -maxDrop;
//   - FAIL when ci95[1] < -maxDrop;
//   - WITHHELD otherwise: the interval straddles -maxDrop.
//
// For a lower-is-better metric the interval is negated first, so PASS needs
// ci95[1] <= maxDrop and FAIL ci95[0] > maxDrop. An underpowered evaluation
// therefore never passes, and a candidate fails only when it is worse than
// allowed with 95% confidence.
func DecideQuality(metric QualityMetric, n, minN int64, ci95 [2]float64, maxDrop float64) QualityVerdict {
	lo, hi := ci95[0], ci95[1]
	if !metric.HigherIsBetter() {
		lo, hi = -hi, -lo
	}
	switch {
	case n < minN:
		return QualityWithheld
	case lo >= -maxDrop:
		return QualityPass
	case hi < -maxDrop:
		return QualityFail
	default:
		return QualityWithheld
	}
}

// BootstrapMeanCI95 computes a two-sided 95% percentile bootstrap confidence
// interval for the mean of samples over resamples draws from rng, with the
// same quantile indexing as [BootstrapMedianCI95].
func BootstrapMeanCI95(samples []float64, resamples int, rng *rand.Rand) ([2]float64, error) {
	if len(samples) == 0 {
		return [2]float64{}, errors.New("bootstrap mean: empty sample slice")
	}
	if resamples < 100 {
		return [2]float64{}, fmt.Errorf("bootstrap mean: resamples=%d, want >= 100", resamples)
	}
	if rng == nil {
		return [2]float64{}, errors.New("bootstrap mean: nil rng")
	}
	for i, v := range samples {
		if math.IsNaN(v) || math.IsInf(v, 0) {
			return [2]float64{}, fmt.Errorf("bootstrap mean: non-finite sample at index %d", i)
		}
	}
	means := make([]float64, resamples)
	for i := range means {
		s := 0.0
		for range samples {
			s += samples[rng.IntN(len(samples))]
		}
		means[i] = s / float64(len(samples))
	}
	slices.Sort(means)
	lo := int(0.025 * float64(resamples))
	hi := int(0.975*float64(resamples)) - 1
	if hi < lo {
		hi = lo
	}
	return [2]float64{means[lo], means[hi]}, nil
}

func mean(v []float64) float64 {
	s := 0.0
	for _, x := range v {
		s += x
	}
	return s / float64(len(v))
}

// SummarizePairedQuality fills q's N, BaseMean, CandMean, MeanDelta, CI95
// and Verdict from paired per-item scores: base[i] and cand[i] score the
// same item. It reads q's Metric, MinN, Seed, BootstrapResamples and
// MaxDrop, and leaves the other fields alone.
func SummarizePairedQuality(base, cand []float64, q *Quality) error {
	if len(base) != len(cand) {
		return fmt.Errorf("paired quality: length mismatch (%d vs %d)", len(base), len(cand))
	}
	if len(base) == 0 {
		return errors.New("paired quality: no items")
	}
	delta := make([]float64, len(base))
	for i := range base {
		b, c := base[i], cand[i]
		if math.IsNaN(b) || math.IsNaN(c) || math.IsInf(b, 0) || math.IsInf(c, 0) {
			return fmt.Errorf("paired quality: non-finite score at item %d (base=%v, cand=%v)", i, b, c)
		}
		if q.Metric.Bounded() && (b < 0 || b > 1 || c < 0 || c > 1) {
			return fmt.Errorf("paired quality: %s score outside [0, 1] at item %d (base=%v, cand=%v)", q.Metric, i, b, c)
		}
		if q.Metric == MetricKLMean && (b < 0 || c < 0) {
			return fmt.Errorf("paired quality: negative %s score at item %d (base=%v, cand=%v)", q.Metric, i, b, c)
		}
		delta[i] = c - b
	}
	ci, err := BootstrapMeanCI95(delta, q.BootstrapResamples, NewPCG(q.Seed))
	if err != nil {
		return fmt.Errorf("paired quality: %w", err)
	}
	q.N = int64(len(base))
	q.BaseMean = mean(base)
	q.CandMean = mean(cand)
	q.MeanDelta = mean(delta)
	q.CI95 = ci
	q.Better = q.Metric.better()
	q.Verdict = DecideQuality(q.Metric, q.N, q.MinN, ci, q.MaxDrop)
	if q.Metric.Proxy() {
		q.Detail = QualityProxyOnly
	}
	return nil
}

// ReadScores parses a score file: one JSON object per line,
// {"item": ID, "score": X}, for one scored attempt at one item. ID is a
// string or a number; blank lines are skipped. An item may appear more than
// once (several runs); ReadScores returns each item's scores in file order.
func ReadScores(data []byte) (map[string][]float64, error) {
	scores := make(map[string][]float64)
	sc := bufio.NewScanner(bytes.NewReader(data))
	sc.Buffer(make([]byte, 1<<20), 1<<24)
	line := 0
	for sc.Scan() {
		line++
		if len(bytes.TrimSpace(sc.Bytes())) == 0 {
			continue
		}
		dec := json.NewDecoder(bytes.NewReader(sc.Bytes()))
		dec.DisallowUnknownFields()
		var x struct {
			Item  json.RawMessage `json:"item"`
			Score *float64        `json:"score"`
		}
		if err := dec.Decode(&x); err != nil {
			return nil, fmt.Errorf("scores line %d: %w", line, err)
		}
		if x.Score == nil || math.IsNaN(*x.Score) || math.IsInf(*x.Score, 0) {
			return nil, fmt.Errorf("scores line %d: need a finite score", line)
		}
		id, err := itemID(x.Item)
		if err != nil {
			return nil, fmt.Errorf("scores line %d: %w", line, err)
		}
		scores[id] = append(scores[id], *x.Score)
	}
	if err := sc.Err(); err != nil {
		return nil, fmt.Errorf("scores: %w", err)
	}
	if len(scores) == 0 {
		return nil, errors.New("scores: no items")
	}
	return scores, nil
}

func itemID(raw json.RawMessage) (string, error) {
	var s string
	if err := json.Unmarshal(raw, &s); err == nil {
		return "s:" + s, nil
	}
	var n json.Number
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.UseNumber()
	if err := dec.Decode(&n); err == nil {
		return "n:" + n.String(), nil
	}
	return "", errors.New("item must be a string or a number")
}

// PairScores averages each item's runs and returns the per-item baseline
// and candidate scores, ordered by item. Both maps must hold the same items.
func PairScores(base, cand map[string][]float64) (b, c []float64, err error) {
	if len(base) != len(cand) {
		return nil, nil, fmt.Errorf("pair scores: baseline scores %d items, candidate %d", len(base), len(cand))
	}
	items := make([]string, 0, len(base))
	for id := range base {
		if _, ok := cand[id]; !ok {
			return nil, nil, fmt.Errorf("pair scores: item %s scored for the baseline only", id[2:])
		}
		items = append(items, id)
	}
	slices.Sort(items)
	for _, id := range items {
		b = append(b, mean(base[id]))
		c = append(c, mean(cand[id]))
	}
	return b, c, nil
}

// A QualityRunner re-runs the [CheckPairedQuality] check of a receipt and
// returns the observed section. [Verify] uses it when its [Runner] also
// implements QualityRunner; otherwise the check is skipped and the quality
// claim is unverified.
type QualityRunner interface {
	RunQuality(ctx context.Context, r *Receipt) (*Quality, error)
}

// ScoreFiles is a [QualityRunner] that recomputes a quality section from the
// baseline's and candidate's score files, with no device. It checks that
// the files are the ones the receipt names and recomputes every statistic
// with the receipt's parameters; it cannot tell whether the scores
// themselves are true.
type ScoreFiles struct {
	Base, Cand []byte
}

// RunQuality implements [QualityRunner].
func (s ScoreFiles) RunQuality(_ context.Context, r *Receipt) (*Quality, error) {
	if r == nil || r.Quality == nil {
		return nil, errors.New("run quality: receipt has no quality section")
	}
	q := *r.Quality
	if d := DigestBytes(s.Base); d != q.BaseScoresSHA256 {
		return nil, fmt.Errorf("run quality: baseline scores digest %s, receipt says %s", d, q.BaseScoresSHA256)
	}
	if d := DigestBytes(s.Cand); d != q.CandScoresSHA256 {
		return nil, fmt.Errorf("run quality: candidate scores digest %s, receipt says %s", d, q.CandScoresSHA256)
	}
	bs, err := ReadScores(s.Base)
	if err != nil {
		return nil, fmt.Errorf("run quality: baseline %w", err)
	}
	cs, err := ReadScores(s.Cand)
	if err != nil {
		return nil, fmt.Errorf("run quality: candidate %w", err)
	}
	b, c, err := PairScores(bs, cs)
	if err != nil {
		return nil, fmt.Errorf("run quality: %w", err)
	}
	if err := SummarizePairedQuality(b, c, &q); err != nil {
		return nil, fmt.Errorf("run quality: %w", err)
	}
	return &q, nil
}

func isFinite(x float64) bool {
	return !math.IsNaN(x) && !math.IsInf(x, 0)
}

func (q *Quality) validate() error {
	for _, f := range []struct{ name, v string }{
		{"eval", q.Eval},
		{"scorer", q.Scorer},
	} {
		if strings.TrimSpace(f.v) == "" {
			return fmt.Errorf("quality.%s is empty", f.name)
		}
		if m, bad := containsHostPath(f.v); bad {
			return fmt.Errorf("quality.%s contains host path %q", f.name, m)
		}
	}
	for _, f := range []struct{ name, v string }{
		{"eval_set_sha256", q.EvalSetSHA256},
		{"eval_digest", q.EvalDigest},
		{"base_scores_sha256", q.BaseScoresSHA256},
		{"cand_scores_sha256", q.CandScoresSHA256},
	} {
		if !ValidDigest(f.v) {
			return fmt.Errorf("quality.%s: invalid sha256 digest %q", f.name, f.v)
		}
	}
	if !q.Metric.Valid() {
		return fmt.Errorf("quality.metric: unknown metric %q", q.Metric)
	}
	if q.Metric == MetricRecallAtK {
		if q.K <= 0 {
			return fmt.Errorf("quality.k=%d must be positive for recall_at_k", q.K)
		}
	} else if q.K != 0 {
		return fmt.Errorf("quality.k=%d is set for metric %s", q.K, q.Metric)
	}
	if q.Better != q.Metric.better() {
		return fmt.Errorf("quality.better=%q, want %q for metric %s", q.Better, q.Metric.better(), q.Metric)
	}
	if q.Metric.Proxy() && q.Detail != QualityProxyOnly {
		return fmt.Errorf("quality.detail=%q, want %q for proxy metric %s", q.Detail, QualityProxyOnly, q.Metric)
	}
	if q.N <= 0 {
		return fmt.Errorf("quality.n=%d must be positive", q.N)
	}
	if q.BootstrapResamples < 100 {
		return fmt.Errorf("quality.bootstrap_resamples=%d, want >= 100", q.BootstrapResamples)
	}
	if !isFiniteNonNegative(q.MaxDrop) {
		return fmt.Errorf("quality.max_drop=%v must be finite and non-negative", q.MaxDrop)
	}
	if !QualityFloor(q.Metric, q.MinN, q.MaxDrop) {
		return fmt.Errorf("quality.min_n=%d is below the floor for %s with max_drop=%v (n >= %d, and n*max_drop >= 3 for a bounded metric)",
			q.MinN, q.Metric, q.MaxDrop, MinQualityN)
	}
	for _, f := range []struct {
		name string
		v    float64
	}{
		{"base_mean", q.BaseMean},
		{"cand_mean", q.CandMean},
		{"mean_delta", q.MeanDelta},
		{"ci95[0]", q.CI95[0]},
		{"ci95[1]", q.CI95[1]},
	} {
		if !isFinite(f.v) {
			return fmt.Errorf("quality.%s=%v must be finite", f.name, f.v)
		}
	}
	if q.CI95[0] > q.MeanDelta || q.MeanDelta > q.CI95[1] {
		return fmt.Errorf("quality.ci95=[%v, %v] does not bracket mean_delta=%v", q.CI95[0], q.CI95[1], q.MeanDelta)
	}
	if q.Metric.Bounded() {
		if q.BaseMean < 0 || q.BaseMean > 1 || q.CandMean < 0 || q.CandMean > 1 {
			return fmt.Errorf("quality: %s means (%v, %v) must lie in [0, 1]", q.Metric, q.BaseMean, q.CandMean)
		}
		if q.CI95[0] < -1 || q.CI95[1] > 1 {
			return fmt.Errorf("quality.ci95=[%v, %v] must lie in [-1, 1] for %s", q.CI95[0], q.CI95[1], q.Metric)
		}
	}
	if q.Metric == MetricKLMean && (q.BaseMean < 0 || q.CandMean < 0) {
		return fmt.Errorf("quality: %s means (%v, %v) must be non-negative", q.Metric, q.BaseMean, q.CandMean)
	}
	if m, bad := containsHostPath(q.Detail); bad {
		return fmt.Errorf("quality.detail contains host path %q", m)
	}
	if !q.Verdict.Valid() {
		return fmt.Errorf("quality.verdict: invalid verdict %q", q.Verdict)
	}
	if want := DecideQuality(q.Metric, q.N, q.MinN, q.CI95, q.MaxDrop); q.Verdict != want {
		return fmt.Errorf("quality.verdict=%s contradicts n=%d, min_n=%d, ci95=[%v, %v], max_drop=%v (want %s)",
			q.Verdict, q.N, q.MinN, q.CI95[0], q.CI95[1], q.MaxDrop, want)
	}
	return nil
}
