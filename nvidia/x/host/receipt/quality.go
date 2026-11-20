package receipt

import (
	"bufio"
	"bytes"
	"cmp"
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
// in MeanDelta, and empty otherwise.
//
// Power states the verdict's detection power, Tail the distribution of the
// per-item worsening, and Worst the items that worsened most; see
// [SummarizePairedQuality]. MaxItemDrop, if positive, fails the section
// when any one item worsens by more. MinBaseMean, if positive, is the
// accuracy the baseline must reach for the evaluation to accept a
// candidate: a broken reference, such as one whose every answer is empty,
// agrees with a broken candidate. See [Quality.Decide] for the verdict.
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
	MaxItemDrop        float64        `json:"max_item_drop,omitempty"`
	MinBaseMean        float64        `json:"min_base_mean,omitempty"`
	Power              QualityPower   `json:"power"`
	Tail               QualityTail    `json:"tail"`
	Worst              []QualityItem  `json:"worst"`
	Verdict            QualityVerdict `json:"verdict"`
	Detail             string         `json:"detail,omitempty"`
}

// QualityPower is the outcome of the comparison for a planted candidate
// that is [PlantedDropFactor] times max_drop worse than the baseline but
// as noisy as the real one: its per-item difference is the observed
// difference, recentred to mean zero, plus the change from moving the
// baseline's score that much worse (clamped to the metric's range, so an
// item at the floor cannot degrade). A verdict that cannot tell that
// candidate from an acceptable one has no detection power:
// [Quality.Decide] withholds a PASS whose planted verdict is also PASS.
type QualityPower struct {
	PlantedDrop      float64        `json:"planted_drop"`
	PlantedMeanDelta float64        `json:"planted_mean_delta"`
	PlantedCI95      [2]float64     `json:"planted_ci95"`
	PlantedVerdict   QualityVerdict `json:"planted_verdict"`
}

// PlantedDropFactor scales max_drop to the planted degradation.
const PlantedDropFactor = 2

// QualityTail summarizes the per-item worsening w[i]: base minus candidate
// for a higher-is-better metric, candidate minus base otherwise, so a
// positive w[i] is a loss. A mean hides a single bad item; the tail does
// not. P99 is the nearest-rank 99th percentile, Max the largest w[i], and
// Over the number of items with w[i] > max_drop. Maxima are comparable
// only between tails of equal N.
type QualityTail struct {
	N    int64   `json:"n"`
	P99  float64 `json:"p99"`
	Max  float64 `json:"max"`
	Over int64   `json:"over"`
}

// A QualityItem is one of the items that worsened most: its ID and its
// baseline and candidate scores (averaged over runs).
type QualityItem struct {
	Item string  `json:"item"`
	Base float64 `json:"base"`
	Cand float64 `json:"cand"`
}

// QualityWorstItems is the number of items Worst records.
const QualityWorstItems = 5

// Detail tags, joined by "; " in the order listed.
const (
	qualityTagOutlier = "item outlier"
	qualityTagNoPower = "no detection power"
	qualityTagBase    = "reference below floor"
)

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
		"power":               "planted_shift_" + strconv.Itoa(PlantedDropFactor) + "x_max_drop",
	}
	if q.K != 0 {
		p["k"] = strconv.Itoa(q.K)
	}
	if q.MaxItemDrop != 0 {
		p["max_item_drop"] = strconv.FormatFloat(q.MaxItemDrop, 'g', -1, 64)
	}
	if q.MinBaseMean != 0 {
		p["min_base_mean"] = strconv.FormatFloat(q.MinBaseMean, 'g', -1, 64)
	}
	return GateDefinitionDigest(CheckPairedQuality, p)
}

// QualityFloor reports whether n items are enough for a [Quality] section
// under metric to PASS with largest accepted drop maxDrop: n >= [MinQualityN]
// and, for a bounded metric, n * maxDrop >= 3, computed exactly on the
// shortest decimal that names maxDrop (its JSON text), so 100 items meet
// the floor at 0.03.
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
	x := decimalRat(maxDrop)
	x.Mul(x, new(big.Rat).SetInt64(n))
	return x.Cmp(big.NewRat(3, 1)) >= 0
}

// decimalRat returns the exact value of the shortest decimal that names
// the finite x.
func decimalRat(x float64) *big.Rat {
	r, ok := new(big.Rat).SetString(strconv.FormatFloat(x, 'g', -1, 64))
	if !ok {
		panic("receipt: unparsable float " + strconv.FormatFloat(x, 'g', -1, 64))
	}
	return r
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

// Decide returns the section's verdict and detail from its recorded
// fields, in order of precedence:
//
//   - WITHHELD when n < min_n;
//   - FAIL when max_item_drop > 0 and tail.max > max_item_drop: one item
//     worsened by more than allowed, whatever the mean;
//   - the interval's verdict, [DecideQuality], except that a PASS is
//     WITHHELD when min_base_mean > 0 and base_mean < min_base_mean, since
//     the reference itself fails the evaluation, or else when its planted
//     verdict is also PASS, since the evaluation cannot tell a degradation
//     of planted_drop from none.
//
// The detail joins, with "; ", "proxy only" for a proxy metric, "item
// outlier" for the second case, and "reference below floor" or "no
// detection power" for the third.
func (q *Quality) Decide() (QualityVerdict, string) {
	var tags []string
	if q.Metric.Proxy() {
		tags = append(tags, QualityProxyOnly)
	}
	v := DecideQuality(q.Metric, q.N, q.MinN, q.CI95, q.MaxDrop)
	switch {
	case q.N < q.MinN:
		v = QualityWithheld
	case q.MaxItemDrop > 0 && q.Tail.Max > q.MaxItemDrop:
		v = QualityFail
		tags = append(tags, qualityTagOutlier)
	case v == QualityPass && q.MinBaseMean > 0 && q.BaseMean < q.MinBaseMean:
		v = QualityWithheld
		tags = append(tags, qualityTagBase)
	case v == QualityPass && q.Power.PlantedVerdict == QualityPass:
		v = QualityWithheld
		tags = append(tags, qualityTagNoPower)
	}
	return v, strings.Join(tags, "; ")
}

// worsening returns how much worse c is than b under metric: positive is a
// loss.
func worsening(metric QualityMetric, b, c float64) float64 {
	if metric.HigherIsBetter() {
		return b - c
	}
	return c - b
}

// plant returns c degraded by drop under metric, within its range.
func plant(metric QualityMetric, c, drop float64) float64 {
	if metric.HigherIsBetter() {
		c -= drop
	} else {
		c += drop
	}
	if metric.Bounded() {
		c = min(max(c, 0), 1)
	}
	if metric == MetricKLMean {
		c = max(c, 0)
	}
	return c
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

// SummarizePairedQuality fills q's N, Better, BaseMean, CandMean,
// MeanDelta, CI95, Power, Tail, Worst, Verdict and Detail from paired
// per-item scores: base[i] and cand[i] score item items[i]. It reads q's
// Metric, MinN, Seed, BootstrapResamples, MaxDrop, MaxItemDrop and
// MinBaseMean, and leaves the other fields alone.
//
// The planted interval uses the same seed and resamples the same items.
func SummarizePairedQuality(items []string, base, cand []float64, q *Quality) error {
	if len(base) != len(cand) || len(items) != len(base) {
		return fmt.Errorf("paired quality: length mismatch (%d items, %d vs %d scores)", len(items), len(base), len(cand))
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

	drop := PlantedDropFactor * q.MaxDrop
	pd := make([]float64, len(base))
	for i := range base {
		pd[i] = delta[i] - q.MeanDelta + plant(q.Metric, base[i], drop) - base[i]
	}
	pci, err := BootstrapMeanCI95(pd, q.BootstrapResamples, NewPCG(q.Seed))
	if err != nil {
		return fmt.Errorf("paired quality: planted: %w", err)
	}
	q.Power = QualityPower{
		PlantedDrop:      drop,
		PlantedMeanDelta: mean(pd),
		PlantedCI95:      pci,
		PlantedVerdict:   DecideQuality(q.Metric, q.N, q.MinN, pci, q.MaxDrop),
	}

	order := make([]int, len(base))
	w := make([]float64, len(base))
	for i := range base {
		order[i] = i
		w[i] = worsening(q.Metric, base[i], cand[i])
	}
	// Worst first; ties by item ID.
	slices.SortFunc(order, func(i, j int) int {
		if c := cmp.Compare(w[j], w[i]); c != 0 {
			return c
		}
		return strings.Compare(items[i], items[j])
	})
	sorted := slices.Clone(w)
	slices.Sort(sorted)
	n := len(sorted)
	q.Tail = QualityTail{N: int64(n), P99: sorted[(99*n+99)/100-1], Max: sorted[n-1]}
	for _, x := range w {
		if x > q.MaxDrop {
			q.Tail.Over++
		}
	}
	// A fresh slice: q may be a copy sharing the recorded section's.
	q.Worst = make([]QualityItem, 0, QualityWorstItems)
	for _, i := range order[:min(QualityWorstItems, n)] {
		q.Worst = append(q.Worst, QualityItem{Item: items[i], Base: base[i], Cand: cand[i]})
	}
	q.Verdict, q.Detail = q.Decide()
	return nil
}

// readScores parses a score file: one JSON object per line,
// {"item": ID, "score": X}, for one scored attempt at one item, with an
// optional "n_tokens": N, the positive count of tokens a per-token mean
// such as mean_logprob was taken over; it is checked and not yet used. ID is a
// string or a number, named by the number's JSON text; a file may not
// use both the string "7" and the number 7. Blank lines are skipped. An
// item may appear more than once (several runs); readScores returns each
// item's scores in file order.
func readScores(data []byte) (map[string][]float64, error) {
	scores := make(map[string][]float64)
	numeric := make(map[string]bool)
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
			Item    json.RawMessage `json:"item"`
			Score   *float64        `json:"score"`
			NTokens *int64          `json:"n_tokens"`
		}
		if err := dec.Decode(&x); err != nil {
			return nil, fmt.Errorf("scores line %d: %w", line, err)
		}
		if x.NTokens != nil && *x.NTokens <= 0 {
			return nil, fmt.Errorf("scores line %d: n_tokens=%d must be positive", line, *x.NTokens)
		}
		if x.Score == nil || math.IsNaN(*x.Score) || math.IsInf(*x.Score, 0) {
			return nil, fmt.Errorf("scores line %d: need a finite score", line)
		}
		id, isNum, err := itemID(x.Item)
		if err != nil {
			return nil, fmt.Errorf("scores line %d: %w", line, err)
		}
		if was, ok := numeric[id]; ok && was != isNum {
			return nil, fmt.Errorf("scores line %d: item %s is both a string and a number", line, id)
		}
		numeric[id] = isNum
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

// itemID returns the ID that raw names and whether raw is a number.
func itemID(raw json.RawMessage) (string, bool, error) {
	var s string
	if err := json.Unmarshal(raw, &s); err == nil {
		return s, false, nil
	}
	var n json.Number
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.UseNumber()
	if err := dec.Decode(&n); err == nil {
		return n.String(), true, nil
	}
	return "", false, errors.New("item must be a string or a number")
}

// pairScores averages each item's runs and returns the items, sorted, and
// their baseline and candidate scores. Both maps must hold the same items.
func pairScores(base, cand map[string][]float64) (items []string, b, c []float64, err error) {
	if len(base) != len(cand) {
		return nil, nil, nil, fmt.Errorf("pair scores: baseline scores %d items, candidate %d", len(base), len(cand))
	}
	for id := range base {
		if _, ok := cand[id]; !ok {
			return nil, nil, nil, fmt.Errorf("pair scores: item %q scored for the baseline only", id)
		}
		items = append(items, id)
	}
	slices.Sort(items)
	for _, id := range items {
		b = append(b, mean(base[id]))
		c = append(c, mean(cand[id]))
	}
	return items, b, c, nil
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
	bs, err := readScores(s.Base)
	if err != nil {
		return nil, fmt.Errorf("run quality: baseline %w", err)
	}
	cs, err := readScores(s.Cand)
	if err != nil {
		return nil, fmt.Errorf("run quality: candidate %w", err)
	}
	items, b, c, err := pairScores(bs, cs)
	if err != nil {
		return nil, fmt.Errorf("run quality: %w", err)
	}
	if err := SummarizePairedQuality(items, b, c, &q); err != nil {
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
	if !isFiniteNonNegative(q.MaxItemDrop) {
		return fmt.Errorf("quality.max_item_drop=%v must be finite and non-negative", q.MaxItemDrop)
	}
	if q.MaxItemDrop != 0 && q.Metric.Bounded() {
		return fmt.Errorf("quality.max_item_drop is set for bounded metric %s, where one changed item is a whole unit", q.Metric)
	}
	if q.MinBaseMean != 0 && !(q.Metric.Bounded() && q.Metric.HigherIsBetter()) {
		return fmt.Errorf("quality.min_base_mean is set for metric %s; it applies only to a bounded higher-is-better metric", q.Metric)
	}
	if q.MinBaseMean != 0 && !(q.MinBaseMean > 0 && q.MinBaseMean <= 1) {
		return fmt.Errorf("quality.min_base_mean=%v must lie in (0, 1]", q.MinBaseMean)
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
	if err := q.validateEvidence(); err != nil {
		return err
	}
	want, detail := q.Decide()
	if q.Verdict != want {
		return fmt.Errorf("quality.verdict=%s contradicts n=%d, min_n=%d, ci95=[%v, %v], max_drop=%v, tail.max=%v, base_mean=%v, min_base_mean=%v, planted_verdict=%s (want %s)",
			q.Verdict, q.N, q.MinN, q.CI95[0], q.CI95[1], q.MaxDrop, q.Tail.Max, q.BaseMean, q.MinBaseMean, q.Power.PlantedVerdict, want)
	}
	if q.Detail != detail {
		return fmt.Errorf("quality.detail=%q, want %q", q.Detail, detail)
	}
	return nil
}

// validateEvidence checks the power, tail and worst-item fields against
// each other and the section.
func (q *Quality) validateEvidence() error {
	p := q.Power
	if p.PlantedDrop != PlantedDropFactor*q.MaxDrop {
		return fmt.Errorf("quality.power.planted_drop=%v, want %d*max_drop=%v", p.PlantedDrop, PlantedDropFactor, PlantedDropFactor*q.MaxDrop)
	}
	if !isFinite(p.PlantedMeanDelta) || !isFinite(p.PlantedCI95[0]) || !isFinite(p.PlantedCI95[1]) {
		return errors.New("quality.power: planted statistics must be finite")
	}
	if p.PlantedCI95[0] > p.PlantedMeanDelta || p.PlantedMeanDelta > p.PlantedCI95[1] {
		return fmt.Errorf("quality.power.planted_ci95=[%v, %v] does not bracket planted_mean_delta=%v", p.PlantedCI95[0], p.PlantedCI95[1], p.PlantedMeanDelta)
	}
	if want := DecideQuality(q.Metric, q.N, q.MinN, p.PlantedCI95, q.MaxDrop); p.PlantedVerdict != want {
		return fmt.Errorf("quality.power.planted_verdict=%s, want %s", p.PlantedVerdict, want)
	}
	t := q.Tail
	switch {
	case t.N != q.N:
		return fmt.Errorf("quality.tail.n=%d, want n=%d", t.N, q.N)
	case !isFinite(t.P99) || !isFinite(t.Max) || t.P99 > t.Max:
		return fmt.Errorf("quality.tail: p99=%v, max=%v must be finite with p99 <= max", t.P99, t.Max)
	case t.Over < 0 || t.Over > t.N:
		return fmt.Errorf("quality.tail.over=%d outside [0, %d]", t.Over, t.N)
	case (t.Over > 0) != (t.Max > q.MaxDrop):
		return fmt.Errorf("quality.tail: over=%d disagrees with max=%v and max_drop=%v", t.Over, t.Max, q.MaxDrop)
	}
	if want := min(int64(QualityWorstItems), q.N); int64(len(q.Worst)) != want {
		return fmt.Errorf("quality.worst holds %d items, want %d", len(q.Worst), want)
	}
	prev, prevItem := math.Inf(1), ""
	for i, it := range q.Worst {
		w := worsening(q.Metric, it.Base, it.Cand)
		if !isFinite(w) || w > prev || i > 0 && w == prev && it.Item <= prevItem {
			return fmt.Errorf("quality.worst[%d] is out of order", i)
		}
		prev, prevItem = w, it.Item
		if i == 0 && w != t.Max {
			return fmt.Errorf("quality.worst[0] worsens by %v, want tail.max=%v", w, t.Max)
		}
		if m, bad := containsHostPath(it.Item); bad {
			return fmt.Errorf("quality.worst[%d].item contains host path %q", i, m)
		}
	}
	return nil
}
