package blindeval

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"math/rand/v2"
	"os"
	"slices"
)

// Digest returns the hex SHA-256 of data.
func Digest(data []byte) string {
	sum := sha256.Sum256(data)
	return hex.EncodeToString(sum[:])
}

// Seal writes data to path, readable only by its owner, and returns its
// digest. It refuses to replace an existing file: a sealed file is
// written once.
func Seal(path string, data []byte) (string, error) {
	f, err := os.OpenFile(path, os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0o600)
	if err != nil {
		return "", fmt.Errorf("seal: %w", err)
	}
	if _, err := f.Write(data); err != nil {
		f.Close()
		return "", fmt.Errorf("seal: %w", err)
	}
	if err := f.Close(); err != nil {
		return "", fmt.Errorf("seal: %w", err)
	}
	return Digest(data), nil
}

// Open reads the sealed file at path and returns its contents if their
// digest is digest. An empty digest is an error, not a wildcard.
func Open(path, digest string) ([]byte, error) {
	if digest == "" {
		return nil, fmt.Errorf("open %s: no digest recorded", path)
	}
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("open: %w", err)
	}
	if got := Digest(data); got != digest {
		return nil, fmt.Errorf("open %s: sha256 %s, recorded %s", path, got, digest)
	}
	return data, nil
}

// Labels maps item IDs to their true labels.
type Labels map[string]string

// Predictions maps item IDs to predicted labels.
type Predictions map[string]string

// encode returns the canonical encoding of m: indented JSON with sorted
// keys and a final newline.
func encode(m map[string]string) []byte {
	data, err := json.MarshalIndent(m, "", "\t")
	if err != nil {
		panic(err) // a map of strings always encodes
	}
	return append(data, '\n')
}

// decode decodes the canonical encoding of a map. Anything else, such as
// a duplicate key or another order, is an error, so that one map has one
// digest.
func decode(data []byte) (map[string]string, error) {
	var m map[string]string
	if err := json.Unmarshal(data, &m); err != nil {
		return nil, err
	}
	if !bytes.Equal(encode(m), data) {
		return nil, errors.New("not in canonical form")
	}
	return m, nil
}

// Encode returns the canonical encoding of l, the bytes to [Seal].
func (l Labels) Encode() []byte { return encode(l) }

// DecodeLabels decodes labels in their canonical encoding.
func DecodeLabels(data []byte) (Labels, error) {
	m, err := decode(data)
	if err != nil {
		return nil, fmt.Errorf("decode labels: %w", err)
	}
	return m, nil
}

// Encode returns the canonical encoding of p.
func (p Predictions) Encode() []byte { return encode(p) }

// Digest returns the digest of p's canonical encoding, the value to record
// before the labels are opened.
func (p Predictions) Digest() string { return Digest(p.Encode()) }

// DecodePredictions decodes predictions in their canonical encoding.
func DecodePredictions(data []byte) (Predictions, error) {
	m, err := decode(data)
	if err != nil {
		return nil, fmt.Errorf("decode predictions: %w", err)
	}
	return m, nil
}

// Shuffle returns a copy of l with its labels permuted among its items by
// r. The permutation depends only on l and r's state.
func (l Labels) Shuffle(r *rand.Rand) Labels {
	ids := make([]string, 0, len(l))
	for id := range l {
		ids = append(ids, id)
	}
	slices.Sort(ids)
	vals := make([]string, len(ids))
	for i, id := range ids {
		vals[i] = l[id]
	}
	for i := len(vals) - 1; i > 0; i-- {
		j := r.IntN(i + 1)
		vals[i], vals[j] = vals[j], vals[i]
	}
	out := make(Labels, len(ids))
	for i, id := range ids {
		out[id] = vals[i]
	}
	return out
}

// A Result is a score of predictions against labels. Every labelled item
// is in the denominator: an item without a prediction counts as wrong.
type Result struct {
	Items   int // labelled items
	Correct int
	Missing int      // labelled items without a prediction
	Misses  []string // IDs predicted wrongly or not at all, sorted
	// LabelsSHA256 and PredictionsSHA256 identify what was scored.
	LabelsSHA256, PredictionsSHA256 string
}

// Accuracy returns Correct/Items.
func (r Result) Accuracy() float64 { return float64(r.Correct) / float64(r.Items) }

// Score scores p against l. committed is the digest of p recorded before
// l was opened; Score refuses predictions with any other digest, an empty
// l, and a prediction for an item l does not label.
func Score(l Labels, p Predictions, committed string) (Result, error) {
	if committed == "" {
		return Result{}, errors.New("score: predictions were not committed")
	}
	if got := p.Digest(); got != committed {
		return Result{}, fmt.Errorf("score: predictions have sha256 %s, committed %s", got, committed)
	}
	if len(l) == 0 {
		return Result{}, errors.New("score: no labels")
	}
	for id := range p {
		if _, ok := l[id]; !ok {
			return Result{}, fmt.Errorf("score: prediction for unlabelled item %q", id)
		}
	}
	r := score(l, p)
	r.LabelsSHA256, r.PredictionsSHA256 = Digest(l.Encode()), committed
	return r, nil
}

func score(l Labels, p Predictions) Result {
	r := Result{Items: len(l)}
	for id, want := range l {
		got, ok := p[id]
		switch {
		case !ok:
			r.Missing++
			r.Misses = append(r.Misses, id)
		case got == want:
			r.Correct++
		default:
			r.Misses = append(r.Misses, id)
		}
	}
	slices.Sort(r.Misses)
	return r
}

// A NullGate compares a score with the scores of null runs, such as the
// same predictions against shuffled labels.
type NullGate struct {
	Score   float64
	Nulls   []float64
	AtLeast int     // nulls that scored at least Score
	P       float64 // (1+AtLeast)/(1+len(Nulls))
	Alpha   float64
	Claim   bool // P <= Alpha
}

// Err returns nil if g makes a claim, and otherwise an error saying how
// many null runs scored as well.
func (g NullGate) Err() error {
	if g.Claim {
		return nil
	}
	return fmt.Errorf("null gate: %d of %d null runs scored at least %.4g (p=%.3g > %g)", g.AtLeast, len(g.Nulls), g.Score, g.P, g.Alpha)
}

// Gate compares score with nulls at level alpha. It is an error for alpha
// to be outside (0, 1), for any score to be NaN, and for there to be too
// few nulls for any score to reach alpha.
func Gate(score float64, nulls []float64, alpha float64) (NullGate, error) {
	if !(alpha > 0 && alpha < 1) {
		return NullGate{}, fmt.Errorf("null gate: alpha %g outside (0, 1)", alpha)
	}
	if min := 1/alpha - 1; float64(len(nulls)) < min {
		return NullGate{}, fmt.Errorf("null gate: %d null runs cannot reach p <= %g; need %.0f", len(nulls), alpha, math.Ceil(min))
	}
	if math.IsNaN(score) || slices.ContainsFunc(nulls, math.IsNaN) {
		return NullGate{}, errors.New("null gate: NaN score")
	}
	g := NullGate{Score: score, Nulls: slices.Clone(nulls), Alpha: alpha}
	for _, n := range nulls {
		if n >= score {
			g.AtLeast++
		}
	}
	g.P = float64(1+g.AtLeast) / float64(1+len(nulls))
	g.Claim = g.P <= alpha
	return g, nil
}

// A HoldOutResult is a held-out score and its null gate.
type HoldOutResult struct {
	Result
	Null NullGate
}

// nullStream is the second PCG word of HoldOut's shuffles.
const nullStream = 0x626c696e646e756c // "blindnul"

// HoldOut scores p against the held-out labels l, as [Score] does, and
// gates its accuracy with [Null].
func HoldOut(l Labels, p Predictions, committed string, nulls int, seed uint64, alpha float64) (HoldOutResult, error) {
	res, err := Score(l, p, committed)
	if err != nil {
		return HoldOutResult{}, err
	}
	g, err := Null(l, p, nulls, seed, alpha)
	if err != nil {
		return HoldOutResult{}, fmt.Errorf("hold out: %w", err)
	}
	return HoldOutResult{Result: res, Null: g}, nil
}

// Null gates the accuracy of p against l at level alpha against the
// accuracy of p on nulls shuffles of l, drawn with seed. A predictor that
// ignores its input, such as one that always gives the commonest label,
// scores the same against every shuffle and makes no claim. Null does not
// check a commitment; use it where the predictions were fixed some other
// way, and [HoldOut] otherwise.
func Null(l Labels, p Predictions, nulls int, seed uint64, alpha float64) (NullGate, error) {
	if len(l) == 0 {
		return NullGate{}, errors.New("null gate: no labels")
	}
	r := rand.New(rand.NewPCG(seed, nullStream))
	scores := make([]float64, nulls)
	for i := range scores {
		scores[i] = score(l.Shuffle(r), p).Accuracy()
	}
	return Gate(score(l, p).Accuracy(), scores, alpha)
}

// splitStream is the second PCG word of Split's draws.
const splitStream = 0x686f6c646f7574 // "holdout"

// Split holds out one item of each group of replicates, drawn with seed,
// and keeps the rest for development. group names an item's group; items
// keep their order. A group of one item is held out whole.
func Split(ids []string, group func(id string) string, seed uint64) (dev, heldout []string) {
	members := make(map[string][]int)
	var order []string
	for i, id := range ids {
		g := group(id)
		if members[g] == nil {
			order = append(order, g)
		}
		members[g] = append(members[g], i)
	}
	r := rand.New(rand.NewPCG(seed, splitStream))
	held := make(map[int]bool)
	for _, g := range order {
		m := members[g]
		held[m[r.IntN(len(m))]] = true
	}
	for i, id := range ids {
		if held[i] {
			heldout = append(heldout, id)
		} else {
			dev = append(dev, id)
		}
	}
	return dev, heldout
}
