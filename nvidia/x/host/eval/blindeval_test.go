package eval

import (
	"fmt"
	"maps"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

func TestSealOpen(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "labels.json")
	data := Labels{"a": "x", "b": "y"}.Encode()
	digest, err := Seal(path, data)
	if err != nil {
		t.Fatal(err)
	}
	if digest != Digest(data) {
		t.Errorf("Seal digest %s, want %s", digest, Digest(data))
	}
	if fi, err := os.Stat(path); err != nil || fi.Mode().Perm() != 0o600 {
		t.Errorf("sealed file mode %v, %v; want 0600", fi.Mode().Perm(), err)
	}
	if _, err := Seal(path, []byte("other")); err == nil {
		t.Error("Seal replaced a sealed file")
	}
	got, err := Open(path, digest)
	if err != nil || string(got) != string(data) {
		t.Errorf("Open = %q, %v; want %q", got, err, data)
	}
	for d, msg := range map[string]string{"": "no digest recorded", Digest([]byte("other")): "recorded " + Digest([]byte("other"))} {
		if _, err := Open(path, d); err == nil || !strings.Contains(err.Error(), msg) {
			t.Errorf("Open with digest %q: %v, want %q", d, err, msg)
		}
	}
}

func TestDecode(t *testing.T) {
	tests := []struct {
		name string
		in   string
		ok   bool
	}{
		{"canonical", "{\n\t\"a\": \"x\",\n\t\"b\": \"y\"\n}\n", true},
		{"unsorted", "{\n\t\"b\": \"y\",\n\t\"a\": \"x\"\n}\n", false},
		{"duplicate", "{\n\t\"a\": \"x\",\n\t\"a\": \"y\"\n}\n", false},
		{"compact", `{"a":"x","b":"y"}`, false},
		{"no newline", "{\n\t\"a\": \"x\",\n\t\"b\": \"y\"\n}", false},
		{"not strings", "{\n\t\"a\": 1\n}\n", false},
	}
	for _, tt := range tests {
		l, err := DecodeLabels([]byte(tt.in))
		if (err == nil) != tt.ok {
			t.Errorf("%s: DecodeLabels err = %v, want ok %v", tt.name, err, tt.ok)
		}
		if _, err := DecodePredictions([]byte(tt.in)); (err == nil) != tt.ok {
			t.Errorf("%s: DecodePredictions err = %v, want ok %v", tt.name, err, tt.ok)
		}
		if tt.ok && string(l.Encode()) != tt.in {
			t.Errorf("%s: round trip %q", tt.name, l.Encode())
		}
	}
}

func TestScore(t *testing.T) {
	l := Labels{"a": "x", "b": "y", "c": "x", "d": "y"}
	tests := []struct {
		name    string
		p       Predictions
		commit  func(Predictions) string
		err     string
		correct int
		missing int
		misses  []string
	}{
		{"all right", Predictions{"a": "x", "b": "y", "c": "x", "d": "y"}, Predictions.Digest, "", 4, 0, nil},
		{"wrong and missing", Predictions{"a": "x", "b": "x", "d": "y"}, Predictions.Digest, "", 2, 1, []string{"b", "c"}},
		{"none", Predictions{}, Predictions.Digest, "", 0, 4, []string{"a", "b", "c", "d"}},
		{"not committed", Predictions{"a": "x"}, func(Predictions) string { return "" }, "not committed", 0, 0, nil},
		{"changed after commit", Predictions{"a": "x"}, func(Predictions) string { return Predictions{"a": "y"}.Digest() }, "committed", 0, 0, nil},
		{"unlabelled item", Predictions{"e": "x"}, Predictions.Digest, "unlabelled", 0, 0, nil},
	}
	for _, tt := range tests {
		r, err := Score(l, tt.p, tt.commit(tt.p))
		if tt.err != "" {
			if err == nil || !strings.Contains(err.Error(), tt.err) {
				t.Errorf("%s: err = %v, want %q", tt.name, err, tt.err)
			}
			continue
		}
		if err != nil {
			t.Errorf("%s: %v", tt.name, err)
			continue
		}
		if r.Items != 4 || r.Correct != tt.correct || r.Missing != tt.missing || !slices.Equal(r.Misses, tt.misses) {
			t.Errorf("%s: got %d/%d correct, %d missing, misses %v; want %d, %d, %v", tt.name, r.Correct, r.Items, r.Missing, r.Misses, tt.correct, tt.missing, tt.misses)
		}
		if r.Accuracy() != float64(tt.correct)/4 {
			t.Errorf("%s: accuracy %v", tt.name, r.Accuracy())
		}
		if r.LabelsSHA256 != Digest(l.Encode()) || r.PredictionsSHA256 != tt.p.Digest() {
			t.Errorf("%s: digests %s %s", tt.name, r.LabelsSHA256, r.PredictionsSHA256)
		}
	}
	if _, err := Score(Labels{}, Predictions{}, Predictions{}.Digest()); err == nil {
		t.Error("Score with no labels succeeded")
	}
}

func TestShuffle(t *testing.T) {
	l := make(Labels)
	for i := range 20 {
		l[fmt.Sprint("item", i)] = fmt.Sprint("label", i%5)
	}
	values := func(l Labels) []string {
		var v []string
		for _, s := range l {
			v = append(v, s)
		}
		slices.Sort(v)
		return v
	}
	a := l.Shuffle(rand.New(rand.NewPCG(1, 2)))
	b := l.Shuffle(rand.New(rand.NewPCG(1, 2)))
	c := l.Shuffle(rand.New(rand.NewPCG(3, 4)))
	if !slices.Equal(values(a), values(l)) || len(a) != len(l) {
		t.Errorf("Shuffle changed the labels: %v", a)
	}
	if string(a.Encode()) != string(b.Encode()) {
		t.Error("Shuffle with one seed differs between calls")
	}
	if string(a.Encode()) == string(c.Encode()) || string(a.Encode()) == string(l.Encode()) {
		t.Error("Shuffle does not depend on its seed or left the labels in place")
	}
}

func TestGate(t *testing.T) {
	nulls19 := make([]float64, 19)
	for i := range nulls19 {
		nulls19[i] = 0.5
	}
	tied := slices.Clone(nulls19)
	tied[3] = 0.9
	tests := []struct {
		name    string
		score   float64
		nulls   []float64
		alpha   float64
		err     bool
		atLeast int
		claim   bool
	}{
		{"beats every null", 0.9, nulls19, 0.05, false, 0, true},
		{"one null ties", 0.9, tied, 0.05, false, 1, false},
		{"one null ties at looser alpha", 0.9, tied, 0.1, false, 1, true},
		{"no better than nulls", 0.5, nulls19, 0.05, false, 19, false},
		{"too few nulls", 0.9, nulls19[:18], 0.05, true, 0, false},
		{"alpha zero", 0.9, nulls19, 0, true, 0, false},
		{"alpha one", 0.9, nulls19, 1, true, 0, false},
		{"NaN score", math.NaN(), nulls19, 0.05, true, 0, false},
		{"NaN null", 0.9, append(slices.Clone(nulls19), math.NaN()), 0.05, true, 0, false},
	}
	for _, tt := range tests {
		g, err := Gate(tt.score, tt.nulls, tt.alpha)
		if (err != nil) != tt.err {
			t.Errorf("%s: err = %v, want error %v", tt.name, err, tt.err)
			continue
		}
		if err != nil {
			continue
		}
		wantP := float64(1+tt.atLeast) / float64(1+len(tt.nulls))
		if g.AtLeast != tt.atLeast || g.P != wantP || g.Claim != tt.claim {
			t.Errorf("%s: AtLeast %d P %v Claim %v; want %d %v %v", tt.name, g.AtLeast, g.P, g.Claim, tt.atLeast, wantP, tt.claim)
		}
		if (g.Err() == nil) != tt.claim {
			t.Errorf("%s: Err() = %v with Claim %v", tt.name, g.Err(), g.Claim)
		}
	}
}

func TestHoldOut(t *testing.T) {
	l := make(Labels)
	for i := range 40 {
		l[fmt.Sprint("run", i)] = fmt.Sprint("class", i%4)
	}
	perfect, constant, noisy := make(Predictions), make(Predictions), make(Predictions)
	r := rand.New(rand.NewPCG(7, 7))
	// Draw in id order: a map's order differs between runs, and with it
	// which run each seeded draw lands on.
	for _, id := range slices.Sorted(maps.Keys(l)) {
		c := l[id]
		perfect[id] = c
		constant[id] = "class0"
		noisy[id] = fmt.Sprint("class", r.IntN(4))
	}
	tests := []struct {
		name  string
		p     Predictions
		claim bool
	}{
		{"perfect", perfect, true},
		{"constant", constant, false},
		{"random", noisy, false},
	}
	for _, tt := range tests {
		res, err := HoldOut(l, tt.p, tt.p.Digest(), 99, 1, 0.05)
		if err != nil {
			t.Fatalf("%s: %v", tt.name, err)
		}
		if res.Null.Claim != tt.claim || len(res.Null.Nulls) != 99 || res.Null.Score != res.Accuracy() {
			t.Errorf("%s: accuracy %v, %d of %d nulls at least, claim %v; want claim %v", tt.name, res.Accuracy(), res.Null.AtLeast, len(res.Null.Nulls), res.Null.Claim, tt.claim)
		}
	}
	if _, err := HoldOut(l, perfect, "", 99, 1, 0.05); err == nil {
		t.Error("HoldOut scored uncommitted predictions")
	}
	if _, err := HoldOut(l, perfect, perfect.Digest(), 10, 1, 0.05); err == nil {
		t.Error("HoldOut with 10 nulls at alpha 0.05 succeeded")
	}
}

func TestSplit(t *testing.T) {
	ids := []string{"a1", "a2", "a3", "b1", "b2", "c1", "a4"}
	group := func(id string) string { return id[:1] }
	dev, held := Split(ids, group, 20261110)
	groups := make(map[string]int)
	for _, id := range held {
		groups[group(id)]++
	}
	if len(held) != 3 || groups["a"] != 1 || groups["b"] != 1 || groups["c"] != 1 {
		t.Errorf("held out %v, want one of each group", held)
	}
	if len(dev)+len(held) != len(ids) || slices.Contains(dev, "c1") {
		t.Errorf("dev %v, held %v", dev, held)
	}
	inOrder := func(sub []string) bool {
		last := -1
		for _, id := range sub {
			i := slices.Index(ids, id)
			if i < last {
				return false
			}
			last = i
		}
		return true
	}
	if !inOrder(dev) || !inOrder(held) {
		t.Errorf("Split reordered: dev %v, held %v", dev, held)
	}
	dev2, held2 := Split(ids, group, 20261110)
	if !slices.Equal(dev, dev2) || !slices.Equal(held, held2) {
		t.Error("Split with one seed differs between calls")
	}
	differs := false
	for seed := range uint64(20) {
		if _, h := Split(ids, group, seed); !slices.Equal(h, held) {
			differs = true
		}
	}
	if !differs {
		t.Error("Split does not depend on its seed")
	}
}

func TestNull(t *testing.T) {
	l := make(Labels)
	p := make(Predictions)
	for i := range 30 {
		id := fmt.Sprint("run", i)
		l[id] = fmt.Sprint("class", i%3)
		p[id] = l[id]
	}
	g, err := Null(l, p, 19, 5, 0.05)
	if err != nil {
		t.Fatal(err)
	}
	h, err := HoldOut(l, p, p.Digest(), 19, 5, 0.05)
	if err != nil {
		t.Fatal(err)
	}
	if !g.Claim || !slices.Equal(g.Nulls, h.Null.Nulls) || g.Score != 1 {
		t.Errorf("Null %+v, HoldOut's %+v", g, h.Null)
	}
	if _, err := Null(Labels{}, p, 19, 5, 0.05); err == nil || !strings.Contains(err.Error(), "no labels") {
		t.Errorf("Null with no labels: %v", err)
	}
}
