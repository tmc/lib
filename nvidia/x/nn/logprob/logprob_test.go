// SPDX-License-Identifier: Apache-2.0

package logprob

import (
	"bytes"
	"encoding/json"
	"math"
	"math/rand/v2"
	"slices"
	"strings"
	"testing"
)

// oracleLogProb is an independent log-probability: a sort-based top-k and
// top-p (ties at the boundary kept), min-p, and a float64 log-softmax. It
// shares no code with sample.LogProbsCPU.
func oracleLogProb(row []float32, tok int32, mode Mode, s Sampling) float64 {
	vmax := math.Inf(-1)
	for _, v := range row {
		vmax = max(vmax, float64(v))
	}
	var z float64
	for _, v := range row {
		z += math.Exp(float64(v) - vmax)
	}
	if mode == "raw" {
		return float64(row[tok]) - vmax - math.Log(z)
	}
	t := float64(s.Temperature)
	sorted := slices.Clone(row)
	slices.Sort(sorted)
	slices.Reverse(sorted)
	thr := float32(math.Inf(-1))
	if s.TopK > 0 && s.TopK < len(row) {
		thr = sorted[s.TopK-1]
	}
	if s.TopP > 0 && s.TopP < 1 {
		var total float64
		for _, v := range sorted {
			total += math.Exp((float64(v) - vmax) / t)
		}
		var above float64
		for _, v := range sorted {
			if above > float64(s.TopP)*total {
				break
			}
			thr = max(thr, v)
			if v < thr {
				break
			}
			above += math.Exp((float64(v) - vmax) / t)
			thr = v
		}
	}
	kept := func(v float32) bool {
		return v >= thr && !(s.MinP > 0 && math.Exp((float64(v)-vmax)/t) < float64(s.MinP))
	}
	var zp float64
	for _, v := range row {
		if kept(v) {
			zp += math.Exp((float64(v) - vmax) / t)
		}
	}
	if !kept(row[tok]) {
		return math.Inf(-1)
	}
	return (float64(row[tok])-vmax)/t - math.Log(zp)
}

// toyModel returns logits rows for tokens: row j depends on tokens[:j+1],
// with vocab logical columns followed by pad columns of zeros.
func toyModel(tokens []int32, vocab, pad int) [][]float32 {
	rows := make([][]float32, len(tokens))
	h := uint64(1469598103934665603)
	for j, t := range tokens {
		h = (h ^ uint64(t)) * 1099511628211
		rng := rand.New(rand.NewPCG(h, uint64(j)))
		row := make([]float32, vocab+pad)
		for i := range vocab {
			row[i] = float32(rng.NormFloat64() * 2)
		}
		rows[j] = row
	}
	return rows
}

func toySequence(n, vocab int, seed uint64) []int32 {
	rng := rand.New(rand.NewPCG(seed, 7))
	toks := make([]int32, n)
	for i := range toks {
		toks[i] = int32(rng.IntN(vocab))
	}
	return toks
}

func toyRecord(t *testing.T, path string, tokens []int32, rows [][]float32, vocab int, mode Mode, s Sampling) *Record {
	t.Helper()
	sc := Scorer{Vocab: vocab, Mode: mode, Sampling: s}
	pos, err := sc.TeacherForce(rows, tokens, 1)
	if err != nil {
		t.Fatal(err)
	}
	return &Record{
		Schema:   Schema,
		Engine:   Engine{Name: "toy", Path: path},
		Sequence: Sequence{ID: "s", TokenIDs: tokens, PromptLen: 4},
		Sampling: s,
		Mode:     mode,
		DType:    DType{Logits: "f32", LogSumExp: "f64"},
		Pos:      pos,
	}
}

// oracleRecord scores tokens with oracleLogProb, reading logical columns
// only and row p-1 for position p.
func oracleRecord(tokens []int32, rows [][]float32, vocab int, mode Mode, s Sampling) *Record {
	r := &Record{Schema: Schema, Sequence: Sequence{ID: "s", TokenIDs: tokens, PromptLen: 4}, Sampling: s, Mode: mode}
	for p := 1; p < len(tokens); p++ {
		pos := Position{Pos: p, Token: tokens[p]}
		pos.SetLogProb(oracleLogProb(rows[p-1][:vocab], tokens[p], mode, s))
		r.Pos = append(r.Pos, pos)
	}
	return r
}

// The oracle and the scorer sum in different orders, so they agree to
// rounding, not to the bit.
const oracleTol = 1e-9

func TestScorerMatchesOracle(t *testing.T) {
	const vocab = 97
	tokens := toySequence(40, vocab, 1)
	rows := toyModel(tokens, vocab, 31)
	for _, tt := range []struct {
		mode Mode
		s    Sampling
	}{
		{"raw", Sampling{}},
		{"raw", Sampling{Temperature: 0.7, TopK: 5}},
		{"processed", Sampling{Temperature: 0.7, TopK: 50}},
		{"processed", Sampling{Temperature: 1.2, TopK: 60, MinP: 0.001}},
	} {
		got := toyRecord(t, "toy", tokens, rows, vocab, tt.mode, tt.s)
		want := oracleRecord(tokens, rows, vocab, tt.mode, tt.s)
		a, err := Align(want, got)
		if err != nil {
			t.Fatal(err)
		}
		v, pos := a.AbsDeltas()
		if s := Summarize(v, pos, oracleTol); s.Over > 0 {
			t.Errorf("%s %+v: %d of %d positions differ from the oracle by more than %g (max %g at %d)",
				tt.mode, tt.s, s.Over, s.N, oracleTol, s.Max, s.MaxPos)
		}
	}
}

// TestMutantsKilled is the calibration of the scorer: each planted mutant
// must make the oracle comparison fail.
func TestMutantsKilled(t *testing.T) {
	const vocab = 97
	tokens := toySequence(40, vocab, 2)
	rows := toyModel(tokens, vocab, 31)
	// The swap is only visible with T != 1 and an active filter.
	s := Sampling{Method: "sample", Temperature: 0.7, TopK: 40}
	for _, tt := range []struct {
		name   string
		mutant *bool
	}{
		{"mode-swap", &mutantModeSwap},
		{"off-by-one", &mutantOffByOne},
		{"padded-vocab", &mutantPaddedVocab},
	} {
		for _, mode := range []Mode{"raw", "processed"} {
			*tt.mutant = true
			got := toyRecord(t, "toy", tokens, rows, vocab, mode, s)
			*tt.mutant = false
			a, err := Align(oracleRecord(tokens, rows, vocab, mode, s), got)
			if err != nil {
				t.Fatal(err)
			}
			v, pos := a.AbsDeltas()
			sum := Summarize(v, pos, oracleTol)
			t.Logf("%s/%s: %d/%d over %g, max %.3g", tt.name, mode, sum.Over, sum.N, oracleTol, sum.Max)
			if sum.Over == 0 {
				t.Errorf("mutant %s survives in %s mode", tt.name, mode)
			}
		}
	}
}

func TestAlignMissingFails(t *testing.T) {
	const vocab = 50
	tokens := toySequence(20, vocab, 3)
	rows := toyModel(tokens, vocab, 0)
	ref := toyRecord(t, "ref", tokens, rows, vocab, "raw", Sampling{})
	got := toyRecord(t, "got", tokens, rows, vocab, "raw", Sampling{})
	got.Pos = slices.Delete(got.Pos, 7, 8) // drop one logprob
	a, err := Align(ref, got)
	if err != nil {
		t.Fatal(err)
	}
	if len(a.Missing) != 1 || a.Missing[0] != ref.Pos[7].Pos {
		t.Fatalf("Missing = %v, want [%d]", a.Missing, ref.Pos[7].Pos)
	}
	if z := ZeroDiff(a); z.Pass {
		t.Error("ZeroDiff passes with a dropped position")
	}
	aa, _ := Align(ref, ref)
	g, err := Calibrate(aa)
	if err != nil {
		t.Fatal(err)
	}
	if r, err := g.Check(a); err != nil || r.Pass {
		t.Errorf("gate on a dropped position: pass=%v err=%v, want a failure", r.Pass, err)
	}
	got.Pos = nil
	if a, err := Align(ref, got); err != nil || len(a.Missing) != len(ref.Pos) {
		t.Errorf("empty record: err %v, %d missing, want all %d", err, len(a.Missing), len(ref.Pos))
	} else if r, _ := g.Check(a); r.Pass {
		t.Error("gate passes an empty record")
	}
	other := slices.Clone(tokens)
	other[5]++
	if _, err := Align(ref, toyRecord(t, "regen", other, toyModel(other, vocab, 0), vocab, "raw", Sampling{})); err == nil {
		t.Error("Align accepts records of different tokens")
	}
	boundary := toyRecord(t, "boundary", tokens, rows, vocab, "raw", Sampling{})
	boundary.Sequence.PromptLen++
	if _, err := Align(ref, boundary); err == nil {
		t.Error("Align accepts records of different prompt boundaries")
	}
}

func TestFirstDivPatterns(t *testing.T) {
	const vocab = 64
	tokens := toySequence(60, vocab, 4)
	rows := toyModel(tokens, vocab, 0)
	ref := toyRecord(t, "ref", tokens, rows, vocab, "raw", Sampling{})

	// A small shift of every row: shared numerics.
	shifted := make([][]float32, len(rows))
	for j, r := range rows {
		shifted[j] = slices.Clone(r)
		for i := range shifted[j] {
			shifted[j][i] *= 1.001
		}
	}
	a, _ := Align(ref, toyRecord(t, "shift", tokens, shifted, vocab, "raw", Sampling{}))
	if fd := FirstDiv(a, 1e-6); fd.Pattern != "from-start" || fd.Persistent < 0.9 {
		t.Errorf("shift: %+v, want from-start and persistent", fd)
	}

	// A jump from position 30: state differs from there on.
	jumped := slices.Clone(rows)
	for j := 29; j < len(rows); j++ {
		jumped[j] = slices.Clone(rows[j])
		jumped[j][0] += 3
	}
	a, _ = Align(ref, toyRecord(t, "jump", tokens, jumped, vocab, "raw", Sampling{}))
	if fd := FirstDiv(a, 1e-6); fd.Pattern != "jump" || fd.Pos != 30 || fd.Before.N != 29 || fd.Before.Over != 0 {
		t.Errorf("jump: %+v, want a jump at 30", fd)
	}

	a, _ = Align(ref, ref)
	if fd := FirstDiv(a, 0); fd.Pattern != "none" || fd.Pos != -1 {
		t.Errorf("identical: %+v, want none", fd)
	}
}

func TestSplit3(t *testing.T) {
	const vocab = 64
	tokens := toySequence(50, vocab, 5)
	rows := toyModel(tokens, vocab, 0)
	ref := toyRecord(t, "ref", tokens, rows, vocab, "raw", Sampling{})
	// The prefill differs slightly everywhere; the decode adds a large
	// error at positions 20 and on, as a stale cache would.
	pre := make([][]float32, len(rows))
	dec := make([][]float32, len(rows))
	pre[len(rows)-1], dec[len(rows)-1] = rows[len(rows)-1], rows[len(rows)-1]
	for j, r := range rows[:len(rows)-1] {
		pre[j] = slices.Clone(r)
		pre[j][1] += 1e-4
		dec[j] = slices.Clone(pre[j])
		if j >= 19 {
			dec[j][tokens[j+1]] += 1
		}
	}
	res, err := Split3(ref,
		toyRecord(t, "prefill", tokens, pre, vocab, "raw", Sampling{}),
		toyRecord(t, "decode", tokens, dec, vocab, "raw", Sampling{}),
		1e-3, 1e-3)
	if err != nil {
		t.Fatal(err)
	}
	if res.Classes["cache"] != 30 || res.Classes["agree"] != 19 || res.Classes["prefill"] != 0 {
		t.Errorf("classes = %v, want 30 cache and 19 agree", res.Classes)
	}
	// k3 is not additive; a split that summed it would report this.
	var sumParts, whole float64
	for _, r := range res.Rows {
		sumParts += r.K3RefPrefill + r.K3PrefillDecode
		whole += r.K3RefDecode
	}
	if sumParts == whole {
		t.Errorf("k3 parts sum to the whole (%v); the test does not exercise non-additivity", whole)
	}
}

func TestLocalize(t *testing.T) {
	mk := func(vals ...float32) []float32 { return vals }
	ref := Trace{Pos: 3, Blocks: []Block{
		{"embed", mk(0), mk(1, 2)},
		{"layer.0", mk(1, 2), mk(3, 4)},
		{"layer.1", mk(3, 4), mk(5, 6)},
	}}
	op := Trace{Pos: 3, Blocks: []Block{
		{"embed", mk(0), mk(1, 2)},
		{"layer.0", mk(1, 2), mk(3, 4.5)},
		{"layer.1", mk(3, 4.5), mk(5, 7)},
	}}
	b, err := Localize(ref, op, 1e-3)
	if err != nil || b.Verdict != "operator" || b.Block != "layer.0" {
		t.Errorf("operator: %+v, %v", b, err)
	}
	// The outputs of layer.0 agree but layer.1 reads something else: a
	// mask or cache between the blocks.
	in := Trace{Pos: 3, Blocks: []Block{
		{"embed", mk(0), mk(1, 2)},
		{"layer.0", mk(1, 2), mk(3, 4)},
		{"layer.1", mk(3, 9), mk(5, 8)},
	}}
	b, err = Localize(ref, in, 1e-3)
	if err != nil || b.Verdict != "input" || b.Block != "layer.1" {
		t.Errorf("input: %+v, %v", b, err)
	}
	if b, _ := Localize(ref, ref, 0); b.Verdict != "none" {
		t.Errorf("identical: %+v", b)
	}
}

func TestSummary(t *testing.T) {
	v := make([]float64, 1000)
	pos := make([]int, 1000)
	for i := range v {
		v[i] = float64(i)
		pos[i] = i + 1
	}
	s := Summarize(v, pos, 989.5)
	if s.N != 1000 || s.Max != 999 || s.MaxPos != 1000 || s.P99 != 989 || s.Over != 10 || s.Mean != 499.5 {
		t.Errorf("summary = %+v", s)
	}
	s = Summarize([]float64{math.NaN(), 1}, []int{1, 2}, 2)
	if s.NaN != 1 || s.Over != 1 || s.Max != 1 {
		t.Errorf("NaN summary = %+v", s)
	}
	// A token kept on one side only: |delta| is +Inf. It counts over,
	// stays out of the finite statistics, and the summary still encodes.
	s = Summarize([]float64{math.Inf(1), 0.5, 0.25}, []int{1, 2, 3}, 1)
	if s.Inf != 1 || s.Over != 1 || s.Max != 0.5 || s.Mean != 0.375 {
		t.Errorf("Inf summary = %+v", s)
	}
	if _, err := json.Marshal(s); err != nil {
		t.Errorf("Inf summary does not encode: %v", err)
	}
	if _, err := CompareMax(Summarize(v[:10], pos[:10], 0), Summarize(v, pos, 0)); err == nil {
		t.Error("CompareMax compares maxima at different N")
	}
}

func TestRecordRoundTrip(t *testing.T) {
	const vocab = 30
	tokens := toySequence(12, vocab, 6)
	rec := toyRecord(t, "rt", tokens, toyModel(tokens, vocab, 0), vocab, "processed", Sampling{Temperature: 0.5, TopK: 3})
	var buf bytes.Buffer
	if err := WriteRecord(&buf, rec); err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(buf.String(), `"logprob":null`) {
		t.Error("no -Inf position in the processed record; the test does not exercise null")
	}
	got, err := ReadRecords(&buf)
	if err != nil {
		t.Fatal(err)
	}
	a, err := Align(rec, got[0])
	if err != nil {
		t.Fatal(err)
	}
	if z := ZeroDiff(a); !z.Pass {
		t.Errorf("round trip changes bits: %+v", z)
	}
}

func TestDigestTensors(t *testing.T) {
	a := DigestTensor("a", "BF16", []int{2, 2}, []byte{1, 2, 3, 4, 5, 6, 7, 8})
	b := DigestTensor("b", "F32", []int{1}, []byte{0, 0, 128, 63})
	d1, err := DigestTensors([]TensorDigest{a, b})
	if err != nil {
		t.Fatal(err)
	}
	d2, _ := DigestTensors([]TensorDigest{b, a})
	if d1.Root != d2.Root {
		t.Error("digest depends on tensor order")
	}
	b2 := DigestTensor("b", "F32", []int{1}, []byte{0, 0, 128, 64})
	d3, _ := DigestTensors([]TensorDigest{a, b2})
	if d3.Root == d1.Root {
		t.Error("digest ignores a changed tensor")
	}
	if _, err := DigestTensors([]TensorDigest{a, a}); err == nil {
		t.Error("duplicate tensor accepted")
	}
}

func TestAlignWeights(t *testing.T) {
	d := func(root string) *WeightsDigest { return &WeightsDigest{Algo: "sha256-logical-v0", Root: root} }
	rec := func(w *WeightsDigest) *Record {
		r := &Record{Schema: Schema, Model: Model{Weights: w}, Sequence: Sequence{ID: "s", TokenIDs: []int32{1, 2}}, Mode: "raw"}
		p := Position{Pos: 1, Token: 2}
		p.SetLogProb(-1)
		r.Pos = []Position{p}
		return r
	}
	tests := []struct {
		name           string
		ref, got       *WeightsDigest
		wantErr        bool
		wantUnverified int
	}{
		{"same", d("a"), d("a"), false, 0},
		{"different", d("a"), d("b"), true, 0},
		{"ref only", d("a"), nil, false, 1},
		{"neither", nil, nil, false, 1},
	}
	for _, tt := range tests {
		a, err := Align(rec(tt.ref), rec(tt.got))
		if (err != nil) != tt.wantErr {
			t.Errorf("%s: err %v, want error %v", tt.name, err, tt.wantErr)
			continue
		}
		if err == nil && a.Unverified != tt.wantUnverified {
			t.Errorf("%s: unverified %d, want %d", tt.name, a.Unverified, tt.wantUnverified)
		}
	}
}

// TestGateMeasureFloor checks that the detection floor is the smallest
// size below which nothing larger was missed.
func TestGateMeasureFloor(t *testing.T) {
	aligned := func(d float64) *Aligned {
		a := Aligned{Inputs: []string{"sha256:held-out"}}
		for i := range 4 {
			var r, g Position
			r.SetLogProb(-1)
			g.SetLogProb(-1 + d)
			a.Pairs = append(a.Pairs, Pair{Pos: i, Ref: r, Got: g})
		}
		return &a
	}
	g := Gate{Threshold: 0.01, N: 4, Inputs: []string{"sha256:aa"}}
	// 0.3 is missed although 0.1 is detected: the floor stays at 1.
	d, err := g.Measure("weight_row_scale", []float64{0.1, 1, 0.3}, []*Aligned{aligned(0.5), aligned(0.5), aligned(0)})
	if err != nil {
		t.Fatal(err)
	}
	if d.Floor == nil || *d.Floor != 1 || len(d.Detected) != 2 || len(d.Missed) != 1 {
		t.Fatalf("detection %+v, want floor 1, 2 detected, 1 missed", d)
	}
	if g.Detection = d; !strings.Contains(g.Reading(), "e >= 1 at N=4") {
		t.Errorf("reading %q", g.Reading())
	}
	none, err := g.Measure("weight_row_scale", []float64{1}, []*Aligned{aligned(0)})
	if err != nil {
		t.Fatal(err)
	}
	if g.Detection = none; none.Floor != nil || !strings.Contains(g.Reading(), "no detection power") {
		t.Errorf("no power: %+v, reading %q", none, g.Reading())
	}
	// An error planted on a calibration input is refused.
	onAA := aligned(0.5)
	onAA.Inputs = []string{"sha256:aa"}
	if _, err := g.Measure("weight_row_scale", []float64{1}, []*Aligned{onAA}); err == nil {
		t.Error("power measured on a calibration input")
	}
}

func TestReadLegacySeed(t *testing.T) {
	const record = `{"schema":"logprob-evidence/v0","mode":"raw","sampling":{"method":"greedy","top_p":1,"seed":%s},"sequence":{"id":"case","token_ids":[1,2],"prompt_len":1},"positions":[{"pos":1,"token":2,"logprob":-1,"logprob_bits":"0xbff0000000000000"}]}`
	for _, tc := range []struct {
		name, input string
		want        uint64
		invalid     bool
	}{
		{name: "DS4", input: "0"},
		{name: "legacy max", input: "18446744073709551615", want: 1<<64 - 1},
		{name: "canonical max", input: `"18446744073709551615"`, want: 1<<64 - 1},
		{name: "overflow", input: "18446744073709551616", invalid: true},
		{name: "negative", input: "-1", invalid: true},
		{name: "fraction", input: "1.2", invalid: true},
		{name: "exponent", input: "1e2", invalid: true},
		{name: "boolean", input: "true", invalid: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			in := strings.Replace(record, "%s", tc.input, 1)
			rows, err := ReadRecords(strings.NewReader(in))
			if tc.invalid {
				if err == nil {
					t.Fatalf("accepted invalid seed %s", tc.input)
				}
				return
			}
			if err != nil || len(rows) != 1 {
				t.Fatalf("read seed %s: %v", tc.input, err)
			}
			if got := rows[0].Sampling; got.Seed != tc.want || got.Method != "greedy" || got.TopP != 1 {
				t.Fatalf("sampling = %+v, want seed %d with original method and top_p", got, tc.want)
			}
		})
	}
}

// TestRecordSharedCore checks the encodings shared with receipts: big
// integers as decimal strings, an env that is {} rather than absent,
// "sha256:" digests in lowercase dtypes, and no host paths.
func TestRecordSharedCore(t *testing.T) {
	d := DigestTensor("w", "BF16", []int{2}, []byte{1, 2, 3, 4})
	if d.DType != "bf16" || !strings.HasPrefix(d.SHA256, "sha256:") || len(d.SHA256) != 7+64 {
		t.Fatalf("tensor digest %+v", d)
	}
	wd, err := DigestTensors([]TensorDigest{d})
	if err != nil || !strings.HasPrefix(wd.Root, "sha256:") {
		t.Fatalf("root %+v, %v", wd, err)
	}
	for in, want := range map[string]string{"F32": "f32", "F8_E4M3": "f8e4m3", "uint8": "u8", "I64": "i64", "float64": "f64", "BOOL": "bool"} {
		if got := NormalizeDType(in); got != want {
			t.Errorf("NormalizeDType(%q) = %q, want %q", in, got, want)
		}
	}
	r := &Record{Schema: Schema, Mode: "raw", Sequence: Sequence{ID: "s", TokenIDs: []int32{1, 2}}, Sampling: Sampling{Seed: 1<<64 - 1}}
	p := Position{Pos: 1, Token: 2, StepID: 1 << 60}
	p.SetLogProb(-1)
	r.Pos = []Position{p}
	var buf bytes.Buffer
	if err := WriteRecord(&buf, r); err != nil {
		t.Fatal(err)
	}
	s := buf.String()
	for _, want := range []string{`"seed":"18446744073709551615"`, `"step_id":"1152921504606846976"`} {
		if !strings.Contains(s, want) {
			t.Errorf("record lacks %s:\n%s", want, s)
		}
	}
	back, err := ReadRecords(&buf)
	if err != nil || back[0].Sampling.Seed != 1<<64-1 || back[0].Pos[0].StepID != 1<<60 {
		t.Fatalf("round trip: %+v, %v", back, err)
	}
	for _, bad := range []func(*Record){
		func(r *Record) { r.Model.ID = "/home/u/models/x" },
		func(r *Record) { r.Env = &Env{Values: map[string]string{"LLAMA_X": "~/models"}} },
		func(r *Record) { r.Sequence.ID = "" },
		func(r *Record) { r.Events = []Event{{Pos: 1, Kind: "plant"}} },
	} {
		c := *r
		bad(&c)
		if err := c.Validate(); err == nil {
			t.Errorf("record %+v validates", c)
		}
	}
}

func TestFlaggedNotAdmitted(t *testing.T) {
	const vocab = 50
	tokens := toySequence(20, vocab, 3)
	rows := toyModel(tokens, vocab, 0)
	ref := toyRecord(t, "ref", tokens, rows, vocab, "raw", Sampling{})
	got := toyRecord(t, "got", tokens, rows, vocab, "raw", Sampling{})
	got.Pos[4].Flags = []string{FlagSupportMismatch}
	a, err := Align(ref, got)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(a.Flagged, []int{got.Pos[4].Pos}) || len(a.Pairs) != len(ref.Pos) {
		t.Fatalf("Flagged = %v with %d pairs, want [%d] with the row kept", a.Flagged, len(a.Pairs), got.Pos[4].Pos)
	}
	if z := ZeroDiff(a); z.Pass || z.Exact != z.N || len(z.Flagged) != 1 {
		t.Errorf("ZeroDiff = %+v, want every row exact and a failure for the flag", z)
	}
	aa, _ := Align(ref, ref)
	g, err := Calibrate(aa)
	if err != nil {
		t.Fatal(err)
	}
	r, err := g.Check(a)
	if err != nil || r.Pass || len(r.Flagged) != 1 || !strings.HasPrefix(r.Reading(g), "not qualified") {
		t.Errorf("Check = %+v (%v), reading %q, want a not-qualified failure", r, err, r.Reading(g))
	}
	if _, err := Calibrate(a); err == nil {
		t.Error("Calibrate admits a flagged A/A baseline")
	}
	if _, err := Calibrate(aa, a); err == nil {
		t.Error("Calibrate admits a flagged null replicate")
	}
	if _, err := g.Power("planted", a); err == nil {
		t.Error("Power counts a flagged comparison as a detection")
	}
	s, err := Split3(got, ref, ref, 0, 0)
	if err != nil || !slices.Equal(s.Flagged, a.Flagged) {
		t.Errorf("Split3 flagged %v (%v), want %v", s.Flagged, err, a.Flagged)
	}
}
