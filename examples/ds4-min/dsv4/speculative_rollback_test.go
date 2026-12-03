package dsv4

import (
	"bytes"
	"encoding/binary"
	"errors"
	"io"
	"math"
	"reflect"
	"testing"

	"github.com/tmc/lib/examples/ds4-min/sampler"
)

// rollbackKVBackend is a self-contained stateful causal-attention backend whose
// logits genuinely depend on every KV row in its raw sliding window and
// ratio-4 compressed cache. Any leaked KV row from a rejected or discarded
// speculative token immediately alters both inspected state and continuation
// logits.
type rollbackKVBackend struct {
	vocab, dim, rawCap, ratio int
	emb                       []float32 // [vocab x dim]
	wQ, wK, wV                []float32 // [dim x dim]
	wLM                       []float32 // [vocab x dim]

	// Optional overrides for controlled accept-A / reject-B / discard-C cases.
	forceTopAtPos map[int]int
	// Multi-candidate verification shift (Row 18): simulates minor numerical
	// shift during grouped VerifyBatch before CommitPrefix restores & replays.
	groupedShiftEps float32
	// Negative control mutant: CommitPrefix truncates position without cleaning
	// up raw/compressed KV rows written by rejected B and discarded C.
	leakRejectedKV bool
}

func newRollbackKVBackend(rawCap int) *rollbackKVBackend {
	const (
		vocab = 8
		dim   = 8
		ratio = 4
	)
	state := uint64(0x726f6c6c3138)
	next := func(scale float32) float32 {
		state = state*6364136223846793005 + 1442695040888963407
		v := int32(state >> 40)
		return float32(v) / float32(1<<23) * scale
	}
	fill := func(n int, scale float32) []float32 {
		s := make([]float32, n)
		for i := range s {
			s[i] = next(scale)
		}
		return s
	}
	return &rollbackKVBackend{
		vocab:  vocab,
		dim:    dim,
		rawCap: rawCap,
		ratio:  ratio,
		emb:    fill(vocab*dim, 0.9),
		wQ:     fill(dim*dim, 0.5),
		wK:     fill(dim*dim, 0.5),
		wV:     fill(dim*dim, 0.5),
		wLM:    fill(vocab*dim, 0.7),
	}
}

type rollbackKVRow struct {
	pos int
	k   []float32
	v   []float32
}

type rollbackKVState struct {
	b          *rollbackKVBackend
	pos        int
	raw        []rollbackKVRow // bounded sliding window of length <= rawCap
	compBufK   [][]float32     // rolling ratio-4 accumulator
	compBufV   [][]float32
	compressed []rollbackKVRow // emitted compressed KV rows
	logits     []float32
	closed     bool
}

type rollbackKVSnapshot struct {
	pos        int
	raw        []rollbackKVRow
	compBufK   [][]float32
	compBufV   [][]float32
	compressed []rollbackKVRow
	logits     []float32
}

func (*rollbackKVSnapshot) Close() error { return nil }

func cloneKVRows(rows []rollbackKVRow) []rollbackKVRow {
	if len(rows) == 0 {
		return nil
	}
	out := make([]rollbackKVRow, len(rows))
	for i, r := range rows {
		out[i] = rollbackKVRow{
			pos: r.pos,
			k:   append([]float32(nil), r.k...),
			v:   append([]float32(nil), r.v...),
		}
	}
	return out
}

func cloneFloatSlices(in [][]float32) [][]float32 {
	if len(in) == 0 {
		return nil
	}
	out := make([][]float32, len(in))
	for i, s := range in {
		out[i] = append([]float32(nil), s...)
	}
	return out
}

func (b *rollbackKVBackend) NewState(int) (State, error) {
	return &rollbackKVState{b: b}, nil
}

func (b *rollbackKVBackend) Close() error { return nil }

func (b *rollbackKVBackend) Logits(state State) []float32 {
	return append([]float32(nil), state.(*rollbackKVState).logits...)
}

func (b *rollbackKVBackend) Eval(state State, token, position int) error {
	return b.evalWithShift(state.(*rollbackKVState), token, position, 0)
}

func (b *rollbackKVBackend) evalWithShift(s *rollbackKVState, token, position int, shift float32) error {
	if s.closed {
		return ErrClosed
	}
	if position != s.pos {
		return errors.New("rollback backend position mismatch")
	}
	if token < 0 || token >= b.vocab {
		return errors.New("rollback backend token out of range")
	}
	x := make([]float32, b.dim)
	copy(x, b.emb[token*b.dim:(token+1)*b.dim])
	for i := range x {
		x[i] += 0.1 * float32(math.Sin(float64(position+1)*float64(i+1)*0.23))
	}
	q := matvecF32(b.wQ, x, b.dim, b.dim)
	k := matvecF32(b.wK, x, b.dim, b.dim)
	v := matvecF32(b.wV, x, b.dim, b.dim)
	for i := range k {
		k[i] += shift
		v[i] += shift
	}

	s.raw = append(s.raw, rollbackKVRow{pos: position, k: k, v: v})
	if len(s.raw) > b.rawCap {
		s.raw = s.raw[len(s.raw)-b.rawCap:]
	}
	s.compBufK = append(s.compBufK, append([]float32(nil), k...))
	s.compBufV = append(s.compBufV, append([]float32(nil), v...))
	if len(s.compBufK) == b.ratio {
		ck := make([]float32, b.dim)
		cv := make([]float32, b.dim)
		inv := float32(1) / float32(b.ratio)
		for r := 0; r < b.ratio; r++ {
			for d := 0; d < b.dim; d++ {
				ck[d] += s.compBufK[r][d] * inv
				cv[d] += s.compBufV[r][d] * inv
			}
		}
		s.compressed = append(s.compressed, rollbackKVRow{pos: position, k: ck, v: cv})
		s.compBufK = nil
		s.compBufV = nil
	}

	// Attend over all compressed + raw KV rows so any stale/leaked entry
	// directly changes the output hidden vector and logits.
	allRows := make([]rollbackKVRow, 0, len(s.compressed)+len(s.raw))
	allRows = append(allRows, s.compressed...)
	allRows = append(allRows, s.raw...)
	scale := float32(1) / float32(math.Sqrt(float64(b.dim)))
	scores := make([]float32, len(allRows))
	maxS := float32(-math.MaxFloat32)
	for i, row := range allRows {
		var dot float32
		for d := 0; d < b.dim; d++ {
			dot += q[d] * row.k[d]
		}
		scores[i] = dot * scale
		if scores[i] > maxS {
			maxS = scores[i]
		}
	}
	var denom float32
	ctx := make([]float32, b.dim)
	for i, row := range allRows {
		w := float32(math.Exp(float64(scores[i] - maxS)))
		denom += w
		for d := 0; d < b.dim; d++ {
			ctx[d] += w * row.v[d]
		}
	}
	inv := 1 / denom
	hidden := make([]float32, b.dim)
	for d := 0; d < b.dim; d++ {
		hidden[d] = x[d] + ctx[d]*inv
	}
	logits := matvecF32(b.wLM, hidden, b.vocab, b.dim)
	if forced, ok := b.forceTopAtPos[position]; ok {
		best := logits[argmax(logits)]
		logits[forced] = best + 3.0
	}
	s.logits = logits
	s.pos++
	return nil
}

func (s *rollbackKVState) Reset() error {
	s.pos = 0
	s.raw = nil
	s.compBufK = nil
	s.compBufV = nil
	s.compressed = nil
	s.logits = nil
	return nil
}

func (s *rollbackKVState) Snapshot() (Snapshot, error) {
	return &rollbackKVSnapshot{
		pos:        s.pos,
		raw:        cloneKVRows(s.raw),
		compBufK:   cloneFloatSlices(s.compBufK),
		compBufV:   cloneFloatSlices(s.compBufV),
		compressed: cloneKVRows(s.compressed),
		logits:     append([]float32(nil), s.logits...),
	}, nil
}

func (s *rollbackKVState) Restore(snap Snapshot) error {
	src, ok := snap.(*rollbackKVSnapshot)
	if !ok {
		return errors.New("foreign rollback snapshot")
	}
	s.pos = src.pos
	s.raw = cloneKVRows(src.raw)
	s.compBufK = cloneFloatSlices(src.compBufK)
	s.compBufV = cloneFloatSlices(src.compBufV)
	s.compressed = cloneKVRows(src.compressed)
	s.logits = append([]float32(nil), src.logits...)
	return nil
}

func (s *rollbackKVState) Save(w io.Writer) error {
	var buf bytes.Buffer
	_ = binary.Write(&buf, binary.LittleEndian, uint32(s.pos))
	_, err := w.Write(buf.Bytes())
	return err
}

func (s *rollbackKVState) Load(r io.Reader) error {
	var p uint32
	return binary.Read(r, binary.LittleEndian, &p)
}

func (s *rollbackKVState) Close() error { s.closed = true; return nil }

func (b *rollbackKVBackend) NewSpeculativeVerifier(state State) (SpeculativeVerifier, error) {
	return &rollbackKVVerifier{b: b, s: state.(*rollbackKVState)}, nil
}

type rollbackKVVerifier struct {
	b        *rollbackKVBackend
	s        *rollbackKVState
	frontier Snapshot
	drafts   []int
	basePos  int
	rows     [][]float32
}

var _ SampledVerifier = (*rollbackKVVerifier)(nil)

func (v *rollbackKVVerifier) BoundTo(s State) bool { return s == v.s }
func (v *rollbackKVVerifier) CurrentLogits() []float32 {
	return append([]float32(nil), v.s.logits...)
}
func (v *rollbackKVVerifier) Snapshot() (Snapshot, error) { return v.s.Snapshot() }
func (v *rollbackKVVerifier) Restore(snap Snapshot) error { return v.s.Restore(snap) }

func (v *rollbackKVVerifier) VerifyBatch(_ int, drafts []int, pos int) ([]int, error) {
	snap, err := v.s.Snapshot()
	if err != nil {
		return nil, err
	}
	v.frontier = snap
	v.basePos = pos
	v.drafts = append([]int(nil), drafts...)
	v.rows = make([][]float32, len(drafts))
	tops := make([]int, len(drafts))
	for i, d := range drafts {
		tops[i] = argmax(v.s.logits)
		if err := v.b.evalWithShift(v.s, d, pos+i, v.b.groupedShiftEps); err != nil {
			return nil, err
		}
		v.rows[i] = append([]float32(nil), v.s.logits...)
	}
	return tops, nil
}

func (v *rollbackKVVerifier) RowLogits(i int) ([]float32, error) {
	return append([]float32(nil), v.rows[i]...), nil
}

func (v *rollbackKVVerifier) CommitPrefix(n int) error {
	if v.b.leakRejectedKV {
		// Buggy mutant: resets position counter back to basePos+n and copies
		// row[n-1] logits, but fails to roll back the KV rows written by
		// rejected token B and discarded token C!
		v.s.pos = v.basePos + n
		if n > 0 {
			v.s.logits = append([]float32(nil), v.rows[n-1]...)
		}
		return nil
	}
	if err := v.s.Restore(v.frontier); err != nil {
		return err
	}
	for i := 0; i < n; i++ {
		if err := v.b.Eval(v.s, v.drafts[i], v.basePos+i); err != nil {
			return err
		}
	}
	return nil
}

func assertKVStatesEqual(t *testing.T, label string, got, want *rollbackKVState) {
	t.Helper()
	if got.pos != want.pos {
		t.Fatalf("%s: pos=%d want=%d", label, got.pos, want.pos)
	}
	if !reflect.DeepEqual(got.raw, want.raw) {
		t.Fatalf("%s: raw KV cache differs after rollback:\n got=%+v\nwant=%+v", label, got.raw, want.raw)
	}
	if !reflect.DeepEqual(got.compressed, want.compressed) {
		t.Fatalf("%s: compressed KV cache differs after rollback:\n got=%+v\nwant=%+v", label, got.compressed, want.compressed)
	}
	if !reflect.DeepEqual(got.compBufK, want.compBufK) || !reflect.DeepEqual(got.compBufV, want.compBufV) {
		t.Fatalf("%s: rolling compressor buffers differ after rollback", label)
	}
	if !reflect.DeepEqual(got.logits, want.logits) {
		t.Fatalf("%s: logits differ after rollback:\n got=%v\nwant=%v", label, got.logits, want.logits)
	}
}

// TestSpeculativeRollbackGreedyAcceptARejectBDiscardC implements Row 18 for
// greedy speculative verification (Speculator.Verify and VerifyPrepared):
// propose [A, B, C], accept A, reject B, discard C, and verify the KV cache
// (raw sliding window + compressed cache + rolling buffers) and subsequent
// continuation logits equal a clean never-proposed reference that never saw B
// or C.
func TestSpeculativeRollbackGreedyAcceptARejectBDiscardC(t *testing.T) {
	cases := []struct {
		name            string
		rawCap          int
		prompt          []int
		groupedShiftEps float32
	}{
		{
			name:   "within_window_and_ratio4_boundary",
			rawCap: 6,
			prompt: []int{0, 1}, // A@2, B@3 (emits compressed!), C@4
		},
		{
			name:   "crosses_sliding_window_eviction_and_compression",
			rawCap: 6,
			prompt: []int{0, 1, 2, 3, 4}, // A@5, B@6 (evicts pos 0), C@7 (evicts pos 1 + emits compressed!)
		},
		{
			name:            "grouped_verification_numerical_shift_rolled_back",
			rawCap:          6,
			prompt:          []int{0, 1, 2},
			groupedShiftEps: 1e-4,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			const (
				tokA = 2
				tokB = 5 // rejected because verifier wants 4 after A
				tokC = 6 // discarded
			)
			b := newRollbackKVBackend(tc.rawCap)
			b.groupedShiftEps = tc.groupedShiftEps
			// Force top-1 at last prompt position to tokA (so A is accepted),
			// and top-1 after A to 4 != tokB (so B is rejected, C discarded).
			b.forceTopAtPos = map[int]int{
				len(tc.prompt) - 1: tokA,
				len(tc.prompt):     4,
			}

			specStateAny, err := b.NewState(32)
			if err != nil {
				t.Fatal(err)
			}
			refStateAny, err := b.NewState(32)
			if err != nil {
				t.Fatal(err)
			}
			specState := specStateAny.(*rollbackKVState)
			refState := refStateAny.(*rollbackKVState)
			for i, tok := range tc.prompt {
				if err := b.Eval(specState, tok, i); err != nil {
					t.Fatal(err)
				}
				if err := b.Eval(refState, tok, i); err != nil {
					t.Fatal(err)
				}
			}

			v, err := b.NewSpeculativeVerifier(specState)
			if err != nil {
				t.Fatal(err)
			}
			d := &preparedDrafter{proposal: []int{tokA, tokB, tokC}}
			d.prepare(tc.prompt, 1)
			spec, err := NewSpeculatorWithLimits(v, d, SpeculativeLimits{MaxDrafts: 4, VocabSize: b.vocab})
			if err != nil {
				t.Fatal(err)
			}
			res, err := spec.VerifyPrepared(tc.prompt[len(tc.prompt)-1], len(tc.prompt), 3)
			if err != nil {
				t.Fatal(err)
			}
			if res.Declined || res.Accepted != 1 || res.Committed != 1 || len(d.lookahead) != 0 {
				t.Fatalf("expected Accept A / Reject B / Discard C (Accepted=1): %+v lookahead=%v", res, d.lookahead)
			}

			// Never-proposed reference evaluates only A after prompt.
			if err := b.Eval(refState, tokA, len(tc.prompt)); err != nil {
				t.Fatal(err)
			}
			assertKVStatesEqual(t, "post-rollback", specState, refState)

			// Subsequent continuation [D, E, F, G] must remain identical across
			// further compression and eviction boundaries.
			for step, tok := range []int{4, 3, 1, 7} {
				pos := len(tc.prompt) + 1 + step
				if err := b.Eval(specState, tok, pos); err != nil {
					t.Fatal(err)
				}
				if err := b.Eval(refState, tok, pos); err != nil {
					t.Fatal(err)
				}
				assertKVStatesEqual(t, "continuation", specState, refState)
			}
		})
	}
}

type rollbackSampledDrafter struct {
	proposal  []int
	seed, pos int
	lookahead []int
}

func (d *rollbackSampledDrafter) Observe(int, int) error          { return nil }
func (d *rollbackSampledDrafter) Prepare(seed, pos int) error     { d.seed, d.pos = seed, pos; return nil }
func (d *rollbackSampledDrafter) PreparedSeed() (int, int, error) { return d.seed, d.pos, nil }
func (d *rollbackSampledDrafter) Draft(seed, pos, max int) ([]int, error) {
	n := min(max, len(d.proposal))
	d.lookahead = append([]int(nil), d.proposal[:n]...)
	return append([]int(nil), d.lookahead...), nil
}
func (d *rollbackSampledDrafter) CommitDrafts(int) error { d.lookahead = nil; return nil }
func (d *rollbackSampledDrafter) DiscardDrafts() error   { d.lookahead = nil; return nil }

// TestSpeculativeRollbackSampledAcceptARejectBDiscardC implements Row 18
// through dsv4.SampledSession (ExactSampling, T=1): accept A, reject B with
// replacement B', discard C, and verify KV cache and subsequent continuation
// logits match a clean never-proposed reference that evaluated prompt +
// boundary + A + B'.
func TestSpeculativeRollbackSampledAcceptARejectBDiscardC(t *testing.T) {
	const (
		tokA = 2
		tokB = 5
		tokC = 6
	)
	prompt := []int{0, 1, 3}
	params := sampler.Params{Temperature: 1, TopP: 1}
	stop := NewStopSet(7)

	// Find a deterministic seed where SampledSession accepts A (draft 0),
	// rejects B (draft 1) with non-stop replacement B', and discards C (draft 2).
	var chosenSeed uint64
	var gotCycle SampledCycle
	var gotState *rollbackKVState
	var b *rollbackKVBackend

	for seed := uint64(1); seed < 500; seed++ {
		candB := newRollbackKVBackend(6)
		// Bias post-boundary top token toward tokA so acceptance happens fast,
		// and bias post-A away from tokB so B is rejected cleanly.
		candB.forceTopAtPos = map[int]int{
			len(prompt):     tokA,
			len(prompt) + 1: 4,
		}
		sess, err := NewSession(candB, 32, stop)
		if err != nil {
			t.Fatal(err)
		}
		if err := sess.Sync(prompt); err != nil {
			t.Fatal(err)
		}
		v := &rollbackKVVerifier{b: candB, s: sess.state.(*rollbackKVState)}
		d := &rollbackSampledDrafter{proposal: []int{tokA, tokB, tokC}}
		ss, err := NewSampledSession(sess, v, d, params, sampler.RNG{State: seed}, ExactSampling, SampledPolicy{}, 3)
		if err != nil {
			t.Fatal(err)
		}
		cyc, err := ss.Next(16)
		if err != nil {
			t.Fatal(err)
		}
		// Want: [boundary, A, B'] with Drafted=true, Accepted=1, Stopped=false, B' != B.
		if cyc.Drafted && !cyc.Stopped && cyc.Accepted == 1 && len(cyc.Tokens) == 3 &&
			cyc.Tokens[1] == tokA && cyc.Tokens[2] != tokB {
			chosenSeed = seed
			gotCycle = cyc
			gotState = sess.state.(*rollbackKVState)
			b = candB
			_ = ss.Close()
			break
		}
		_ = ss.Close()
		_ = sess.Close()
	}
	if chosenSeed == 0 {
		t.Fatal("failed to find seed exercising sampled Accept A / Reject B / Discard C")
	}

	// Build never-proposed reference evaluating prompt + [boundary, A, B'].
	refStateAny, err := b.NewState(32)
	if err != nil {
		t.Fatal(err)
	}
	refState := refStateAny.(*rollbackKVState)
	cleanSeq := append(append([]int(nil), prompt...), gotCycle.Tokens...)
	for pos, tok := range cleanSeq {
		if err := b.Eval(refState, tok, pos); err != nil {
			t.Fatal(err)
		}
	}
	assertKVStatesEqual(t, "sampled post-rollback", gotState, refState)

	// Continue 3 more tokens and confirm exact KV and logit identity.
	for step, tok := range []int{1, 4, 2} {
		pos := len(cleanSeq) + step
		if err := b.Eval(gotState, tok, pos); err != nil {
			t.Fatal(err)
		}
		if err := b.Eval(refState, tok, pos); err != nil {
			t.Fatal(err)
		}
		assertKVStatesEqual(t, "sampled continuation", gotState, refState)
	}
	t.Logf("sampled rollback seed=%d tokens=%v (boundary=%d A=%d replacement=%d, rejected B=%d discarded C=%d)",
		chosenSeed, gotCycle.Tokens, gotCycle.Tokens[0], gotCycle.Tokens[1], gotCycle.Tokens[2], tokB, tokC)
}

// TestSpeculativeRollbackDetectsLeakedKVMutant is the negative control for Row
// 18: if CommitPrefix truncates position without rolling back KV rows written
// by rejected B and discarded C, both KV inspection and subsequent continuation
// logits must fail.
func TestSpeculativeRollbackDetectsLeakedKVMutant(t *testing.T) {
	const (
		tokA = 2
		tokB = 5
		tokC = 6
	)
	prompt := []int{0, 1}
	b := newRollbackKVBackend(6)
	b.leakRejectedKV = true
	b.forceTopAtPos = map[int]int{
		len(prompt) - 1: tokA,
		len(prompt):     4,
	}

	buggyAny, _ := b.NewState(32)
	refAny, _ := b.NewState(32)
	buggy := buggyAny.(*rollbackKVState)
	ref := refAny.(*rollbackKVState)
	for i, tok := range prompt {
		_ = b.Eval(buggy, tok, i)
		_ = b.Eval(ref, tok, i)
	}
	v, _ := b.NewSpeculativeVerifier(buggy)
	spec, _ := NewSpeculatorWithLimits(v, fixedDrafter{tokA, tokB, tokC}, SpeculativeLimits{MaxDrafts: 4, VocabSize: b.vocab})
	res, err := spec.Verify(prompt[len(prompt)-1], len(prompt), 3)
	if err != nil || res.Accepted != 1 {
		t.Fatalf("mutant setup failed: res=%+v err=%v", res, err)
	}
	_ = b.Eval(ref, tokA, len(prompt))

	if reflect.DeepEqual(buggy.raw, ref.raw) && reflect.DeepEqual(buggy.compressed, ref.compressed) {
		t.Fatal("leaked-KV mutant had identical KV cache to never-proposed reference")
	}

	// Evaluate a follow-up token D on both states and confirm leaked B/C rows
	// measurably shift continuation logits.
	_ = b.Eval(buggy, 4, len(prompt)+1)
	_ = b.Eval(ref, 4, len(prompt)+1)
	var maxDiff float64
	for i := range buggy.logits {
		if d := math.Abs(float64(buggy.logits[i]) - float64(ref.logits[i])); d > maxDiff {
			maxDiff = d
		}
	}
	if maxDiff <= 1e-4 {
		t.Fatalf("leaked B/C KV rows failed to shift continuation logits: maxDiff=%g", maxDiff)
	}
	t.Logf("leaked-KV mutant caught: rawLen=%d(want %d) compLen=%d(want %d) continuationMaxAbs=%g",
		len(buggy.raw), len(ref.raw), len(buggy.compressed), len(ref.compressed), maxDiff)
}
