package main

import (
	"bytes"
	"errors"
	"fmt"
	"math"
	"os"
	"reflect"
	"strings"
	"testing"

	"github.com/tmc/lib/examples/ds4-min/dsv4"
	"github.com/tmc/lib/examples/ds4-min/sampler"
)

// syntheticSpecBackend is a deterministic stateful backend with explicit KV
// history and a compressed-KV digest (updated on every Eval) so tests can
// verify exact accept-A / reject-B / discard-C rollback and grouped n=2..8
// equivalence against scalar decode.
type syntheticSpecBackend struct {
	vocab      int
	kv         []int
	compressor uint64 // rolling FNV-like state modeling KV compressor mutations
	logits     []float32
	grouped    bool
	rows       [][]float32
	frontier   *syntheticSpecSnapshot
	drafts     []int
	pos        int
	batchCalls int
	rollbacks  int
	closed     bool
	// logitFn computes deterministic logits for the current KV + compressor state.
	logitFn func(kv []int, compressor uint64, vocab int) []float32
}

type syntheticSpecSnapshot struct {
	kv         []int
	compressor uint64
	logits     []float32
	closed     bool
}

func (s *syntheticSpecSnapshot) Close() error {
	s.closed = true
	return nil
}

func newSyntheticSpecBackend(vocab int, grouped bool, logitFn func([]int, uint64, int) []float32) *syntheticSpecBackend {
	if logitFn == nil {
		logitFn = defaultSyntheticLogits
	}
	return &syntheticSpecBackend{
		vocab:      vocab,
		compressor: 0xcbf29ce484222325,
		grouped:    grouped,
		logitFn:    logitFn,
	}
}

func defaultSyntheticLogits(kv []int, compressor uint64, vocab int) []float32 {
	out := make([]float32, vocab)
	// Deterministic non-trivial logits depending on full KV history and compressor.
	// Reserves token vocab-1 as EOS unless explicitly targeted.
	h := compressor ^ uint64(len(kv)*2654435761)
	if len(kv) > 0 {
		h ^= uint64(kv[len(kv)-1]+1) * 0x9e3779b97f4a7c15
	}
	best := int(h % uint64(vocab-1))
	second := (best + 1) % (vocab - 1)
	for i := 0; i < vocab; i++ {
		out[i] = -6.0
	}
	out[best] = 4.0
	out[second] = 3.2
	return out
}

func mixCompressor(state uint64, token, pos int) uint64 {
	state ^= uint64(token+1) * 0x100000001b3
	state ^= uint64(pos+1) * 0x9e3779b97f4a7c15
	return (state << 13) | (state >> 51)
}

func (b *syntheticSpecBackend) Reset() error {
	b.kv = b.kv[:0]
	b.compressor = 0xcbf29ce484222325
	b.logits = nil
	b.rows = nil
	return nil
}

func (b *syntheticSpecBackend) Eval(token, position int) error {
	if position != len(b.kv) {
		return fmt.Errorf("synthetic eval: pos %d != len %d", position, len(b.kv))
	}
	b.kv = append(b.kv, token)
	b.compressor = mixCompressor(b.compressor, token, position)
	b.logits = b.logitFn(b.kv, b.compressor, b.vocab)
	return nil
}

func (b *syntheticSpecBackend) Logits() []float32 {
	return append([]float32(nil), b.logits...)
}

func (b *syntheticSpecBackend) CurrentLogits() []float32 {
	return b.Logits()
}

func (b *syntheticSpecBackend) BoundTo(dsv4.State) bool {
	return !b.closed
}

func (b *syntheticSpecBackend) Snapshot() (dsv4.Snapshot, error) {
	return &syntheticSpecSnapshot{
		kv:         append([]int(nil), b.kv...),
		compressor: b.compressor,
		logits:     append([]float32(nil), b.logits...),
	}, nil
}

func (b *syntheticSpecBackend) Restore(snap dsv4.Snapshot) error {
	s, ok := snap.(*syntheticSpecSnapshot)
	if !ok || s == nil {
		return errors.New("foreign snapshot")
	}
	b.kv = append(b.kv[:0], s.kv...)
	b.compressor = s.compressor
	b.logits = append(b.logits[:0], s.logits...)
	b.rows = nil
	b.rollbacks++
	return nil
}

func (b *syntheticSpecBackend) VerifyBatch(seed int, drafts []int, pos int) ([]int, error) {
	if pos != len(b.kv) {
		return nil, fmt.Errorf("verify batch: pos %d != kv %d", pos, len(b.kv))
	}
	snap, err := b.Snapshot()
	if err != nil {
		return nil, err
	}
	b.frontier = snap.(*syntheticSpecSnapshot)
	b.drafts = append(b.drafts[:0], drafts...)
	b.pos = pos
	b.batchCalls++

	tops := make([]int, len(drafts))
	rows := make([][]float32, len(drafts))
	if b.grouped && len(drafts) > 1 {
		// Grouped evaluation: compute all rows in one logical batch pass,
		// mutating KV + compressor for all drafts (which CommitPrefix must roll back).
		tops[0] = sampler.Argmax(b.logits)
		for i, d := range drafts {
			if err := b.Eval(d, pos+i); err != nil {
				return nil, err
			}
			rows[i] = b.Logits()
			if i+1 < len(drafts) {
				tops[i+1] = sampler.Argmax(rows[i])
			}
		}
	} else {
		for i, d := range drafts {
			tops[i] = sampler.Argmax(b.logits)
			if err := b.Eval(d, pos+i); err != nil {
				return nil, err
			}
			rows[i] = b.Logits()
		}
	}
	b.rows = rows
	return tops, nil
}

func (b *syntheticSpecBackend) RowLogits(i int) ([]float32, error) {
	if i < 0 || i >= len(b.rows) {
		return nil, fmt.Errorf("row %d out of range", i)
	}
	return append([]float32(nil), b.rows[i]...), nil
}

func (b *syntheticSpecBackend) CommitPrefix(n int) error {
	if b.frontier == nil {
		return errors.New("no active frontier")
	}
	if n < 0 || n > len(b.drafts) {
		return fmt.Errorf("invalid prefix %d", n)
	}
	if err := b.Restore(b.frontier); err != nil {
		return err
	}
	for i := 0; i < n; i++ {
		if err := b.Eval(b.drafts[i], b.pos+i); err != nil {
			return err
		}
	}
	_ = b.frontier.Close()
	b.frontier = nil
	b.drafts = nil
	return nil
}

type syntheticScriptedDrafter struct {
	history    []int
	prepared   bool
	drafted    bool
	proposeFn  func(history []int, seed, pos, max int) []int
	commits    []int
	discards   int
	lastDrafts []int
}

func (d *syntheticScriptedDrafter) PrepareHistory(history []int) error {
	d.history = append(d.history[:0], history...)
	d.prepared = true
	return nil
}

func (d *syntheticScriptedDrafter) PreparedSeed() (int, int, error) {
	if !d.prepared || len(d.history) == 0 {
		return 0, 0, errors.New("not prepared")
	}
	return d.history[len(d.history)-1], len(d.history), nil
}

func (d *syntheticScriptedDrafter) Draft(token, pos, max int) ([]int, error) {
	if !d.prepared || pos != len(d.history) || token != d.history[len(d.history)-1] {
		return nil, errors.New("stale preparation")
	}
	out := d.proposeFn(d.history, token, pos, max)
	if len(out) > max {
		out = out[:max]
	}
	d.lastDrafts = append([]int(nil), out...)
	d.drafted = true
	return append([]int(nil), out...), nil
}

func (d *syntheticScriptedDrafter) CommitDrafts(n int) error {
	if !d.drafted || n < 1 || n > len(d.lastDrafts) {
		return fmt.Errorf("invalid commit %d", n)
	}
	d.commits = append(d.commits, n)
	d.drafted = false
	d.prepared = false
	d.lastDrafts = nil
	return nil
}

func (d *syntheticScriptedDrafter) DiscardDrafts() error {
	d.discards++
	d.drafted = false
	d.lastDrafts = nil
	return nil
}

func newSyntheticTokenizer(vocab int) *tokenizer {
	tokens := make([]string, vocab)
	for i := range tokens {
		tokens[i] = fmt.Sprintf("t%d ", i)
	}
	eos := vocab - 1
	tokens[eos] = "<eos>"
	return &tokenizer{
		tokens: tokens,
		stops:  stopSet{eos: true},
		eos:    eos,
	}
}

func TestDSparkCLIConfigValidation(t *testing.T) {
	base := config{
		backend:           "cuda",
		dsparkModel:       "support.gguf",
		dsparkDraftTokens: 5,
		sampling:          sampler.Params{Temperature: 0},
	}
	tests := []struct {
		name           string
		edit           func(*config)
		draftTokensSet bool
		wantErr        string
	}{
		{name: "valid-greedy", edit: func(*config) {}},
		{name: "valid-support-pin", edit: func(c *config) { c.dsparkSHA256 = strings.Repeat("a", 64) }},
		{name: "bad-support-pin", edit: func(c *config) { c.dsparkSHA256 = strings.Repeat("x", 64) }, wantErr: "lowercase full"},
		{name: "uppercase-support-pin", edit: func(c *config) { c.dsparkSHA256 = strings.Repeat("A", 64) }, wantErr: "lowercase full"},
		{name: "short-support-pin", edit: func(c *config) { c.dsparkSHA256 = "ab" }, wantErr: "lowercase full"},
		{name: "support-pin-without-model", edit: func(c *config) {
			c.dsparkModel, c.dsparkSHA256 = "", strings.Repeat("a", 64)
		}, wantErr: "requires dspark-model"},
		{name: "valid-sampled", edit: func(c *config) { c.sampling.Temperature = 0.8 }},
		{name: "valid-max-8", edit: func(c *config) { c.dsparkDraftTokens = 8 }, draftTokensSet: true},
		{name: "draft-tokens-without-model", edit: func(c *config) { c.dsparkModel = "" }, draftTokensSet: true, wantErr: "requires dspark-model"},
		{name: "draft-tokens-zero", edit: func(c *config) { c.dsparkDraftTokens = 0 }, wantErr: "dspark-draft-tokens must be in"},
		{name: "draft-tokens-too-large", edit: func(c *config) { c.dsparkDraftTokens = 9 }, wantErr: "dspark-draft-tokens must be in"},
		{name: "non-cuda-backend", edit: func(c *config) { c.backend = "metal" }, wantErr: "requires -backend cuda"},
		{name: "v41-family", edit: func(c *config) { c.family = "v41" }, wantErr: "unsupported for v41"},
		{name: "streaming-conflict", edit: func(c *config) { c.streaming.enabled = true }, wantErr: "ssd streaming"},
		{name: "interactive-conflict", edit: func(c *config) { c.interactive = true }, wantErr: "does not support"},
		{name: "kv-load-conflict", edit: func(c *config) { c.kvLoad = "state.kv" }, wantErr: "does not support"},
		{name: "dump-logprobs-conflict", edit: func(c *config) { c.dumpLogprobs = "lp.json" }, wantErr: "does not support"},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			cfg := base
			tc.edit(&cfg)
			err := validateDSparkCLIConfig(cfg, tc.draftTokensSet)
			if tc.wantErr == "" {
				if err != nil {
					t.Fatalf("unexpected error: %v", err)
				}
				return
			}
			if err == nil || !strings.Contains(err.Error(), tc.wantErr) {
				t.Fatalf("err = %v, want substring %q", err, tc.wantErr)
			}
		})
	}
}

func TestDSparkGroupedVerificationWidths2To8(t *testing.T) {
	const vocab = 16
	prompt := []int{1, 2, 3}
	for n := 2; n <= 8; n++ {
		t.Run(fmt.Sprintf("n=%d", n), func(t *testing.T) {
			scalar := newSyntheticSpecBackend(vocab, false, nil)
			grouped := newSyntheticSpecBackend(vocab, true, nil)
			for i, tok := range prompt {
				if err := scalar.Eval(tok, i); err != nil {
					t.Fatal(err)
				}
				if err := grouped.Eval(tok, i); err != nil {
					t.Fatal(err)
				}
			}
			// Build drafts matching the true greedy continuation for the first n/2
			// tokens, then deliberately mismatching the rest.
			drafts := make([]int, n)
			ref := newSyntheticSpecBackend(vocab, false, nil)
			for i, tok := range prompt {
				_ = ref.Eval(tok, i)
			}
			for i := 0; i < n; i++ {
				top := sampler.Argmax(ref.Logits())
				if i < n/2 {
					drafts[i] = top
				} else {
					drafts[i] = (top + 1) % (vocab - 1)
				}
				_ = ref.Eval(drafts[i], len(prompt)+i)
			}

			sTops, err := scalar.VerifyBatch(prompt[len(prompt)-1], drafts, len(prompt))
			if err != nil {
				t.Fatal(err)
			}
			gTops, err := grouped.VerifyBatch(prompt[len(prompt)-1], drafts, len(prompt))
			if err != nil {
				t.Fatal(err)
			}
			if !reflect.DeepEqual(sTops, gTops) {
				t.Fatalf("tops mismatch: grouped=%v scalar=%v", gTops, sTops)
			}
			for i := 0; i < n; i++ {
				sRow, err := scalar.RowLogits(i)
				if err != nil {
					t.Fatal(err)
				}
				gRow, err := grouped.RowLogits(i)
				if err != nil {
					t.Fatal(err)
				}
				if !reflect.DeepEqual(sRow, gRow) {
					t.Fatalf("row %d logits mismatch", i)
				}
			}
			// Commit only accepted prefix (n/2) and verify KV + compressor + logits match.
			accepted := n / 2
			if err := scalar.CommitPrefix(accepted); err != nil {
				t.Fatal(err)
			}
			if err := grouped.CommitPrefix(accepted); err != nil {
				t.Fatal(err)
			}
			if !reflect.DeepEqual(grouped.kv, scalar.kv) || grouped.compressor != scalar.compressor || !reflect.DeepEqual(grouped.logits, scalar.logits) {
				t.Fatalf("post-commit state mismatch: grouped=(kv=%v comp=%x) scalar=(kv=%v comp=%x)",
					grouped.kv, grouped.compressor, scalar.kv, scalar.compressor)
			}
		})
	}
}

func TestDSparkAcceptARejectBDiscardCKVRollback(t *testing.T) {
	const vocab = 16
	prompt := []int{2, 5, 7}
	tok := newSyntheticTokenizer(vocab)

	// Reference non-speculative greedy continuation for 6 tokens.
	refBackend := newSyntheticSpecBackend(vocab, false, nil)
	refSess, err := newSession(refBackend, 64, tok.stops)
	if err != nil {
		t.Fatal(err)
	}
	if err := refSess.Sync(prompt); err != nil {
		t.Fatal(err)
	}
	var wantIDs []int
	for range 6 {
		id := sampler.Argmax(refSess.logits)
		wantIDs = append(wantIDs, id)
		if _, err := refSess.Accept(id); err != nil {
			t.Fatal(err)
		}
	}

	// Speculative run with grouped verifier: after boundary token wantIDs[0],
	// propose [A=wantIDs[1] (accept), B=wrong (reject), C=garbage (discard)].
	specBackend := newSyntheticSpecBackend(vocab, true, nil)
	specSess, err := newSession(specBackend, 64, tok.stops)
	if err != nil {
		t.Fatal(err)
	}
	if err := specSess.Sync(prompt); err != nil {
		t.Fatal(err)
	}
	cycleIdx := 0
	drafter := &syntheticScriptedDrafter{
		proposeFn: func(history []int, seed, pos, max int) []int {
			cycleIdx++
			genSoFar := len(history) - len(prompt)
			if cycleIdx == 1 && genSoFar+3 <= len(wantIDs) {
				a := wantIDs[genSoFar]
				wrongB := (wantIDs[genSoFar+1] + 1) % (vocab - 1)
				discardC := (wantIDs[genSoFar+2] + 2) % (vocab - 1)
				return []int{a, wrongB, discardC}
			}
			// Subsequent cycles propose exact remaining tokens.
			end := min(len(wantIDs), genSoFar+max)
			return append([]int(nil), wantIDs[genSoFar:end]...)
		},
	}
	ctrl := &dsparkCLIController{
		verifier:  specBackend,
		drafter:   drafter,
		maxDrafts: 5,
	}
	cfg := config{
		tokens:            len(wantIDs),
		dsparkDraftTokens: 5,
		sampling:          sampler.Params{Temperature: 0},
	}
	var out bytes.Buffer
	var text textAssembler
	smp := sampler.New(vocab)
	rng := sampler.RNG{State: 1}
	gotN, gotIDs, stats, err := runSpeculativeDecode(specSess, ctrl, cfg, tok, smp, &rng, nil, &text, &out, &bytes.Buffer{})
	if err != nil {
		t.Fatal(err)
	}
	if gotN != len(wantIDs) || !reflect.DeepEqual(gotIDs, wantIDs) {
		t.Fatalf("greedy ids = %v, want %v", gotIDs, wantIDs)
	}
	if !reflect.DeepEqual(specBackend.kv, refBackend.kv) || specBackend.compressor != refBackend.compressor || !reflect.DeepEqual(specSess.logits, refSess.logits) {
		t.Fatalf("KV/compressor/logits diverged after accept-A/reject-B/discard-C rollback")
	}
	if len(drafter.commits) < 1 || drafter.commits[0] != 1 {
		t.Fatalf("first cycle commits = %v, want [1 ...] (accept A, reject B, discard C)", drafter.commits)
	}
	if specBackend.rollbacks == 0 || stats.Accepted < 1 || stats.Drafted < 3 {
		t.Fatalf("unexpected stats/rollbacks: stats=%+v rollbacks=%d", stats, specBackend.rollbacks)
	}
}

func TestDSparkSampledPointMassRollbackAndExactness(t *testing.T) {
	const vocab = 8
	prompt := []int{1, 2}
	tok := newSyntheticTokenizer(vocab)

	// Custom logits with clear non-degenerate probabilities at T=1:
	// - pos 3 (draft A): token 3 has near-1 probability (or high p)
	// - pos 4 (draft B): token 4 has probability 0 (filtered out by top-k/min-p) so PointMassVerify ALWAYS rejects B and samples replacement B' from remaining support!
	logitFn := func(kv []int, compressor uint64, v int) []float32 {
		out := make([]float32, v)
		for i := range out {
			out[i] = -20.0
		}
		switch len(kv) {
		case 2: // boundary token
			out[3] = 2.0
			out[4] = 1.5
		case 3: // draft A position: token 5 has p=1 after min-p
			out[5] = 10.0
		case 4: // draft B position: tokens 1 and 2 have equal mass, token 6 has p=0
			out[1] = 2.0
			out[2] = 2.0
		default:
			out[int(compressor%uint64(v-1))] = 4.0
			out[int((compressor+1)%uint64(v-1))] = 3.0
		}
		return out
	}

	params := sampler.Params{Temperature: 1.0, TopP: 1.0, MinP: 0.05}
	seed := uint64(42)

	specBackend := newSyntheticSpecBackend(vocab, true, logitFn)
	specSess, err := newSession(specBackend, 64, tok.stops)
	if err != nil {
		t.Fatal(err)
	}
	if err := specSess.Sync(prompt); err != nil {
		t.Fatal(err)
	}
	// Propose [A=5 (p=1 -> accept), B=6 (p=0 -> reject, sample replacement B' in {1,2}), C=3 (discard)].
	proposedOnce := false
	drafter := &syntheticScriptedDrafter{
		proposeFn: func(history []int, seed, pos, max int) []int {
			if !proposedOnce {
				proposedOnce = true
				return []int{5, 6, 3}
			}
			return nil
		},
	}
	ctrl := &dsparkCLIController{
		verifier:  specBackend,
		drafter:   drafter,
		maxDrafts: 5,
	}
	cfg := config{
		tokens:            5,
		dsparkDraftTokens: 5,
		sampling:          params,
	}
	var out bytes.Buffer
	var text textAssembler
	smp := sampler.New(vocab)
	rng := sampler.RNG{State: seed}
	gotN, gotIDs, stats, err := runSpeculativeDecode(specSess, ctrl, cfg, tok, smp, &rng, nil, &text, &out, &bytes.Buffer{})
	if err != nil {
		t.Fatal(err)
	}
	if gotN != 5 || len(gotIDs) != 5 {
		t.Fatalf("generated %d tokens (%v), want 5", gotN, gotIDs)
	}
	// Token 1 must be accepted A=5; token 2 must be replacement B' in {1,2} (NOT rejected 6 or discarded 0).
	if gotIDs[1] != 5 {
		t.Fatalf("accepted draft A = %d, want 5", gotIDs[1])
	}
	if gotIDs[2] != 1 && gotIDs[2] != 2 {
		t.Fatalf("PointMassVerify replacement B' = %d, want 1 or 2", gotIDs[2])
	}
	// Replay the exact emitted token sequence through a fresh non-speculative
	// backend to prove KV + compressor + final logits have ZERO residue from B=6 or C=0.
	replay := newSyntheticSpecBackend(vocab, false, logitFn)
	for i, id := range append(append([]int(nil), prompt...), gotIDs...) {
		if err := replay.Eval(id, i); err != nil {
			t.Fatal(err)
		}
	}
	if !reflect.DeepEqual(specBackend.kv, replay.kv) || specBackend.compressor != replay.compressor || !reflect.DeepEqual(specSess.logits, replay.logits) {
		t.Fatalf("post-rollback KV/compressor/logits contain rejected/discarded residue")
	}
	if stats.Drafted != 3 || stats.Accepted != 1 || math.Abs(stats.AcceptRate()-1.0/3.0) > 1e-9 {
		t.Fatalf("stats = %+v, want drafted=3 accepted=1 rate=1/3", stats)
	}
}

func TestDSparkStopTokenTruncationPreservesFinalState(t *testing.T) {
	const vocab = 8
	eos := vocab - 1
	prompt := []int{1, 2}
	tok := newSyntheticTokenizer(vocab)

	// Emit token 3 at pos 2, token 4 at pos 3, then EOS at pos 4.
	logitFn := func(kv []int, _ uint64, v int) []float32 {
		out := make([]float32, v)
		for i := range out {
			out[i] = -10
		}
		switch len(kv) {
		case 2:
			out[3] = 5
		case 3:
			out[4] = 5
		default:
			out[eos] = 5
		}
		return out
	}

	refBackend := newSyntheticSpecBackend(vocab, false, logitFn)
	refSess, _ := newSession(refBackend, 32, tok.stops)
	_ = refSess.Sync(prompt)
	var want []int
	for range 10 {
		id := sampler.Argmax(refSess.logits)
		if tok.IsStopForMode(id, ThinkHigh) {
			break
		}
		want = append(want, id)
		_, _ = refSess.Accept(id)
	}

	specBackend := newSyntheticSpecBackend(vocab, true, logitFn)
	specSess, _ := newSession(specBackend, 32, tok.stops)
	_ = specSess.Sync(prompt)
	drafter := &syntheticScriptedDrafter{
		proposeFn: func(history []int, seed, pos, max int) []int {
			// Proposes [4, eos, 1] — stop filter must truncate before eos so eos is never evaluated!
			return []int{4, eos, 1}
		},
	}
	ctrl := &dsparkCLIController{verifier: specBackend, drafter: drafter, maxDrafts: 5}
	cfg := config{tokens: 10, dsparkDraftTokens: 5, thinkMode: ThinkHigh, sampling: sampler.Params{Temperature: 0}}
	var out bytes.Buffer
	var text textAssembler
	gotN, gotIDs, _, err := runSpeculativeDecode(specSess, ctrl, cfg, tok, sampler.New(vocab), &sampler.RNG{State: 1}, nil, &text, &out, &bytes.Buffer{})
	if err != nil {
		t.Fatal(err)
	}
	if gotN != len(want) || !reflect.DeepEqual(gotIDs, want) {
		t.Fatalf("got=%v want=%v", gotIDs, want)
	}
	if !reflect.DeepEqual(specBackend.kv, refBackend.kv) || specBackend.compressor != refBackend.compressor || !reflect.DeepEqual(specSess.logits, refSess.logits) {
		t.Fatalf("stop-token truncation did not preserve exact final KV/compressor/logits")
	}
}

func TestDSparkCUDAFFNFloatAlignmentAndNVRTC(t *testing.T) {
	// Verify CUDA 13.5 NVRTC hygiene: no host <math.h> include or -INFINITY macro.
	for _, name := range []string{"cuda_dspark_attention.cu", "cuda_dspark_head.cu"} {
		src, err := os.ReadFile(name)
		if err != nil {
			t.Fatal(err)
		}
		text := string(src)
		if strings.Contains(text, "#include <math.h>") {
			t.Fatalf("%s still includes <math.h> (rejected by CUDA 13.5 NVRTC)", name)
		}
		if strings.Contains(text, "-INFINITY") {
			t.Fatalf("%s still uses -INFINITY (rejected by CUDA 13.5 NVRTC)", name)
		}
	}

	// Verify dspark_cuda_ffn_linux.go aligns every float sub-slice to 16 bytes
	// (4 floats) so float4 loads on s.mid/s.norms/s.sharedMid never fault with
	// CUDA_ERROR_MISALIGNED_ADDRESS.
	ffnSrc, err := os.ReadFile("dspark_cuda_ffn_linux.go")
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(ffnSrc), "at = (at + n + 3) &^ 3") {
		t.Fatal("dspark_cuda_ffn_linux.go missing 16-byte (4-float) alignment step")
	}
	const floatCount = 8192 + 5*256 + 256 + 32 + 3*30*2048 + 30*4096 + 2*5*2048 + 5*4096 + 4096 + 5*4096 + 5*2048
	slices := []struct {
		name string
		n    int
	}{
		{"pre", 8192},
		{"logits", 5 * 256},
		{"scores", 256},
		{"weights", 30},
		{"gate", 30 * 2048},
		{"up", 30 * 2048},
		{"down", 30 * 4096},
		{"mid", 30 * 2048},
		{"sharedGate", 5 * 2048},
		{"sharedUp", 5 * 2048},
		{"sharedOut", 5 * 4096},
		{"sum", 4096},
		{"norms", 5 * 4096},
		{"sharedMid", 5 * 2048},
	}
	at := 0
	for _, sl := range slices {
		if (at*4)%16 != 0 {
			t.Fatalf("slice %s starts at byte offset %d (not 16-byte aligned)", sl.name, at*4)
		}
		if at+sl.n > floatCount {
			t.Fatalf("slice %s [%d:%d] exceeds floatCount %d", sl.name, at, at+sl.n, floatCount)
		}
		at = (at + sl.n + 3) &^ 3
	}
	if at != floatCount {
		t.Fatalf("final aligned float count = %d, want %d", at, floatCount)
	}
}
