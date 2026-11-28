package main

import (
	"os"
	"os/exec"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
)

func TestDSparkBatchPrefillControlEnv(t *testing.T) {
	t.Setenv("DS4_CUDA_DSPARK_BATCH_PREFILL", "")
	if !dsparkBatchPrefillEnabled() {
		t.Fatal("unset DS4_CUDA_DSPARK_BATCH_PREFILL should enable batched prefill")
	}
	t.Setenv("DS4_CUDA_DSPARK_BATCH_PREFILL", "1")
	if !dsparkBatchPrefillEnabled() {
		t.Fatal("DS4_CUDA_DSPARK_BATCH_PREFILL=1 should enable batched prefill")
	}
	t.Setenv("DS4_CUDA_DSPARK_BATCH_PREFILL", "0")
	if dsparkBatchPrefillEnabled() {
		t.Fatal("DS4_CUDA_DSPARK_BATCH_PREFILL=0 should select scalar control")
	}
}

func TestDSparkPrefillChunkPlan(t *testing.T) {
	tests := []struct {
		name         string
		position     int
		total        int
		context      int
		runtimeWidth int
		journalCap   int
		want         []dsparkPrefillChunkSpan
	}{
		{
			name:         "single-chunk-under-cap",
			position:     0,
			total:        128,
			context:      4096,
			runtimeWidth: 2048,
			journalCap:   134,
			want: []dsparkPrefillChunkSpan{
				{offset: 0, position: 0, count: 128, final: true, batched: true},
			},
		},
		{
			name:         "exact-journal-cap",
			position:     0,
			total:        134,
			context:      4096,
			runtimeWidth: 2048,
			journalCap:   134,
			want: []dsparkPrefillChunkSpan{
				{offset: 0, position: 0, count: 134, final: true, batched: true},
			},
		},
		{
			name:         "journal-cap-plus-one-scalar-tail",
			position:     0,
			total:        135,
			context:      4096,
			runtimeWidth: 2048,
			journalCap:   134,
			want: []dsparkPrefillChunkSpan{
				{offset: 0, position: 0, count: 134, final: false, batched: true},
				{offset: 134, position: 134, count: 1, final: true, batched: false},
			},
		},
		{
			name:         "journal-cap-plus-two-batched-tail",
			position:     0,
			total:        136,
			context:      4096,
			runtimeWidth: 2048,
			journalCap:   134,
			want: []dsparkPrefillChunkSpan{
				{offset: 0, position: 0, count: 134, final: false, batched: true},
				{offset: 134, position: 134, count: 2, final: true, batched: true},
			},
		},
		{
			name:         "resume-nonzero-multi-chunk",
			position:     100,
			total:        300,
			context:      4096,
			runtimeWidth: 2048,
			journalCap:   134,
			want: []dsparkPrefillChunkSpan{
				{offset: 0, position: 100, count: 134, final: false, batched: true},
				{offset: 134, position: 234, count: 134, final: false, batched: true},
				{offset: 268, position: 368, count: 32, final: true, batched: true},
			},
		},
		{
			name:         "runtime-width-smaller-than-journal",
			position:     10,
			total:        11,
			context:      64,
			runtimeWidth: 4,
			journalCap:   16,
			want: []dsparkPrefillChunkSpan{
				{offset: 0, position: 10, count: 4, final: false, batched: true},
				{offset: 4, position: 14, count: 4, final: false, batched: true},
				{offset: 8, position: 18, count: 3, final: true, batched: true},
			},
		},
		{
			name:         "single-row-journal-falls-back-scalar",
			position:     0,
			total:        2,
			context:      8,
			runtimeWidth: 4,
			journalCap:   1,
			want: []dsparkPrefillChunkSpan{
				{offset: 0, position: 0, count: 1, final: false, batched: false},
				{offset: 1, position: 1, count: 1, final: true, batched: false},
			},
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got, err := planDSparkPrefillChunks(tc.position, tc.total, tc.context, tc.runtimeWidth, tc.journalCap)
			if err != nil {
				t.Fatalf("planDSparkPrefillChunks() error = %v", err)
			}
			if !reflect.DeepEqual(got, tc.want) {
				t.Fatalf("plan = %+v, want %+v", got, tc.want)
			}
		})
	}
	invalid := []struct {
		name                                             string
		position, total, context, runtimeWidth, capRows int
	}{
		{"negative-pos", -1, 2, 16, 4, 4},
		{"too-few-tokens", 0, 1, 16, 4, 4},
		{"exceeds-context", 15, 2, 16, 4, 4},
		{"zero-context", 0, 2, 0, 4, 4},
		{"zero-runtime-width", 0, 2, 16, 0, 4},
		{"zero-journal-cap", 0, 2, 16, 4, 0},
	}
	for _, tc := range invalid {
		t.Run(tc.name, func(t *testing.T) {
			if _, err := planDSparkPrefillChunks(tc.position, tc.total, tc.context, tc.runtimeWidth, tc.capRows); err == nil {
				t.Fatalf("expected error for %s", tc.name)
			}
		})
	}
}

func TestDSparkPrefillJournalContiguity(t *testing.T) {
	// Compare chunked batched prefill + resume boundaries against scalar
	// token-by-token appends across ring wraps.
	const (
		context    = 64
		journalCap = 5
		epoch      = uint64(3)
	)
	tokens := make([]int, 17)
	for i := range tokens {
		tokens[i] = 100 + i*7
	}
	scalar, err := newDSparkFeatureJournal(journalCap, epoch)
	if err != nil {
		t.Fatal(err)
	}
	for pos, tok := range tokens {
		if err := scalar.append(pos, tok, epoch); err != nil {
			t.Fatalf("scalar append %d: %v", pos, err)
		}
	}

	batched, err := newDSparkFeatureJournal(journalCap, epoch)
	if err != nil {
		t.Fatal(err)
	}
	// Resume sequence: scalar [0], batched [1..7] (wraps ring + scalar tail),
	// batched [8..15] (multi-chunk + resume), scalar [16].
	if err := batched.append(0, tokens[0], epoch); err != nil {
		t.Fatal(err)
	}
	for _, seg := range [][2]int{{1, 8}, {8, 16}} {
		start, end := seg[0], seg[1]
		chunks, err := planDSparkPrefillChunks(start, end-start, context, 32, journalCap)
		if err != nil {
			t.Fatalf("plan [%d:%d]: %v", start, end, err)
		}
		for _, ch := range chunks {
			seenSlots := make(map[int]bool, ch.count)
			for row := 0; row < ch.count; row++ {
				if ch.batched {
					pos, slot, err := batched.groupedRow(ch.position, row, ch.count, epoch)
					if err != nil {
						t.Fatalf("groupedRow(%d, %d, %d): %v", ch.position, row, ch.count, err)
					}
					if pos != ch.position+row {
						t.Fatalf("pos = %d, want %d", pos, ch.position+row)
					}
					if seenSlots[slot] {
						t.Fatalf("duplicate ring slot %d in chunk %+v", slot, ch)
					}
					seenSlots[slot] = true
				}
			}
			for row := 0; row < ch.count; row++ {
				pos := ch.position + row
				if err := batched.append(pos, tokens[pos], epoch); err != nil {
					t.Fatalf("chunk append %d: %v", pos, err)
				}
			}
		}
	}
	if err := batched.append(16, tokens[16], epoch); err != nil {
		t.Fatal(err)
	}
	if err := batched.validate(len(tokens)); err != nil {
		t.Fatalf("batched validate: %v", err)
	}
	if batched.prefix != scalar.prefix || batched.frontier != scalar.frontier || batched.basePrefix != scalar.basePrefix {
		t.Fatalf("journal mismatch: batched=(frontier=%d prefix=%x base=%x) scalar=(frontier=%d prefix=%x base=%x)",
			batched.frontier, batched.prefix[:4], batched.basePrefix[:4],
			scalar.frontier, scalar.prefix[:4], scalar.basePrefix[:4])
	}
	for pos := len(tokens) - journalCap; pos < len(tokens); pos++ {
		got, err := batched.row(pos, epoch)
		if err != nil {
			t.Fatalf("batched row %d: %v", pos, err)
		}
		want, err := scalar.row(pos, epoch)
		if err != nil {
			t.Fatalf("scalar row %d: %v", pos, err)
		}
		if got != want {
			t.Fatalf("row %d = %+v, want %+v", pos, got, want)
		}
	}
}

func TestDSparkPrefillSourceGate(t *testing.T) {
	prefillSrc, err := os.ReadFile("dspark_cuda_prefill_linux.go")
	if err != nil {
		t.Fatal(err)
	}
	planSrc, err := os.ReadFile("dspark_prefill_plan.go")
	if err != nil {
		t.Fatal(err)
	}
	journalSrc, err := os.ReadFile("dspark_feature_journal.go")
	if err != nil {
		t.Fatal(err)
	}
	actual := dsparkSourceFunction(t, string(prefillSrc), "func (s *cudaRequestState) evalDSparkPrefillBatch(") + "\n" +
		dsparkSourceFunction(t, string(prefillSrc), "func (f *cudaDSparkFeatures) publishPrefillChunk(") + "\n"

	// Strip package/imports from planSrc and journalSrc so we can compile the
	// real chunk planner and real feature journal directly alongside the real
	// CUDA prefill entry points on any host OS.
	planBody := dsparkSourceFunction(t, string(planSrc), "func planDSparkPrefillChunks(")
	fixture := `package main

import (
	"crypto/sha256"
	"encoding/binary"
	"errors"
	"fmt"
	"testing"
)

var dsv4 = struct{ ErrClosed, ErrDesynchronized error }{
	ErrClosed:         errors.New("closed"),
	ErrDesynchronized: errors.New("desynchronized"),
}

var Flash = struct{ Vocab, SlidingWindow int }{Vocab: 256, SlidingWindow: 4}

type dsparkPrefillChunkSpan struct {
	offset, position, count int
	final, batched          bool
}

type embeddingMeta struct{ dimensions [2]uint64 }
type outputMeta struct{ embedding embeddingMeta }
type modelMeta struct{ output outputMeta }

type batchCall struct {
	position int
	tokens   []int
	logits   bool
}

type cudaRuntime struct {
	ctx, pos         int
	width            int
	failed           error
	dspark           *cudaDSparkFeatures
	streamingExperts *struct{}
	model            *modelMeta
	batchProgress    func(int) error
	evalErrAt        int
	batchErrAtCall   int
	batchCalls       []batchCall
	scalarCalls      []int
}

func (r *cudaRuntime) prefillWidth() int { return r.width }

func (r *cudaRuntime) evalBatch(tokens []int, position int, logits bool) error {
	r.batchCalls = append(r.batchCalls, batchCall{position: position, tokens: append([]int(nil), tokens...), logits: logits})
	if r.batchErrAtCall == len(r.batchCalls) {
		r.failed = errors.New("injected evalBatch failure")
		return r.failed
	}
	r.pos += len(tokens)
	return nil
}

func dsparkRequestOpen(r *cudaRuntime) error {
	if r == nil {
		return dsv4.ErrClosed
	}
	return r.failed
}

type cudaDSparkHistory struct {
	journal *dsparkFeatureJournal
}

func (h *cudaDSparkHistory) reset() error {
	j, err := newDSparkFeatureJournal(len(h.journal.rows), h.journal.epoch+1)
	if err != nil {
		return err
	}
	h.journal = j
	return nil
}

type cudaDSparkGroupedCapture struct {
	start      int
	tokens     []int
	generation uint64
}

type cudaDSparkFeatures struct {
	r            *cudaRuntime
	request      *cudaRequestState
	history      *cudaDSparkHistory
	grouped      *cudaDSparkGroupedCapture
	position     int
	token        int
	generation   uint64
	published    bool
	closed       bool
	beginErrCall int
	beginCalls   int
	sealErrCall  int
	sealCalls    int
	invalidations int
}

func (f *cudaDSparkFeatures) bound() bool {
	return f != nil && !f.closed && f.request != nil && !f.request.closed && f.request.runtime == f.r && f.request.dspark == f && f.r != nil
}

func (f *cudaDSparkFeatures) beginGrouped(tokens []int, position int) error {
	f.beginCalls++
	if f.beginErrCall == f.beginCalls {
		return errors.New("injected beginGrouped failure")
	}
	if !f.bound() || position != f.r.pos || position != f.history.journal.frontier || len(tokens) < 2 || len(tokens) > len(f.history.journal.rows) {
		return errors.New("invalid grouped begin")
	}
	f.grouped = &cudaDSparkGroupedCapture{start: position, tokens: append([]int(nil), tokens...), generation: f.request.generation}
	f.published = false
	return nil
}

func (f *cudaDSparkFeatures) sealGrouped() error {
	f.sealCalls++
	if f.sealErrCall == f.sealCalls {
		return errors.New("injected sealGrouped failure")
	}
	g := f.grouped
	if g == nil || f.r.dspark != f || f.r.pos != g.start+len(g.tokens) {
		return errors.New("incomplete grouped seal")
	}
	for row, tok := range g.tokens {
		if err := f.history.journal.append(g.start+row, tok, f.history.journal.epoch); err != nil {
			return err
		}
	}
	f.position = g.start + len(g.tokens) - 1
	f.token = g.tokens[len(g.tokens)-1]
	f.generation = g.generation + uint64(len(g.tokens)) - 1
	f.request.generation = f.generation + 1
	f.grouped = nil
	f.published = true
	return nil
}

func (f *cudaDSparkFeatures) invalidate() {
	f.invalidations++
	f.position, f.token, f.published = -1, -1, false
	f.grouped = nil
}

type cudaRequestState struct {
	runtime        *cudaRuntime
	closed         bool
	dspark         *cudaDSparkFeatures
	generation     uint64
	lifecycleEpoch uint64
	epochErrCall   int
	epochCalls     int
}

func (s *cudaRequestState) invalidateDSpark() {
	s.generation++
	if s.dspark != nil {
		s.dspark.invalidate()
		_ = s.dspark.history.reset()
	}
}

func (s *cudaRequestState) advanceSpeculativeEpoch() error {
	s.epochCalls++
	if s.epochErrCall == s.epochCalls {
		return errors.New("injected epoch overflow")
	}
	s.lifecycleEpoch++
	return nil
}

type cudaScalarPhase int
const cudaScalarUnqualified cudaScalarPhase = 0
func (s *cudaRequestState) evalWithLogits(token, position int, logits bool, phase cudaScalarPhase) error {
	if !logits || phase != cudaScalarUnqualified { return errors.New("wrong prefill phase") }
	return s.eval(token, position)
}
func (s *cudaRequestState) eval(token, position int) error {
	s.runtime.scalarCalls = append(s.runtime.scalarCalls, position)
	if s.runtime.evalErrAt == position+1 {
		s.invalidateDSpark()
		_ = s.advanceSpeculativeEpoch()
		return errors.New("injected scalar eval failure")
	}
	if position != s.runtime.pos || position != s.dspark.history.journal.frontier {
		return errors.New("scalar frontier mismatch")
	}
	s.runtime.pos++
	if err := s.dspark.history.journal.append(position, token, s.dspark.history.journal.epoch); err != nil {
		return err
	}
	s.dspark.position = position
	s.dspark.token = token
	s.dspark.generation = s.generation
	s.generation++
	s.dspark.published = true
	return s.advanceSpeculativeEpoch()
}

func newFixture(ctx, width, journalCap int) *cudaRequestState {
	j, err := newDSparkFeatureJournal(journalCap, 1)
	if err != nil {
		panic(err)
	}
	r := &cudaRuntime{ctx: ctx, width: width, model: &modelMeta{output: outputMeta{embedding: embeddingMeta{dimensions: [2]uint64{0, 256}}}}}
	s := &cudaRequestState{runtime: r, generation: 1, lifecycleEpoch: 1}
	f := &cudaDSparkFeatures{r: r, request: s, history: &cudaDSparkHistory{journal: j}, position: -1, token: -1}
	s.dspark = f
	return s
}

func TestContiguousAndResume(t *testing.T) {
	// Scalar control across 10 tokens.
	scalar := newFixture(32, 16, 3)
	tokens := []int{10, 11, 12, 13, 14, 15, 16, 17, 18, 19}
	for pos, tok := range tokens {
		if err := scalar.eval(tok, pos); err != nil {
			t.Fatal(err)
		}
	}

	// Resume sequence: scalar pos 0 -> batch [1..5] (chunk 3 + chunk 1 scalar tail -> 4 tokens) -> batch [5..9] (chunk 3 + chunk 1 scalar tail -> 4 tokens) -> scalar pos 9.
	s := newFixture(32, 16, 3)
	if err := s.eval(tokens[0], 0); err != nil {
		t.Fatal(err)
	}
	if err := s.evalDSparkPrefillBatch(tokens[1:5], 1); err != nil {
		t.Fatalf("first batch: %v", err)
	}
	if len(s.runtime.batchCalls) != 1 || s.runtime.batchCalls[0].logits {
		t.Fatalf("first batch calls = %+v, want 1 non-final batch before scalar tail", s.runtime.batchCalls)
	}
	if err := s.evalDSparkPrefillBatch(tokens[5:10], 5); err != nil {
		t.Fatalf("second batch: %v", err)
	}
	// Second batch has 5 tokens with journalCap 3: chunk [5..7] (logits=false) + chunk [8..9] (logits=true).
	if len(s.runtime.batchCalls) != 3 || s.runtime.batchCalls[1].logits || !s.runtime.batchCalls[2].logits {
		t.Fatalf("batch calls = %+v, want final chunk logits=true only", s.runtime.batchCalls)
	}
	if s.runtime.dspark != nil || !s.dspark.published || s.dspark.position != 9 || s.dspark.token != tokens[9] {
		t.Fatalf("post-prefill feature state invalid: pos=%d tok=%d pub=%v active=%v", s.dspark.position, s.dspark.token, s.dspark.published, s.runtime.dspark)
	}
	if s.generation != s.dspark.generation+1 || s.generation != scalar.generation {
		t.Fatalf("generation = %d (feature=%d), want %d", s.generation, s.dspark.generation, scalar.generation)
	}
	if err := s.dspark.history.journal.validate(len(tokens)); err != nil {
		t.Fatalf("journal validate: %v", err)
	}
	if s.dspark.history.journal.prefix != scalar.dspark.history.journal.prefix {
		t.Fatalf("prefix mismatch vs scalar control")
	}
}

func TestFailureInvalidation(t *testing.T) {
	// 1. Preflight rejection preserves prior published frontier and does not poison runtime.
	s := newFixture(8, 16, 3)
	if err := s.eval(5, 0); err != nil {
		t.Fatal(err)
	}
	priorEpoch := s.dspark.history.journal.epoch
	if err := s.evalDSparkPrefillBatch([]int{6, 999}, 1); err == nil {
		t.Fatal("out-of-vocab token accepted")
	}
	if s.runtime.failed != nil || !s.dspark.published || s.dspark.history.journal.epoch != priorEpoch || s.dspark.position != 0 {
		t.Fatal("preflight rejection mutated published frontier")
	}

	// 2. evalBatch failure on chunk 0 invalidates DSpark, clears r.dspark, and poisons runtime.
	s = newFixture(16, 16, 3)
	s.runtime.batchErrAtCall = 1
	if err := s.evalDSparkPrefillBatch([]int{1, 2, 3, 4}, 0); !errors.Is(err, dsv4.ErrDesynchronized) {
		t.Fatalf("evalBatch chunk 0 failure not poisoned: %v", err)
	}
	if s.runtime.dspark != nil || s.dspark.published || s.dspark.history.journal.epoch != 2 || !errors.Is(s.runtime.failed, dsv4.ErrDesynchronized) {
		t.Fatal("evalBatch chunk 0 failure did not invalidate DSpark state")
	}

	// 3. sealGrouped failure on chunk 0 poisons runtime and invalidates DSpark because r.pos advanced.
	s = newFixture(16, 16, 3)
	s.dspark.sealErrCall = 1
	if err := s.evalDSparkPrefillBatch([]int{1, 2, 3}, 0); !errors.Is(err, dsv4.ErrDesynchronized) {
		t.Fatalf("sealGrouped failure not poisoned: %v", err)
	}
	if s.runtime.dspark != nil || s.dspark.published || s.dspark.history.journal.epoch != 2 || !errors.Is(s.runtime.failed, dsv4.ErrDesynchronized) {
		t.Fatal("sealGrouped failure did not invalidate DSpark state")
	}

	// 4. beginGrouped failure on chunk 1 (after chunk 0 advanced r.pos) poisons runtime.
	s = newFixture(16, 16, 3)
	s.dspark.beginErrCall = 2
	if err := s.evalDSparkPrefillBatch([]int{1, 2, 3, 4, 5}, 0); !errors.Is(err, dsv4.ErrDesynchronized) {
		t.Fatalf("chunk 1 beginGrouped failure not poisoned: %v", err)
	}
	if s.runtime.dspark != nil || s.dspark.published || s.dspark.history.journal.epoch != 2 {
		t.Fatal("chunk 1 beginGrouped failure did not invalidate DSpark state")
	}

	// 5. Scalar tail failure after chunk 0 advanced r.pos poisons runtime.
	s = newFixture(16, 16, 3)
	s.runtime.evalErrAt = 4 // position 3
	if err := s.evalDSparkPrefillBatch([]int{1, 2, 3, 4}, 0); !errors.Is(err, dsv4.ErrDesynchronized) {
		t.Fatalf("scalar tail failure not poisoned: %v", err)
	}
	if s.runtime.dspark != nil || s.dspark.published || s.dspark.history.journal.epoch < 2 {
		t.Fatal("scalar tail failure did not invalidate DSpark state")
	}

	// 6. advanceSpeculativeEpoch failure after sealGrouped poisons runtime.
	s = newFixture(16, 16, 3)
	s.epochErrCall = 1
	if err := s.evalDSparkPrefillBatch([]int{1, 2, 3}, 0); !errors.Is(err, dsv4.ErrDesynchronized) {
		t.Fatalf("epoch failure not poisoned: %v", err)
	}
	if s.dspark.published || s.dspark.history.journal.epoch != 2 {
		t.Fatal("epoch failure did not invalidate DSpark state")
	}

	// 7. batchProgress failure after chunk 0 poisons runtime.
	s = newFixture(16, 16, 3)
	s.runtime.batchProgress = func(int) error { return errors.New("progress cancelled") }
	if err := s.evalDSparkPrefillBatch([]int{1, 2, 3}, 0); !errors.Is(err, dsv4.ErrDesynchronized) {
		t.Fatalf("progress failure not poisoned: %v", err)
	}
	if s.dspark.published || s.dspark.history.journal.epoch != 2 {
		t.Fatal("progress failure did not invalidate DSpark state")
	}
}
`
	// Extract the journal type and methods verbatim from dspark_feature_journal.go
	// starting at `type dsparkFeatureJournal struct`.
	journalIdx := strings.Index(string(journalSrc), "type dsparkFeatureJournal struct")
	if journalIdx < 0 {
		t.Fatal("dsparkFeatureJournal definition not found")
	}
	journalBody := string(journalSrc[journalIdx:])

	runCase := func(t *testing.T, code, wantFail string) {
		t.Helper()
		dir := t.TempDir()
		if err := os.WriteFile(filepath.Join(dir, "prefill_gate_test.go"), []byte(fixture+"\n"+planBody+"\n"+journalBody+"\n"+code), 0600); err != nil {
			t.Fatal(err)
		}
		cmd := exec.Command("go", "test", "-count=1", "prefill_gate_test.go")
		cmd.Dir = dir
		out, err := cmd.CombinedOutput()
		if wantFail == "" {
			if err != nil {
				t.Fatalf("baseline failed: %v\n%s", err, out)
			}
			return
		}
		if err == nil || !strings.Contains(string(out), wantFail) {
			t.Fatalf("mutant did not fail with %q: err=%v\n%s", wantFail, err, out)
		}
	}

	t.Run("baseline", func(t *testing.T) {
		runCase(t, actual, "")
	})
	for _, tc := range []struct {
		name, old, new, want string
	}{
		{"drop-invalidate", "s.invalidateDSpark()\n", "", "did not invalidate DSpark state"},
		{"drop-desync", "r.failed = errors.Join(dsv4.ErrDesynchronized, err)", "r.failed = err", "failure not poisoned"},
		{"drop-clear-active", "r.dspark = nil\n", "", "invalid feature owner"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if strings.Count(actual, tc.old) != 1 {
				t.Fatalf("mutation site %q count = %d, want 1", tc.old, strings.Count(actual, tc.old))
			}
			runCase(t, strings.Replace(actual, tc.old, tc.new, 1), tc.want)
		})
	}
}
