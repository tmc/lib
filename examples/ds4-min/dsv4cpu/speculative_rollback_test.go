package dsv4cpu

import (
	"math"
	"reflect"
	"testing"
)

type cpuRollbackState struct {
	raw        *Cache
	comp       *Compressor
	compressed []float32
	pos        int
}

type cpuRollbackSnapshot struct {
	rawCount   int
	rawRows    []float32
	compPos    int
	compKV     []float32
	compScore  []float32
	compressed []float32
	pos        int
}

func newCPURollbackState(t *testing.T, dim, rawCap, ratio int) *cpuRollbackState {
	t.Helper()
	raw, err := NewCache(dim, rawCap)
	if err != nil {
		t.Fatal(err)
	}
	comp, err := NewCompressor(dim, ratio)
	if err != nil {
		t.Fatal(err)
	}
	return &cpuRollbackState{raw: raw, comp: comp}
}

func (s *cpuRollbackState) snapshot() cpuRollbackSnapshot {
	return cpuRollbackSnapshot{
		rawCount:   s.raw.count,
		rawRows:    append([]float32(nil), s.raw.rows...),
		compPos:    s.comp.position,
		compKV:     append([]float32(nil), s.comp.kv...),
		compScore:  append([]float32(nil), s.comp.score...),
		compressed: append([]float32(nil), s.compressed...),
		pos:        s.pos,
	}
}

func (s *cpuRollbackState) restore(snap cpuRollbackSnapshot) {
	s.raw.count = snap.rawCount
	copy(s.raw.rows, snap.rawRows)
	s.comp.position = snap.compPos
	copy(s.comp.kv, snap.compKV)
	copy(s.comp.score, snap.compScore)
	if len(snap.compressed) == 0 {
		s.compressed = nil
	} else {
		s.compressed = append(s.compressed[:0], snap.compressed...)
	}
	s.pos = snap.pos
}

func (s *cpuRollbackState) evalToken(t *testing.T, token int) []float32 {
	t.Helper()
	dim := s.raw.width
	kv := make([]float32, dim)
	compKV := make([]float32, s.comp.projectionWidth)
	compScore := make([]float32, s.comp.projectionWidth)
	for i := 0; i < dim; i++ {
		// Bounded signed O(1) values keep softmax weights distributed across
		// all raw and compressed rows so any leaked or missing row changes the
		// attention output measurably.
		kv[i] = float32(math.Sin(float64(token+1)*0.7 + float64(i+1)*0.5 + float64(s.pos)*0.3))
	}
	for i := 0; i < s.comp.projectionWidth; i++ {
		compKV[i] = float32(math.Cos(float64(token+2)*0.6 + float64(i+1)*0.4 - float64(s.pos)*0.2))
		compScore[i] = float32(math.Sin(float64(token*3+i+s.pos)*0.5)) * 0.5
	}
	if err := s.raw.Push(kv); err != nil {
		t.Fatal(err)
	}
	pooled := make([]float32, dim)
	emitted, err := s.comp.Push(pooled, compKV, compScore, s.pos)
	if err != nil {
		t.Fatal(err)
	}
	if emitted {
		for _, v := range pooled {
			s.compressed = append(s.compressed, half(toHalf(v)))
		}
	}
	rows := append([]float32(nil), s.raw.rows[:s.raw.count*dim]...)
	rows = append(rows, s.compressed...)
	q := make([]float32, dim)
	for i := range q {
		q[i] = float32(math.Cos(float64(token+1)*0.4 + float64(i+1)*0.6))
	}
	out := make([]float32, dim)
	if err := Attend(out, q, rows, []float32{0.25}, dim); err != nil {
		t.Fatal(err)
	}
	s.pos++
	return out
}

// TestCPUCacheAndCompressorRollbackAcceptARejectBDiscardC exercises Row 18
// directly on dsv4cpu.Cache and dsv4cpu.Compressor across BOTH a ratio-4
// dual-lane compression emission boundary and a raw sliding-window eviction
// boundary.
func TestCPUCacheAndCompressorRollbackAcceptARejectBDiscardC(t *testing.T) {
	const (
		dim    = 8
		rawCap = 4
		ratio  = 4
	)
	// Prefix of 2 tokens (pos 0, 1). Speculating [A=10, B=20, C=30] at
	// pos 2, 3, 4 crosses:
	//   - pos 3 (B): ratio-4 emission + dual-lane compressor rotation!
	//   - pos 4 (C): raw sliding-window eviction (capacity 4 -> drops pos 0)!
	prompt := []int{1, 2}
	drafts := []int{10, 20, 30} // A, B, C
	followUp := []int{40, 50, 60, 70}

	spec := newCPURollbackState(t, dim, rawCap, ratio)
	ref := newCPURollbackState(t, dim, rawCap, ratio)
	for _, tok := range prompt {
		spec.evalToken(t, tok)
		ref.evalToken(t, tok)
	}

	// Speculative cycle: snapshot frontier, evaluate [A, B, C], accept A,
	// reject B, discard C, then restore and replay only A.
	frontier := spec.snapshot()
	for _, tok := range drafts {
		spec.evalToken(t, tok)
	}
	if len(spec.compressed) != dim || spec.raw.count != rawCap {
		t.Fatalf("speculative batch did not cross ratio-4 emission and raw eviction: compressed=%d raw=%d",
			len(spec.compressed), spec.raw.count)
	}
	spec.restore(frontier)
	gotAfterA := spec.evalToken(t, drafts[0])

	// Clean never-proposed reference only ever evaluates A after prompt.
	wantAfterA := ref.evalToken(t, drafts[0])

	if !reflect.DeepEqual(gotAfterA, wantAfterA) {
		t.Fatalf("post-A attention output differs:\n got=%v\nwant=%v", gotAfterA, wantAfterA)
	}
	if spec.pos != ref.pos || spec.raw.count != ref.raw.count ||
		!reflect.DeepEqual(spec.raw.rows, ref.raw.rows) ||
		spec.comp.position != ref.comp.position ||
		!reflect.DeepEqual(spec.comp.kv, ref.comp.kv) ||
		!reflect.DeepEqual(spec.comp.score, ref.comp.score) ||
		!reflect.DeepEqual(spec.compressed, ref.compressed) {
		t.Fatal("KV cache or compressor state after rollback differs from never-proposed reference")
	}

	// Continue decoding past the next ratio-4 boundary and eviction to ensure
	// rolling compressor lanes and evicted raw slots are clean.
	for i, tok := range followUp {
		got := spec.evalToken(t, tok)
		want := ref.evalToken(t, tok)
		if !reflect.DeepEqual(got, want) {
			t.Fatalf("follow-up step %d (token %d) diverged:\n got=%v\nwant=%v", i, tok, got, want)
		}
	}

	// Negative control: truncating emitted compressed rows and pos without
	// restoring the raw sliding window and rolling compressor lanes must be
	// caught immediately.
	t.Run("mutant_partial_rollback_detected", func(t *testing.T) {
		buggy := newCPURollbackState(t, dim, rawCap, ratio)
		for _, tok := range prompt {
			buggy.evalToken(t, tok)
		}
		for _, tok := range drafts {
			buggy.evalToken(t, tok)
		}
		// Buggy rollback: truncates position and compressed output count back to
		// post-A, but leaves raw window eviction and rotated compressor lanes
		// polluted by B and C.
		buggy.pos = len(prompt) + 1
		buggy.comp.position = len(prompt) + 1
		buggy.compressed = buggy.compressed[:0]

		buggyNext := buggy.evalToken(t, followUp[0])
		clean := newCPURollbackState(t, dim, rawCap, ratio)
		for _, tok := range append(append([]int(nil), prompt...), drafts[0]) {
			clean.evalToken(t, tok)
		}
		cleanNext := clean.evalToken(t, followUp[0])
		if reflect.DeepEqual(buggyNext, cleanNext) {
			t.Fatal("partial rollback mutant was not detected on subsequent attention output")
		}
	})
}
