package stepreproducer

import (
	"bytes"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/examples/internal/servesettings"
	cudakv "github.com/tmc/lib/nvidia/x/nn/kv"
	"github.com/tmc/lib/nvidia/x/obs/iket"
)

func TestShadow(t *testing.T) {
	s := NewShadow(2, 8)
	s.Write([]Row{{Token: 5, Slot: 1, Pos: 0}, {Token: 6, Slot: 1, Pos: 1}, {Token: 7, Slot: 1, Pos: 2}, {Token: 9, Slot: 4, Pos: 0}, {Token: 9, Slot: 0, Pos: 8}})
	tests := []struct {
		name    string
		forget  [3]int // slot, lo, hi; slot -1 forgets nothing
		slot, n int
		want    []int32
		wantErr bool
	}{
		{"known prefix", [3]int{-1}, 1, 3, []int32{5, 6, 7}, false},
		{"empty prefix", [3]int{-1}, 0, 0, []int32{}, false},
		{"past written", [3]int{-1}, 1, 4, nil, true},
		{"never written slot", [3]int{-1}, 0, 1, nil, true},
		{"forgotten middle", [3]int{1, 1, 2}, 1, 3, nil, true},
		{"forgotten after prefix", [3]int{1, 2, 3}, 1, 2, []int32{5, 6}, false},
		{"slot out of range", [3]int{-1}, 2, 0, nil, true},
		{"prefix out of range", [3]int{-1}, 1, 9, nil, true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			s := NewShadow(2, 8)
			s.Write([]Row{{Token: 5, Slot: 1, Pos: 0}, {Token: 6, Slot: 1, Pos: 1}, {Token: 7, Slot: 1, Pos: 2}})
			if tt.forget[0] >= 0 {
				s.Forget(tt.forget[0], tt.forget[1], tt.forget[2])
			}
			got, err := s.Prefix(tt.slot, tt.n)
			if (err != nil) != tt.wantErr {
				t.Fatalf("Prefix(%d, %d) error %v, want error %v", tt.slot, tt.n, err, tt.wantErr)
			}
			if err == nil && !reflect.DeepEqual(got, tt.want) {
				t.Fatalf("Prefix(%d, %d) = %v, want %v", tt.slot, tt.n, got, tt.want)
			}
		})
	}
	// A later write replaces an earlier one, as the cache does.
	s.Write([]Row{{Token: 8, Slot: 1, Pos: 1}})
	if got, _ := s.Prefix(1, 3); !reflect.DeepEqual(got, []int32{5, 8, 7}) {
		t.Fatalf("after overwrite Prefix = %v, want [5 8 7]", got)
	}
}

func TestGroups(t *testing.T) {
	d := func(slot, pos int) Row { return Row{Token: 1, Slot: slot, Pos: pos} }
	p := func(slot, pos int) Row { return Row{Token: 1, Slot: slot, Pos: pos, Prompt: true} }
	tests := []struct {
		name    string
		rows    []Row
		outputs []int
		want    []group
		wantErr string
	}{
		{"decode batch", []Row{d(3, 9), d(1, 4)}, []int{0, 1},
			[]group{{slot: 3, first: 0, n: 1, output: true}, {slot: 1, first: 1, n: 1, output: true}}, ""},
		{"prompt chunk then decode", []Row{p(2, 0), p(2, 1), p(2, 2), d(0, 7)}, []int{2, 3},
			[]group{{slot: 2, first: 0, n: 3, prompt: true, output: true}, {slot: 0, first: 3, n: 1, output: true}}, ""},
		{"unfinished prompt chunk", []Row{p(2, 0), p(2, 1), d(0, 7)}, []int{2},
			[]group{{slot: 2, first: 0, n: 2, prompt: true}, {slot: 0, first: 2, n: 1, output: true}}, ""},
		{"prompt rows split by a gap", []Row{p(2, 0), p(2, 2)}, nil, nil, "two row runs"},
		{"prompt then decode on one slot", []Row{p(1, 4), d(1, 5)}, []int{1}, nil, "two row runs"},
		{"speculative verify", []Row{d(1, 4), d(1, 5)}, []int{0, 1}, nil, "speculative"},
		{"output inside a run", []Row{p(2, 0), p(2, 1)}, []int{0}, nil, "not the last row"},
		{"output past the rows", []Row{d(1, 4)}, []int{1}, nil, "not the last row"},
		{"outputs out of order", []Row{d(1, 4), d(2, 4)}, []int{1, 0}, nil, "row order"},
		{"output repeated", []Row{d(1, 4), d(2, 4)}, []int{1, 1}, nil, "repeated"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := groups(tt.rows, tt.outputs)
			if tt.wantErr != "" {
				if err == nil || !strings.Contains(err.Error(), tt.wantErr) {
					t.Fatalf("groups error %v, want %q", err, tt.wantErr)
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			if !reflect.DeepEqual(got, tt.want) {
				t.Fatalf("groups =\n%+v\nwant\n%+v", got, tt.want)
			}
		})
	}
}

func testMeta(source string) Meta {
	m := Meta{
		StepID:      17,
		KVSource:    source,
		KVHash:      iket.KVDigest([]byte("kv")),
		GraphKey:    0x10002,
		Kernels:     []iket.ReproducerKernel{{Name: "serve_rmsnorm", ModuleHash: strings.Repeat("ab", 32)}},
		WeightsHash: strings.Repeat("cd", 32),
		DType:       "bf16",
		Settings:    []byte(`{"slots":4}`),
		StepTimeNs:  60_000_000,
		Cause:       "step_latency",
		Tracing:     true,
	}
	if source == iket.KVPages {
		m.KVFile = "reproducer/kv.bin"
	}
	return m
}

// testStep is a mixed step: slot 3 decodes at position 4 and slot 1
// prefills positions 2 to 4 of its prompt and finishes it.
func testStep() (*Shadow, []Row, []int) {
	s := NewShadow(4, 16)
	s.Write([]Row{{Token: 30, Slot: 3, Pos: 0}, {Token: 31, Slot: 3, Pos: 1}, {Token: 32, Slot: 3, Pos: 2}, {Token: 33, Slot: 3, Pos: 3}})
	s.Write([]Row{{Token: 10, Slot: 1, Pos: 0}, {Token: 11, Slot: 1, Pos: 1}})
	rows := []Row{{Token: 34, Slot: 3, Pos: 4}, {Token: 12, Slot: 1, Pos: 2, Prompt: true}, {Token: 13, Slot: 1, Pos: 3, Prompt: true}, {Token: 14, Slot: 1, Pos: 4, Prompt: true}}
	return s, rows, []int{0, 3}
}

func TestBuild(t *testing.T) {
	shadow, rows, outputs := testStep()
	r, slots, err := Build(rows, outputs, shadow, testMeta(iket.KVPrefill))
	if err != nil {
		t.Fatal(err)
	}
	want := []iket.ReproducerRow{
		{Kind: iket.RowDecode, Seq: 0, Pos: 4, SeqLen: 5, Tokens: []int32{34}, Prefix: []int32{30, 31, 32, 33}, Output: true},
		{Kind: iket.RowPrompt, Seq: 1, Pos: 2, SeqLen: 5, Tokens: []int32{12, 13, 14}, Prefix: []int32{10, 11}, Output: true},
	}
	if !reflect.DeepEqual(r.Rows, want) {
		t.Errorf("rows =\n%+v\nwant\n%+v", r.Rows, want)
	}
	if !reflect.DeepEqual(slots, []int{3, 1}) {
		t.Errorf("slots = %v, want [3 1]", slots)
	}
	if err := r.Validate(); err != nil {
		t.Errorf("Validate: %v", err)
	}

	pages, _, err := Build(rows, outputs, nil, testMeta(iket.KVPages))
	if err != nil {
		t.Fatal(err)
	}
	for i, row := range pages.Rows {
		if row.Prefix != nil {
			t.Errorf("pages row %d has prefix %v", i, row.Prefix)
		}
	}

	m := testMeta(iket.KVPrefill)
	m.Eager = true
	eager, _, err := Build(rows, outputs, shadow, m)
	if err != nil {
		t.Fatal(err)
	}
	if eager.GraphKey != 0 || !eager.Eager {
		t.Errorf("eager reproducer has graph key %#x, eager %v", eager.GraphKey, eager.Eager)
	}

	shadow.Forget(1, 1, 2)
	if _, _, err := Build(rows, outputs, shadow, testMeta(iket.KVPrefill)); err == nil || !strings.Contains(err.Error(), "unknown contents") {
		t.Errorf("Build with forgotten prefix: %v, want unknown contents", err)
	}
}

// TestPlanReplayRoundTrip checks that a replay laid out by PlanReplay,
// rebuilding its KV from the plan's prefill steps, describes the same
// step: rebuilding the reproducer from the replay's rows gives the
// captured input hash.
func TestPlanReplayRoundTrip(t *testing.T) {
	for _, chunk := range []int{1, 3, 64} {
		shadow, rows, outputs := testStep()
		r, _, err := Build(rows, outputs, shadow, testMeta(iket.KVPrefill))
		if err != nil {
			t.Fatal(err)
		}
		p, err := PlanReplay(r, 4, chunk)
		if err != nil {
			t.Fatal(err)
		}
		replay := NewShadow(4, 16)
		for i, step := range p.Rebuild {
			if len(step) > chunk {
				t.Fatalf("chunk %d: rebuild step %d has %d rows", chunk, i, len(step))
			}
			replay.Write(step)
		}
		got, slots, err := Build(p.Rows, p.Outputs, replay, testMeta(iket.KVPrefill))
		if err != nil {
			t.Fatalf("chunk %d: rebuild: %v", chunk, err)
		}
		if got.InputHash != r.InputHash {
			t.Errorf("chunk %d: replay input hash %s, captured %s", chunk, got.InputHash, r.InputHash)
		}
		if !reflect.DeepEqual(slots, p.Slots) {
			t.Errorf("chunk %d: replay slots %v, plan %v", chunk, slots, p.Slots)
		}
	}
}

func TestPlanReplayRefuses(t *testing.T) {
	shadow, rows, outputs := testStep()
	r, _, err := Build(rows, outputs, shadow, testMeta(iket.KVPrefill))
	if err != nil {
		t.Fatal(err)
	}
	if _, err := PlanReplay(r, 1, 16); err == nil {
		t.Error("PlanReplay with too few slots succeeded")
	}
	if _, err := PlanReplay(r, 4, 0); err == nil {
		t.Error("PlanReplay with zero chunk succeeded")
	}
	r.Rows[1].Seq = 5
	if _, err := PlanReplay(r, 4, 16); err == nil {
		t.Error("PlanReplay with out-of-order seq succeeded")
	}
}

// TestKVRanges gathers a cache whose elements hold their own index and
// decodes each gathered index back into slot, layer, position and
// dimension, so the ranges are checked against the layout, not against
// the offset formula.
func TestKVRanges(t *testing.T) {
	const slots, layers, maxSeq, kvDim = 3, 2, 5, 4
	l := cudakv.Layout{Codec: cudakv.BF16, Slots: slots, Layers: layers, Tokens: maxSeq, Heads: 2, HeadDim: kvDim / 2}
	spans := []KVSpan{{Slot: 2, N: 3}, {Slot: 0, N: 0}, {Slot: 1, N: 1}}
	ranges, err := KVRanges(spans, l)
	if err != nil {
		t.Fatal(err)
	}
	if len(ranges) != 2*layers {
		t.Fatalf("KVRanges = %v, want %d ranges: empty spans have none", ranges, 2*layers)
	}
	type coord struct{ slot, layer, pos, dim int }
	var got []coord
	for _, r := range ranges {
		for idx := r.Off; idx < r.Off+r.N; idx++ {
			if idx >= slots*layers*maxSeq*kvDim {
				t.Fatalf("index %d outside the cache", idx)
			}
			got = append(got, coord{idx / (layers * maxSeq * kvDim), idx / (maxSeq * kvDim) % layers, idx / kvDim % maxSeq, idx % kvDim})
		}
	}
	var want []coord
	for _, sp := range spans {
		for l := range layers {
			for p := range sp.N {
				for d := range kvDim {
					want = append(want, coord{sp.Slot, l, p, d})
				}
			}
		}
	}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("gathered\n%v\nwant\n%v", got, want)
	}
	if n := KVBytes(ranges); n != int64(len(want))*2*2 {
		t.Fatalf("KVBytes = %d, want %d", n, len(want)*4)
	}
	fp8 := l
	fp8.Codec, fp8.Scale = cudakv.FP8E4M3, cudakv.ScalePerTensor
	for _, tt := range []struct {
		name  string
		spans []KVSpan
		l     cudakv.Layout
	}{
		{"slot_out_of_range", []KVSpan{{Slot: slots, N: 1}}, l},
		{"negative_slot", []KVSpan{{Slot: -1, N: 1}}, l},
		{"span_past_cache", []KVSpan{{Slot: 0, N: maxSeq + 1}}, l},
		{"negative_span", []KVSpan{{Slot: 0, N: -1}}, l},
		{"fp8_cache", spans, fp8},
		{"bad_layout", nil, cudakv.Layout{Codec: cudakv.BF16}},
	} {
		if rs, err := KVRanges(tt.spans, tt.l); err == nil {
			t.Errorf("%s: KVRanges = %v, want error", tt.name, rs)
		}
	}
}

func TestKVRoundTrip(t *testing.T) {
	v := []uint16{0, 1, 0xbeef, 0xffff}
	b := AppendKV([]byte{9}, v)
	if !bytes.Equal(b, []byte{9, 0, 0, 1, 0, 0xef, 0xbe, 0xff, 0xff}) {
		t.Fatalf("AppendKV = % x", b)
	}
	got := make([]uint16, len(v))
	rest, err := DecodeKV(got, b[1:])
	if err != nil || len(rest) != 0 || !reflect.DeepEqual(got, v) {
		t.Fatalf("DecodeKV = %v, rest %d, %v", got, len(rest), err)
	}
	if _, err := DecodeKV(make([]uint16, 5), b[1:]); err == nil {
		t.Fatal("DecodeKV of short input succeeded")
	}
}

func TestSummarize(t *testing.T) {
	tests := []struct {
		name       string
		captured   int64
		a, b       []int64
		median     int64
		spread     int64
		reproduced bool
		wantErr    bool
	}{
		{"within spread", 105, []int64{100, 101, 99}, []int64{110, 111, 109}, 105, 10, true, false},
		{"outside spread", 200, []int64{100, 101, 99}, []int64{110, 111, 109}, 105, 10, false, false},
		{"zero spread exact", 100, []int64{100}, []int64{100}, 100, 0, true, false},
		{"zero spread off by one", 101, []int64{100}, []int64{100}, 100, 0, false, false},
		{"even block medians", 0, []int64{1, 3}, []int64{5, 9}, 4, 5, true, false},
		{"empty block", 0, []int64{1}, nil, 0, 0, false, true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			rep := &Report{CapturedNs: tt.captured, Blocks: [2][]int64{tt.a, tt.b}}
			err := Summarize(rep)
			if (err != nil) != tt.wantErr {
				t.Fatalf("Summarize error %v, want error %v", err, tt.wantErr)
			}
			if err != nil {
				return
			}
			if rep.MedianNs != tt.median || rep.AASpreadNs != tt.spread || rep.Reproduced != tt.reproduced {
				t.Fatalf("median %d spread %d reproduced %v, want %d %d %v", rep.MedianNs, rep.AASpreadNs, rep.Reproduced, tt.median, tt.spread, tt.reproduced)
			}
		})
	}
}

func writeBundle(t *testing.T, r *iket.Reproducer, kv []byte) string {
	t.Helper()
	b := iket.NewBundle(iket.Manifest{Reason: "step_latency", Reproducer: r})
	if r.KVFile != "" {
		b.Files[r.KVFile] = kv
	}
	var buf bytes.Buffer
	if err := iket.WriteBundle(&buf, b); err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(t.TempDir(), "reproducer.tar")
	if err := os.WriteFile(path, buf.Bytes(), 0o644); err != nil {
		t.Fatal(err)
	}
	return path
}

func TestLoad(t *testing.T) {
	kv := []byte("kv")
	_, rows, outputs := testStep()
	r, _, err := Build(rows, outputs, nil, testMeta(iket.KVPages))
	if err != nil {
		t.Fatal(err)
	}
	got, pages, err := Load(writeBundle(t, r, kv))
	if err != nil {
		t.Fatal(err)
	}
	if got.InputHash != r.InputHash || !bytes.Equal(pages, kv) {
		t.Fatalf("Load = %s, %q; want %s, %q", got.InputHash, pages, r.InputHash, kv)
	}
	if _, _, err := Load(writeBundle(t, r, []byte("kV"))); !errors.Is(err, iket.ErrReproducerMismatch) {
		t.Fatalf("Load with corrupt pages: %v, want ErrReproducerMismatch", err)
	}
	r.Rows[0].SeqLen++
	if _, _, err := Load(writeBundle(t, r, kv)); !errors.Is(err, iket.ErrReproducerMismatch) {
		t.Fatalf("Load with edited seq_len: %v, want ErrReproducerMismatch", err)
	}
}

// TestNewSettings checks that the fields that change without changing
// the step do not change the recorded settings, and that a field that
// changes the step does.
func TestNewSettings(t *testing.T) {
	base := servesettings.Snapshot{Prefill: servesettings.Prefill{ChunkRows: 512}}
	want, err := NewSettings(4, true, &base)
	if err != nil {
		t.Fatal(err)
	}
	volatile := base
	volatile.Generation, volatile.ActivationGeneration = 7, 8
	volatile.Sources = map[string]string{"prefill.chunk_rows": "flag"}
	volatile.UpdatedAt = time.Unix(1700000000, 0)
	volatile.WarmDurationMS = 12.5
	got, err := NewSettings(4, true, &volatile)
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(got, want) {
		t.Errorf("volatile fields changed settings:\n%s\n%s", got, want)
	}
	for name, edit := range map[string]func() (json.RawMessage, error){
		"chunk rows":   func() (json.RawMessage, error) { s := base; s.Prefill.ChunkRows = 256; return NewSettings(4, true, &s) },
		"slots":        func() (json.RawMessage, error) { return NewSettings(8, true, &base) },
		"iket kernels": func() (json.RawMessage, error) { return NewSettings(4, false, &base) },
	} {
		got, err := edit()
		if err != nil {
			t.Fatal(err)
		}
		if bytes.Equal(got, want) {
			t.Errorf("%s did not change settings", name)
		}
	}
	var decoded Settings
	if err := json.Unmarshal(want, &decoded); err != nil || decoded.Slots != 4 || !decoded.IKETKernels || decoded.Snapshot.Prefill.ChunkRows != 512 {
		t.Errorf("decoded settings %+v, %v", decoded, err)
	}
	if again, err := NewSettings(decoded.Slots, decoded.IKETKernels, &decoded.Snapshot); err != nil || !bytes.Equal(again, want) {
		t.Errorf("settings do not survive a decode and re-encode:\n%s\n%s", again, want)
	}
	if _, err := NewSettings(4, true, nil); err == nil {
		t.Error("NewSettings(nil snapshot) succeeded")
	}
}

func TestWeightsHash(t *testing.T) {
	hex := strings.Repeat("0f", 32)
	tests := []struct {
		in, want string
		wantErr  bool
	}{
		{"sha256:" + hex, hex, false},
		{hex, "", true},
		{"sha256:" + hex[:10], "", true},
		{"md5:" + hex, "", true},
	}
	for _, tt := range tests {
		got, err := WeightsHash(tt.in)
		if got != tt.want || (err != nil) != tt.wantErr {
			t.Errorf("WeightsHash(%q) = %q, %v", tt.in, got, err)
		}
	}
}

func TestDiff(t *testing.T) {
	shadow, rows, outputs := testStep()
	want, _, err := Build(rows, outputs, shadow, testMeta(iket.KVPrefill))
	if err != nil {
		t.Fatal(err)
	}
	tests := []struct {
		name string
		edit func(r *iket.Reproducer)
		diff string
	}{
		{"same", func(*iket.Reproducer) {}, "no field"},
		{"observations only", func(r *iket.Reproducer) { r.StepTimeNs++; r.Cause = "x" }, "no field"},
		{"rows", func(r *iket.Reproducer) { r.Rows[0].Tokens[0]++ }, "rows"},
		{"kv hash", func(r *iket.Reproducer) { r.KVHash = strings.Repeat("ee", 32) }, "kv_hash"},
		{"eager", func(r *iket.Reproducer) { r.Eager = true }, "graph_key"},
		{"kernels and weights", func(r *iket.Reproducer) { r.Kernels = nil; r.WeightsHash = "" }, "kernels, weights_hash"},
		{"dtype", func(r *iket.Reproducer) { r.DType = "fp8" }, "dtype"},
		{"settings", func(r *iket.Reproducer) { r.Settings = json.RawMessage(`{"slots":5}`) }, "settings"},
		{"settings whitespace", func(r *iket.Reproducer) { r.Settings = json.RawMessage(`{ "slots": 4 }`) }, "no field"},
	}
	for _, tt := range tests {
		got := *want
		got.Rows = append([]iket.ReproducerRow(nil), want.Rows...)
		got.Rows[0].Tokens = slices.Clone(want.Rows[0].Tokens)
		tt.edit(&got)
		if d := Diff(want, &got); d != tt.diff {
			t.Errorf("%s: Diff = %q, want %q", tt.name, d, tt.diff)
		}
	}
}
