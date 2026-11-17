package iket_test

import (
	"bytes"
	"encoding/json"
	"errors"
	"github.com/tmc/lib/nvidia/x/obs/iket"
	"reflect"
	"strings"
	"testing"
	"time"
)

var testKV = []byte("kv pages for seq 7 and 9")

func testReproducer(t testing.TB, source string) *iket.Reproducer {
	t.Helper()
	r := &iket.Reproducer{
		Version: iket.ReproducerVersion,
		StepID:  42,
		Rows: []iket.ReproducerRow{
			{Kind: iket.RowDecode, Seq: 7, Pos: 3, SeqLen: 4, Tokens: []int32{11}, Output: true},
			{Kind: iket.RowPrompt, Seq: 9, Pos: 2, SeqLen: 5, Tokens: []int32{21, 22, 23}},
		},
		KVSource:    source,
		KVHash:      iket.KVDigest(testKV),
		GraphKey:    0x5eed,
		Kernels:     []iket.ReproducerKernel{{Name: "serve_rmsnorm", ModuleHash: strings.Repeat("a1", 32)}, {Name: "serve_attention", ModuleHash: strings.Repeat("b2", 32)}},
		WeightsHash: strings.Repeat("c3", 32),
		DType:       "fp8",
		Settings:    json.RawMessage(`{"graphs":true,"chunk":512}`),
		StepTimeNs:  2_500_000,
		Cause:       "lazy_capture",
		Tracing:     true,
	}
	switch source {
	case iket.KVPages:
		r.KVFile = "reproducer/kv.bin"
	case iket.KVPrefill:
		r.Rows[0].Prefix = []int32{1, 2, 3}
		r.Rows[1].Prefix = []int32{4, 5}
	}
	seal(t, r)
	return r
}

func seal(t testing.TB, r *iket.Reproducer) {
	t.Helper()
	sum, err := r.Digest()
	if err != nil {
		t.Fatalf("Digest: %v", err)
	}
	r.InputHash = sum
}

func writeReproducerBundle(t *testing.T, r *iket.Reproducer, kv []byte) []byte {
	t.Helper()
	b := iket.NewBundle(iket.Manifest{
		Timestamp:  time.Unix(1700000000, 0).UTC(),
		Reason:     "tail",
		Reproducer: r,
	})
	if r.KVFile != "" {
		b.Files[r.KVFile] = kv
	}
	var buf bytes.Buffer
	if err := iket.WriteBundle(&buf, b); err != nil {
		t.Fatalf("WriteBundle: %v", err)
	}
	return buf.Bytes()
}

func TestReproducerBundleRoundTrip(t *testing.T) {
	for _, source := range []string{iket.KVPages, iket.KVPrefill} {
		t.Run(source, func(t *testing.T) {
			want := testReproducer(t, source)
			b, err := iket.ReadBundle(bytes.NewReader(writeReproducerBundle(t, want, testKV)))
			if err != nil {
				t.Fatalf("ReadBundle: %v", err)
			}
			got, err := b.Reproducer()
			if err != nil {
				t.Fatalf("Reproducer: %v", err)
			}
			// The manifest is written indented, so Settings comes back
			// reformatted; compare it compacted.
			var gs, ws bytes.Buffer
			json.Compact(&gs, got.Settings)
			json.Compact(&ws, want.Settings)
			if gs.String() != ws.String() {
				t.Errorf("settings = %s, want %s", gs.String(), ws.String())
			}
			g, w := *got, *want
			g.Settings, w.Settings = nil, nil
			if !reflect.DeepEqual(g, w) {
				t.Errorf("round trip:\n got %+v\nwant %+v", g, w)
			}
			if err := got.CheckKV(testKV); err != nil {
				t.Errorf("CheckKV: %v", err)
			}
		})
	}
}

func TestReproducerJSONRoundTrip(t *testing.T) {
	want := testReproducer(t, iket.KVPages)
	data, err := json.Marshal(want)
	if err != nil {
		t.Fatal(err)
	}
	got, err := iket.DecodeReproducer(data)
	if err != nil {
		t.Fatalf("DecodeReproducer: %v", err)
	}
	if !reflect.DeepEqual(got, want) {
		t.Errorf("round trip:\n got %+v\nwant %+v", got, want)
	}
}

// TestReproducerHashSensitivity changes one input field at a time and
// requires each change to change the input hash, and a replay that keeps
// the recorded hash to be refused.
func TestReproducerHashSensitivity(t *testing.T) {
	tests := []struct {
		name   string
		source string
		base   func(r *iket.Reproducer) // applied before sealing
		edit   func(r *iket.Reproducer)
	}{
		{"row kind", iket.KVPages, nil, func(r *iket.Reproducer) { r.Rows[0].Kind = iket.RowPrompt }},
		{"row seq", iket.KVPages, nil, func(r *iket.Reproducer) { r.Rows[0].Seq++ }},
		{"row pos", iket.KVPages, nil, func(r *iket.Reproducer) { r.Rows[1].Pos-- }},
		{"seq len", iket.KVPages, nil, func(r *iket.Reproducer) { r.Rows[0].SeqLen++ }},
		{"token id", iket.KVPages, nil, func(r *iket.Reproducer) { r.Rows[1].Tokens[2]++ }},
		{"token count", iket.KVPages, nil, func(r *iket.Reproducer) { r.Rows[1].Tokens = r.Rows[1].Tokens[:2] }},
		{"row order", iket.KVPages, nil, func(r *iket.Reproducer) { r.Rows[0], r.Rows[1] = r.Rows[1], r.Rows[0] }},
		{"row output", iket.KVPages, nil, func(r *iket.Reproducer) { r.Rows[1].Output = !r.Rows[1].Output }},
		{"prefix token", iket.KVPrefill, nil, func(r *iket.Reproducer) { r.Rows[0].Prefix[1]++ }},
		{"kv hash", iket.KVPages, nil, func(r *iket.Reproducer) { r.KVHash = strings.Repeat("d4", 32) }},
		{"graph key", iket.KVPages, nil, func(r *iket.Reproducer) { r.GraphKey++ }},
		{"eager", iket.KVPages, func(r *iket.Reproducer) { r.GraphKey = 0 }, func(r *iket.Reproducer) { r.Eager = true }},
		{"kernel name", iket.KVPages, nil, func(r *iket.Reproducer) { r.Kernels[1].Name = "serve_attention_splitk" }},
		{"module hash", iket.KVPages, nil, func(r *iket.Reproducer) { r.Kernels[0].ModuleHash = strings.Repeat("e5", 32) }},
		{"kernel order", iket.KVPages, nil, func(r *iket.Reproducer) { r.Kernels[0], r.Kernels[1] = r.Kernels[1], r.Kernels[0] }},
		{"weights hash", iket.KVPages, nil, func(r *iket.Reproducer) { r.WeightsHash = strings.Repeat("f6", 32) }},
		{"dtype", iket.KVPages, nil, func(r *iket.Reproducer) { r.DType = "bf16" }},
		{"settings", iket.KVPages, nil, func(r *iket.Reproducer) { r.Settings = json.RawMessage(`{"graphs":false,"chunk":512}`) }},
		{"version", iket.KVPages, nil, func(r *iket.Reproducer) { r.Version++ }},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			r := testReproducer(t, tt.source)
			if tt.base != nil {
				tt.base(r)
				seal(t, r)
			}
			recorded := r.InputHash
			tt.edit(r)
			sum, err := r.Digest()
			if tt.name == "version" {
				if !errors.Is(err, iket.ErrArtifactInvalid) {
					t.Fatalf("Digest after version change: %v, want ErrArtifactInvalid", err)
				}
				return
			}
			if err != nil {
				t.Fatalf("Digest: %v", err)
			}
			if sum == recorded {
				t.Fatalf("input hash unchanged by %s", tt.name)
			}
			if err := r.Validate(); !errors.Is(err, iket.ErrReproducerMismatch) {
				t.Fatalf("Validate with recorded hash: %v, want ErrReproducerMismatch", err)
			}
		})
	}
}

// TestReproducerHashIgnoresObservations checks that what was observed about
// the step, and the whitespace of its settings, do not enter the input hash.
func TestReproducerHashIgnoresObservations(t *testing.T) {
	edits := map[string]func(r *iket.Reproducer){
		"step id":   func(r *iket.Reproducer) { r.StepID++ },
		"step time": func(r *iket.Reproducer) { r.StepTimeNs *= 2 },
		"cause":     func(r *iket.Reproducer) { r.Cause = "host_stall" },
		"tracing":   func(r *iket.Reproducer) { r.Tracing = !r.Tracing },
		"settings whitespace": func(r *iket.Reproducer) {
			r.Settings = json.RawMessage("{\n  \"graphs\": true,\n  \"chunk\": 512\n}")
		},
	}
	for name, edit := range edits {
		r := testReproducer(t, iket.KVPages)
		edit(r)
		if err := r.Validate(); err != nil {
			t.Errorf("%s: Validate: %v", name, err)
		}
	}
}

// TestReproducerRefusesSeqLenEdit is the lane's hash-check control: one
// sequence length changed in a written artifact must be refused on the hash.
func TestReproducerRefusesSeqLenEdit(t *testing.T) {
	r := testReproducer(t, iket.KVPages)
	data := writeReproducerBundle(t, r, testKV)
	old := []byte(`"seq_len": 5`)
	if bytes.Count(data, old) != 1 {
		t.Fatalf("bundle holds %d copies of %s", bytes.Count(data, old), old)
	}
	data = bytes.Replace(data, old, []byte(`"seq_len": 6`), 1)
	b, err := iket.ReadBundle(bytes.NewReader(data))
	if err != nil {
		t.Fatalf("ReadBundle: %v", err)
	}
	if b.Manifest.Reproducer.Rows[1].SeqLen != 6 {
		t.Fatalf("edit did not apply: seq_len %d", b.Manifest.Reproducer.Rows[1].SeqLen)
	}
	if _, err := b.Reproducer(); !errors.Is(err, iket.ErrReproducerMismatch) {
		t.Fatalf("Reproducer after seq_len edit: %v, want ErrReproducerMismatch", err)
	}
}

// TestReproducerRefusesCorruptKV is the lane's KV-restore control: one byte
// of the copied KV pages changed must be refused on the KV hash.
func TestReproducerRefusesCorruptKV(t *testing.T) {
	r := testReproducer(t, iket.KVPages)
	kv := bytes.Clone(testKV)
	kv[len(kv)/2] ^= 1
	b, err := iket.ReadBundle(bytes.NewReader(writeReproducerBundle(t, r, kv)))
	if err != nil {
		t.Fatalf("ReadBundle: %v", err)
	}
	if _, err := b.Reproducer(); !errors.Is(err, iket.ErrReproducerMismatch) {
		t.Fatalf("Reproducer with corrupt kv: %v, want ErrReproducerMismatch", err)
	}
	// A prefill replay checks its rebuilt pages the same way.
	p := testReproducer(t, iket.KVPrefill)
	if err := p.CheckKV(kv); !errors.Is(err, iket.ErrReproducerMismatch) {
		t.Fatalf("CheckKV with corrupt kv: %v, want ErrReproducerMismatch", err)
	}
}

func TestReproducerInvalid(t *testing.T) {
	tests := []struct {
		name   string
		source string
		edit   func(r *iket.Reproducer)
	}{
		{"no rows", iket.KVPages, func(r *iket.Reproducer) { r.Rows = nil }},
		{"unknown kind", iket.KVPages, func(r *iket.Reproducer) { r.Rows[0].Kind = "spec" }},
		{"decode with two tokens", iket.KVPages, func(r *iket.Reproducer) { r.Rows[0].Tokens = []int32{1, 2}; r.Rows[0].SeqLen = 5 }},
		{"prompt without tokens", iket.KVPages, func(r *iket.Reproducer) { r.Rows[1].Tokens = nil }},
		{"negative pos", iket.KVPages, func(r *iket.Reproducer) { r.Rows[0].Pos = -1 }},
		{"short seq len", iket.KVPages, func(r *iket.Reproducer) { r.Rows[1].SeqLen = 4 }},
		{"unknown kv source", iket.KVPages, func(r *iket.Reproducer) { r.KVSource = "remote" }},
		{"pages without file", iket.KVPages, func(r *iket.Reproducer) { r.KVFile = "" }},
		{"pages file unsafe", iket.KVPages, func(r *iket.Reproducer) { r.KVFile = "../kv.bin" }},
		{"pages file is manifest", iket.KVPages, func(r *iket.Reproducer) { r.KVFile = "manifest.json" }},
		{"pages with prefix", iket.KVPages, func(r *iket.Reproducer) { r.Rows[0].Prefix = []int32{1, 2, 3} }},
		{"prefill with file", iket.KVPrefill, func(r *iket.Reproducer) { r.KVFile = "kv.bin" }},
		{"prefill short prefix", iket.KVPrefill, func(r *iket.Reproducer) { r.Rows[1].Prefix = r.Rows[1].Prefix[:1] }},
		{"bad kv hash", iket.KVPages, func(r *iket.Reproducer) { r.KVHash = "abc" }},
		{"eager with graph key", iket.KVPages, func(r *iket.Reproducer) { r.Eager = true }},
		{"no kernels", iket.KVPages, func(r *iket.Reproducer) { r.Kernels = nil }},
		{"unnamed kernel", iket.KVPages, func(r *iket.Reproducer) { r.Kernels[0].Name = "" }},
		{"bad module hash", iket.KVPages, func(r *iket.Reproducer) { r.Kernels[1].ModuleHash = strings.Repeat("zz", 32) }},
		{"bad weights hash", iket.KVPages, func(r *iket.Reproducer) { r.WeightsHash = "" }},
		{"no dtype", iket.KVPages, func(r *iket.Reproducer) { r.DType = "" }},
		{"bad settings", iket.KVPages, func(r *iket.Reproducer) { r.Settings = json.RawMessage(`{`) }},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			r := testReproducer(t, tt.source)
			tt.edit(r)
			if _, err := r.Digest(); !errors.Is(err, iket.ErrArtifactInvalid) {
				t.Errorf("Digest: %v, want ErrArtifactInvalid", err)
			}
		})
	}

	observed := map[string]func(r *iket.Reproducer){
		"negative step time": func(r *iket.Reproducer) { r.StepTimeNs = -1 },
		"invalid cause":      func(r *iket.Reproducer) { r.Cause = "\xff" },
		"short input hash":   func(r *iket.Reproducer) { r.InputHash = r.InputHash[:10] },
	}
	for name, edit := range observed {
		r := testReproducer(t, iket.KVPages)
		edit(r)
		if err := r.Validate(); !errors.Is(err, iket.ErrArtifactInvalid) {
			t.Errorf("%s: Validate: %v, want ErrArtifactInvalid", name, err)
		}
	}
}

func TestBundleReproducerMissing(t *testing.T) {
	var buf bytes.Buffer
	if err := iket.WriteBundle(&buf, iket.NewBundle(iket.Manifest{Reason: "tail"})); err != nil {
		t.Fatal(err)
	}
	b, err := iket.ReadBundle(&buf)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := b.Reproducer(); !errors.Is(err, iket.ErrArtifactInvalid) {
		t.Errorf("Reproducer without entry: %v, want ErrArtifactInvalid", err)
	}

	r := testReproducer(t, iket.KVPages)
	b, err = iket.ReadBundle(bytes.NewReader(writeReproducerBundle(t, r, testKV)))
	if err != nil {
		t.Fatal(err)
	}
	delete(b.Files, r.KVFile)
	if _, err := b.Reproducer(); !errors.Is(err, iket.ErrArtifactInvalid) {
		t.Errorf("Reproducer without kv file: %v, want ErrArtifactInvalid", err)
	}
}

func TestDecodeReproducerStrict(t *testing.T) {
	data, err := json.Marshal(testReproducer(t, iket.KVPages))
	if err != nil {
		t.Fatal(err)
	}
	for name, bad := range map[string][]byte{
		"unknown field": append(bytes.TrimSuffix(data, []byte("}")), []byte(`,"extra":1}`)...),
		"trailing data": append(bytes.Clone(data), []byte(` {}`)...),
		"not json":      []byte("reproducer"),
	} {
		if _, err := iket.DecodeReproducer(bad); !errors.Is(err, iket.ErrArtifactInvalid) {
			t.Errorf("%s: DecodeReproducer: %v, want ErrArtifactInvalid", name, err)
		}
	}
}

// FuzzDecodeReproducer checks that the decoder never panics, and that any
// reproducer it accepts survives an encode and decode unchanged in hash.
func FuzzDecodeReproducer(f *testing.F) {
	for _, source := range []string{iket.KVPages, iket.KVPrefill} {
		data, err := json.Marshal(testReproducer(f, source))
		if err != nil {
			f.Fatal(err)
		}
		f.Add(data)
	}
	f.Add([]byte(`{"version":1,"rows":[{"kind":"decode","tokens":[1],"seq_len":1}]}`))
	f.Add([]byte(`null`))
	f.Fuzz(func(t *testing.T, data []byte) {
		r, err := iket.DecodeReproducer(data)
		if err != nil {
			if !errors.Is(err, iket.ErrArtifactInvalid) && !errors.Is(err, iket.ErrReproducerMismatch) {
				t.Fatalf("DecodeReproducer: untyped error %v", err)
			}
			return
		}
		again, err := json.Marshal(r)
		if err != nil {
			t.Fatalf("Marshal accepted reproducer: %v", err)
		}
		r2, err := iket.DecodeReproducer(again)
		if err != nil {
			t.Fatalf("re-decode accepted reproducer: %v", err)
		}
		if r2.InputHash != r.InputHash {
			t.Fatalf("input hash %s after round trip, was %s", r2.InputHash, r.InputHash)
		}
	})
}
