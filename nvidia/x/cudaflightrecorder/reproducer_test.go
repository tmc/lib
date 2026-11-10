package cudaflightrecorder_test

import (
	"bytes"
	"encoding/json"
	"errors"
	"reflect"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/cudaflightrecorder"
)

var testKV = []byte("kv pages for seq 7 and 9")

func testReproducer(t testing.TB, source string) *cudaflightrecorder.Reproducer {
	t.Helper()
	r := &cudaflightrecorder.Reproducer{
		Version: cudaflightrecorder.ReproducerVersion,
		StepID:  42,
		Rows: []cudaflightrecorder.ReproducerRow{
			{Kind: cudaflightrecorder.RowDecode, Seq: 7, Pos: 3, SeqLen: 4, Tokens: []int32{11}, Output: true},
			{Kind: cudaflightrecorder.RowPrompt, Seq: 9, Pos: 2, SeqLen: 5, Tokens: []int32{21, 22, 23}},
		},
		KVSource:    source,
		KVHash:      cudaflightrecorder.KVDigest(testKV),
		GraphKey:    0x5eed,
		Kernels:     []cudaflightrecorder.ReproducerKernel{{Name: "serve_rmsnorm", ModuleHash: strings.Repeat("a1", 32)}, {Name: "serve_attention", ModuleHash: strings.Repeat("b2", 32)}},
		WeightsHash: strings.Repeat("c3", 32),
		DType:       "fp8",
		Settings:    json.RawMessage(`{"graphs":true,"chunk":512}`),
		StepTimeNs:  2_500_000,
		Cause:       "lazy_capture",
		Tracing:     true,
	}
	switch source {
	case cudaflightrecorder.KVPages:
		r.KVFile = "reproducer/kv.bin"
	case cudaflightrecorder.KVPrefill:
		r.Rows[0].Prefix = []int32{1, 2, 3}
		r.Rows[1].Prefix = []int32{4, 5}
	}
	seal(t, r)
	return r
}

func seal(t testing.TB, r *cudaflightrecorder.Reproducer) {
	t.Helper()
	sum, err := r.Digest()
	if err != nil {
		t.Fatalf("Digest: %v", err)
	}
	r.InputHash = sum
}

func writeReproducerBundle(t *testing.T, r *cudaflightrecorder.Reproducer, kv []byte) []byte {
	t.Helper()
	b := cudaflightrecorder.NewBundle(cudaflightrecorder.Manifest{
		Timestamp:  time.Unix(1700000000, 0).UTC(),
		Reason:     "tail",
		Reproducer: r,
	})
	if r.KVFile != "" {
		b.Files[r.KVFile] = kv
	}
	var buf bytes.Buffer
	if err := cudaflightrecorder.WriteBundle(&buf, b); err != nil {
		t.Fatalf("WriteBundle: %v", err)
	}
	return buf.Bytes()
}

func TestReproducerBundleRoundTrip(t *testing.T) {
	for _, source := range []string{cudaflightrecorder.KVPages, cudaflightrecorder.KVPrefill} {
		t.Run(source, func(t *testing.T) {
			want := testReproducer(t, source)
			b, err := cudaflightrecorder.ReadBundle(bytes.NewReader(writeReproducerBundle(t, want, testKV)))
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
	want := testReproducer(t, cudaflightrecorder.KVPages)
	data, err := json.Marshal(want)
	if err != nil {
		t.Fatal(err)
	}
	got, err := cudaflightrecorder.DecodeReproducer(data)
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
		base   func(r *cudaflightrecorder.Reproducer) // applied before sealing
		edit   func(r *cudaflightrecorder.Reproducer)
	}{
		{"row kind", cudaflightrecorder.KVPages, nil, func(r *cudaflightrecorder.Reproducer) { r.Rows[0].Kind = cudaflightrecorder.RowPrompt }},
		{"row seq", cudaflightrecorder.KVPages, nil, func(r *cudaflightrecorder.Reproducer) { r.Rows[0].Seq++ }},
		{"row pos", cudaflightrecorder.KVPages, nil, func(r *cudaflightrecorder.Reproducer) { r.Rows[1].Pos-- }},
		{"seq len", cudaflightrecorder.KVPages, nil, func(r *cudaflightrecorder.Reproducer) { r.Rows[0].SeqLen++ }},
		{"token id", cudaflightrecorder.KVPages, nil, func(r *cudaflightrecorder.Reproducer) { r.Rows[1].Tokens[2]++ }},
		{"token count", cudaflightrecorder.KVPages, nil, func(r *cudaflightrecorder.Reproducer) { r.Rows[1].Tokens = r.Rows[1].Tokens[:2] }},
		{"row order", cudaflightrecorder.KVPages, nil, func(r *cudaflightrecorder.Reproducer) { r.Rows[0], r.Rows[1] = r.Rows[1], r.Rows[0] }},
		{"row output", cudaflightrecorder.KVPages, nil, func(r *cudaflightrecorder.Reproducer) { r.Rows[1].Output = !r.Rows[1].Output }},
		{"prefix token", cudaflightrecorder.KVPrefill, nil, func(r *cudaflightrecorder.Reproducer) { r.Rows[0].Prefix[1]++ }},
		{"kv hash", cudaflightrecorder.KVPages, nil, func(r *cudaflightrecorder.Reproducer) { r.KVHash = strings.Repeat("d4", 32) }},
		{"graph key", cudaflightrecorder.KVPages, nil, func(r *cudaflightrecorder.Reproducer) { r.GraphKey++ }},
		{"eager", cudaflightrecorder.KVPages, func(r *cudaflightrecorder.Reproducer) { r.GraphKey = 0 }, func(r *cudaflightrecorder.Reproducer) { r.Eager = true }},
		{"kernel name", cudaflightrecorder.KVPages, nil, func(r *cudaflightrecorder.Reproducer) { r.Kernels[1].Name = "serve_attention_splitk" }},
		{"module hash", cudaflightrecorder.KVPages, nil, func(r *cudaflightrecorder.Reproducer) { r.Kernels[0].ModuleHash = strings.Repeat("e5", 32) }},
		{"kernel order", cudaflightrecorder.KVPages, nil, func(r *cudaflightrecorder.Reproducer) { r.Kernels[0], r.Kernels[1] = r.Kernels[1], r.Kernels[0] }},
		{"weights hash", cudaflightrecorder.KVPages, nil, func(r *cudaflightrecorder.Reproducer) { r.WeightsHash = strings.Repeat("f6", 32) }},
		{"dtype", cudaflightrecorder.KVPages, nil, func(r *cudaflightrecorder.Reproducer) { r.DType = "bf16" }},
		{"settings", cudaflightrecorder.KVPages, nil, func(r *cudaflightrecorder.Reproducer) { r.Settings = json.RawMessage(`{"graphs":false,"chunk":512}`) }},
		{"version", cudaflightrecorder.KVPages, nil, func(r *cudaflightrecorder.Reproducer) { r.Version++ }},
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
				if !errors.Is(err, cudaflightrecorder.ErrArtifactInvalid) {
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
			if err := r.Validate(); !errors.Is(err, cudaflightrecorder.ErrReproducerMismatch) {
				t.Fatalf("Validate with recorded hash: %v, want ErrReproducerMismatch", err)
			}
		})
	}
}

// TestReproducerHashIgnoresObservations checks that what was observed about
// the step, and the whitespace of its settings, do not enter the input hash.
func TestReproducerHashIgnoresObservations(t *testing.T) {
	edits := map[string]func(r *cudaflightrecorder.Reproducer){
		"step id":   func(r *cudaflightrecorder.Reproducer) { r.StepID++ },
		"step time": func(r *cudaflightrecorder.Reproducer) { r.StepTimeNs *= 2 },
		"cause":     func(r *cudaflightrecorder.Reproducer) { r.Cause = "host_stall" },
		"tracing":   func(r *cudaflightrecorder.Reproducer) { r.Tracing = !r.Tracing },
		"settings whitespace": func(r *cudaflightrecorder.Reproducer) {
			r.Settings = json.RawMessage("{\n  \"graphs\": true,\n  \"chunk\": 512\n}")
		},
	}
	for name, edit := range edits {
		r := testReproducer(t, cudaflightrecorder.KVPages)
		edit(r)
		if err := r.Validate(); err != nil {
			t.Errorf("%s: Validate: %v", name, err)
		}
	}
}

// TestReproducerRefusesSeqLenEdit is the lane's hash-check control: one
// sequence length changed in a written artifact must be refused on the hash.
func TestReproducerRefusesSeqLenEdit(t *testing.T) {
	r := testReproducer(t, cudaflightrecorder.KVPages)
	data := writeReproducerBundle(t, r, testKV)
	old := []byte(`"seq_len": 5`)
	if bytes.Count(data, old) != 1 {
		t.Fatalf("bundle holds %d copies of %s", bytes.Count(data, old), old)
	}
	data = bytes.Replace(data, old, []byte(`"seq_len": 6`), 1)
	b, err := cudaflightrecorder.ReadBundle(bytes.NewReader(data))
	if err != nil {
		t.Fatalf("ReadBundle: %v", err)
	}
	if b.Manifest.Reproducer.Rows[1].SeqLen != 6 {
		t.Fatalf("edit did not apply: seq_len %d", b.Manifest.Reproducer.Rows[1].SeqLen)
	}
	if _, err := b.Reproducer(); !errors.Is(err, cudaflightrecorder.ErrReproducerMismatch) {
		t.Fatalf("Reproducer after seq_len edit: %v, want ErrReproducerMismatch", err)
	}
}

// TestReproducerRefusesCorruptKV is the lane's KV-restore control: one byte
// of the copied KV pages changed must be refused on the KV hash.
func TestReproducerRefusesCorruptKV(t *testing.T) {
	r := testReproducer(t, cudaflightrecorder.KVPages)
	kv := bytes.Clone(testKV)
	kv[len(kv)/2] ^= 1
	b, err := cudaflightrecorder.ReadBundle(bytes.NewReader(writeReproducerBundle(t, r, kv)))
	if err != nil {
		t.Fatalf("ReadBundle: %v", err)
	}
	if _, err := b.Reproducer(); !errors.Is(err, cudaflightrecorder.ErrReproducerMismatch) {
		t.Fatalf("Reproducer with corrupt kv: %v, want ErrReproducerMismatch", err)
	}
	// A prefill replay checks its rebuilt pages the same way.
	p := testReproducer(t, cudaflightrecorder.KVPrefill)
	if err := p.CheckKV(kv); !errors.Is(err, cudaflightrecorder.ErrReproducerMismatch) {
		t.Fatalf("CheckKV with corrupt kv: %v, want ErrReproducerMismatch", err)
	}
}

func TestReproducerInvalid(t *testing.T) {
	tests := []struct {
		name   string
		source string
		edit   func(r *cudaflightrecorder.Reproducer)
	}{
		{"no rows", cudaflightrecorder.KVPages, func(r *cudaflightrecorder.Reproducer) { r.Rows = nil }},
		{"unknown kind", cudaflightrecorder.KVPages, func(r *cudaflightrecorder.Reproducer) { r.Rows[0].Kind = "spec" }},
		{"decode with two tokens", cudaflightrecorder.KVPages, func(r *cudaflightrecorder.Reproducer) { r.Rows[0].Tokens = []int32{1, 2}; r.Rows[0].SeqLen = 5 }},
		{"prompt without tokens", cudaflightrecorder.KVPages, func(r *cudaflightrecorder.Reproducer) { r.Rows[1].Tokens = nil }},
		{"negative pos", cudaflightrecorder.KVPages, func(r *cudaflightrecorder.Reproducer) { r.Rows[0].Pos = -1 }},
		{"short seq len", cudaflightrecorder.KVPages, func(r *cudaflightrecorder.Reproducer) { r.Rows[1].SeqLen = 4 }},
		{"unknown kv source", cudaflightrecorder.KVPages, func(r *cudaflightrecorder.Reproducer) { r.KVSource = "remote" }},
		{"pages without file", cudaflightrecorder.KVPages, func(r *cudaflightrecorder.Reproducer) { r.KVFile = "" }},
		{"pages file unsafe", cudaflightrecorder.KVPages, func(r *cudaflightrecorder.Reproducer) { r.KVFile = "../kv.bin" }},
		{"pages file is manifest", cudaflightrecorder.KVPages, func(r *cudaflightrecorder.Reproducer) { r.KVFile = "manifest.json" }},
		{"pages with prefix", cudaflightrecorder.KVPages, func(r *cudaflightrecorder.Reproducer) { r.Rows[0].Prefix = []int32{1, 2, 3} }},
		{"prefill with file", cudaflightrecorder.KVPrefill, func(r *cudaflightrecorder.Reproducer) { r.KVFile = "kv.bin" }},
		{"prefill short prefix", cudaflightrecorder.KVPrefill, func(r *cudaflightrecorder.Reproducer) { r.Rows[1].Prefix = r.Rows[1].Prefix[:1] }},
		{"bad kv hash", cudaflightrecorder.KVPages, func(r *cudaflightrecorder.Reproducer) { r.KVHash = "abc" }},
		{"eager with graph key", cudaflightrecorder.KVPages, func(r *cudaflightrecorder.Reproducer) { r.Eager = true }},
		{"no kernels", cudaflightrecorder.KVPages, func(r *cudaflightrecorder.Reproducer) { r.Kernels = nil }},
		{"unnamed kernel", cudaflightrecorder.KVPages, func(r *cudaflightrecorder.Reproducer) { r.Kernels[0].Name = "" }},
		{"bad module hash", cudaflightrecorder.KVPages, func(r *cudaflightrecorder.Reproducer) { r.Kernels[1].ModuleHash = strings.Repeat("zz", 32) }},
		{"bad weights hash", cudaflightrecorder.KVPages, func(r *cudaflightrecorder.Reproducer) { r.WeightsHash = "" }},
		{"no dtype", cudaflightrecorder.KVPages, func(r *cudaflightrecorder.Reproducer) { r.DType = "" }},
		{"bad settings", cudaflightrecorder.KVPages, func(r *cudaflightrecorder.Reproducer) { r.Settings = json.RawMessage(`{`) }},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			r := testReproducer(t, tt.source)
			tt.edit(r)
			if _, err := r.Digest(); !errors.Is(err, cudaflightrecorder.ErrArtifactInvalid) {
				t.Errorf("Digest: %v, want ErrArtifactInvalid", err)
			}
		})
	}

	observed := map[string]func(r *cudaflightrecorder.Reproducer){
		"negative step time": func(r *cudaflightrecorder.Reproducer) { r.StepTimeNs = -1 },
		"invalid cause":      func(r *cudaflightrecorder.Reproducer) { r.Cause = "\xff" },
		"short input hash":   func(r *cudaflightrecorder.Reproducer) { r.InputHash = r.InputHash[:10] },
	}
	for name, edit := range observed {
		r := testReproducer(t, cudaflightrecorder.KVPages)
		edit(r)
		if err := r.Validate(); !errors.Is(err, cudaflightrecorder.ErrArtifactInvalid) {
			t.Errorf("%s: Validate: %v, want ErrArtifactInvalid", name, err)
		}
	}
}

func TestBundleReproducerMissing(t *testing.T) {
	var buf bytes.Buffer
	if err := cudaflightrecorder.WriteBundle(&buf, cudaflightrecorder.NewBundle(cudaflightrecorder.Manifest{Reason: "tail"})); err != nil {
		t.Fatal(err)
	}
	b, err := cudaflightrecorder.ReadBundle(&buf)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := b.Reproducer(); !errors.Is(err, cudaflightrecorder.ErrArtifactInvalid) {
		t.Errorf("Reproducer without entry: %v, want ErrArtifactInvalid", err)
	}

	r := testReproducer(t, cudaflightrecorder.KVPages)
	b, err = cudaflightrecorder.ReadBundle(bytes.NewReader(writeReproducerBundle(t, r, testKV)))
	if err != nil {
		t.Fatal(err)
	}
	delete(b.Files, r.KVFile)
	if _, err := b.Reproducer(); !errors.Is(err, cudaflightrecorder.ErrArtifactInvalid) {
		t.Errorf("Reproducer without kv file: %v, want ErrArtifactInvalid", err)
	}
}

func TestDecodeReproducerStrict(t *testing.T) {
	data, err := json.Marshal(testReproducer(t, cudaflightrecorder.KVPages))
	if err != nil {
		t.Fatal(err)
	}
	for name, bad := range map[string][]byte{
		"unknown field": append(bytes.TrimSuffix(data, []byte("}")), []byte(`,"extra":1}`)...),
		"trailing data": append(bytes.Clone(data), []byte(` {}`)...),
		"not json":      []byte("reproducer"),
	} {
		if _, err := cudaflightrecorder.DecodeReproducer(bad); !errors.Is(err, cudaflightrecorder.ErrArtifactInvalid) {
			t.Errorf("%s: DecodeReproducer: %v, want ErrArtifactInvalid", name, err)
		}
	}
}

// FuzzDecodeReproducer checks that the decoder never panics, and that any
// reproducer it accepts survives an encode and decode unchanged in hash.
func FuzzDecodeReproducer(f *testing.F) {
	for _, source := range []string{cudaflightrecorder.KVPages, cudaflightrecorder.KVPrefill} {
		data, err := json.Marshal(testReproducer(f, source))
		if err != nil {
			f.Fatal(err)
		}
		f.Add(data)
	}
	f.Add([]byte(`{"version":1,"rows":[{"kind":"decode","tokens":[1],"seq_len":1}]}`))
	f.Add([]byte(`null`))
	f.Fuzz(func(t *testing.T, data []byte) {
		r, err := cudaflightrecorder.DecodeReproducer(data)
		if err != nil {
			if !errors.Is(err, cudaflightrecorder.ErrArtifactInvalid) && !errors.Is(err, cudaflightrecorder.ErrReproducerMismatch) {
				t.Fatalf("DecodeReproducer: untyped error %v", err)
			}
			return
		}
		again, err := json.Marshal(r)
		if err != nil {
			t.Fatalf("Marshal accepted reproducer: %v", err)
		}
		r2, err := cudaflightrecorder.DecodeReproducer(again)
		if err != nil {
			t.Fatalf("re-decode accepted reproducer: %v", err)
		}
		if r2.InputHash != r.InputHash {
			t.Fatalf("input hash %s after round trip, was %s", r2.InputHash, r.InputHash)
		}
	})
}
