package main

import (
	"encoding/binary"
	"math"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
)

func buildTestSentencePieceModelProto(pieces []struct {
	piece string
	score float32
	ptype uint64
}) []byte {
	var out []byte
	appendVarint := func(b []byte, v uint64) []byte {
		var buf [binary.MaxVarintLen64]byte
		n := binary.PutUvarint(buf[:], v)
		return append(b, buf[:n]...)
	}
	for _, p := range pieces {
		var entry []byte
		// field 1: piece (wire type 2)
		entry = appendVarint(entry, (1<<3)|2)
		entry = appendVarint(entry, uint64(len(p.piece)))
		entry = append(entry, []byte(p.piece)...)
		// field 2: score (wire type 5)
		entry = appendVarint(entry, (2<<3)|5)
		var fbuf [4]byte
		binary.LittleEndian.PutUint32(fbuf[:], math.Float32bits(p.score))
		entry = append(entry, fbuf[:]...)
		// field 3: type (wire type 0)
		entry = appendVarint(entry, (3<<3)|0)
		entry = appendVarint(entry, p.ptype)

		// ModelProto field 1: pieces (wire type 2)
		out = appendVarint(out, (1<<3)|2)
		out = appendVarint(out, uint64(len(entry)))
		out = append(out, entry...)
	}
	return out
}

func TestLoadSentencePieceTokenizerAndFallback(t *testing.T) {
	raw := buildTestSentencePieceModelProto([]struct {
		piece string
		score float32
		ptype uint64
	}{
		{"<unk>", 0, 2},
		{"<s>", 0, 3},
		{"</s>", 0, 3},
		{"\u2581", -100, 1},
		{"T", -101, 1},
		{"h", -102, 1},
		{"e", -103, 1},
		{"he", -1, 1},
		{"\u2581T", -1.5, 1},
		{"\u2581The", -2, 1},
		{"\u2581key", -3, 1},
		{"k", -104, 1},
		{"y", -105, 1},
		{"\u2581k", -4, 1},
		{"ey", -5, 1},
	})

	dir := t.TempDir()
	modelFile := filepath.Join(dir, "tokenizer.model")
	if err := os.WriteFile(modelFile, raw, 0o600); err != nil {
		t.Fatal(err)
	}

	// LoadHFTokenizer on missing tokenizer.json should automatically fall back to tokenizer.model.
	tok, err := LoadHFTokenizer(filepath.Join(dir, "tokenizer.json"))
	if err != nil {
		t.Fatalf("LoadHFTokenizer fallback failed: %v", err)
	}
	got, err := tok.Encode("The key")
	if err != nil {
		t.Fatalf("Encode failed: %v", err)
	}
	want := []int32{1, 9, 10} // <s>, ▁The, ▁key
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("Encode(\"The key\") = %v, want %v", got, want)
	}
	decoded, err := tok.Decode(got)
	if err != nil {
		t.Fatalf("Decode failed: %v", err)
	}
	if decoded != " The key" {
		t.Fatalf("Decode(%v) = %q, want %q", got, decoded, " The key")
	}

	gotControl, err := tok.Encode("<s>The key</s>")
	if err != nil {
		t.Fatalf("Encode control tokens failed: %v", err)
	}
	wantControl := []int32{1, 1, 9, 10, 2} // BOS + <s> + ▁The + ▁key + </s>
	if !reflect.DeepEqual(gotControl, wantControl) {
		t.Fatalf("Encode(%q) = %v, want %v", "<s>The key</s>", gotControl, wantControl)
	}
}

func TestSentencePieceVarintOverflowNoPanic(t *testing.T) {
	// Outer field 1 (wire type 2) with length varint near 2^64-1 (int(length) < 0 on 64-bit).
	outerOverflow := []byte{
		(1 << 3) | 2,
		0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x01,
		'a', 'b', 'c',
	}
	if _, err := parseSentencePieceModelProto(outerOverflow); err == nil {
		t.Fatal("expected error for outer length varint overflow, got nil")
	}

	// Valid outer length-delimited field wrapping an inner piece field 1 (wire type 2)
	// whose length varint is near 2^64-1.
	innerPayload := []byte{
		(1 << 3) | 2,
		0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x01,
		'x',
	}
	innerOverflow := append([]byte{(1 << 3) | 2, byte(len(innerPayload))}, innerPayload...)
	if _, err := parseSentencePieceModelProto(innerOverflow); err == nil {
		t.Fatal("expected error for inner piece length varint overflow, got nil")
	}
}

func findRealSentencePieceTokenizerModel() string {
	home, _ := os.UserHomeDir()
	patterns := []string{
		filepath.Join(home, ".cache/huggingface/hub/models--TinyLlama--TinyLlama-1.1B-Chat-v1.0/snapshots/*/tokenizer.model"),
		filepath.Join(home, ".cache/huggingface/hub/models--meta-llama--Llama-2-13b-hf/snapshots/*/tokenizer.model"),
		"/home/tmc/.cache/huggingface/hub/models--TinyLlama--TinyLlama-1.1B-Chat-v1.0/snapshots/*/tokenizer.model",
		"/home/tmc/.cache/huggingface/hub/models--meta-llama--Llama-2-13b-hf/snapshots/*/tokenizer.model",
	}
	for _, pat := range patterns {
		matches, _ := filepath.Glob(pat)
		for _, m := range matches {
			if st, err := os.Stat(m); err == nil && !st.IsDir() {
				return m
			}
		}
	}
	return ""
}

func TestSentencePieceKnownIDsRealModel(t *testing.T) {
	modelPath := findRealSentencePieceTokenizerModel()
	if modelPath == "" {
		t.Skip("no cached TinyLlama/Llama-2 SentencePiece tokenizer.model found on disk")
	}
	tok, err := LoadSentencePieceTokenizer(modelPath)
	if err != nil {
		t.Fatalf("LoadSentencePieceTokenizer(%s): %v", modelPath, err)
	}
	if tok.VocabSize() != 32000 {
		t.Fatalf("VocabSize() = %d, want 32000", tok.VocabSize())
	}

	cases := []struct {
		prompt string
		want   []int32
	}{
		{prompt: "Hello world", want: []int32{1, 15043, 3186}},
		{prompt: "The key", want: []int32{1, 450, 1820}},
		{prompt: "<s>hi</s>", want: []int32{1, 1, 7251, 2}},
	}
	for _, tc := range cases {
		got, err := tok.Encode(tc.prompt)
		if err != nil {
			t.Fatalf("Encode(%q): %v", tc.prompt, err)
		}
		if !reflect.DeepEqual(got, tc.want) {
			t.Fatalf("Encode(%q) = %v, want %v", tc.prompt, got, tc.want)
		}
	}
}

// TestBPETies checks that of several equal merges BPE applies the
// leftmost first, for merge ranks and SentencePiece scores alike.
func TestBPETies(t *testing.T) {
	tests := []struct {
		name string
		tok  *BpeTokenizer
		want []string
	}{
		{"rank", &BpeTokenizer{merges: map[string]int{"x x": 0}}, []string{"▁", "xx", "x"}},
		{"score", &BpeTokenizer{merges: map[string]int{}, scores: map[string]float32{"xx": -1}}, []string{"▁", "xx", "x"}},
		{"rank chain", &BpeTokenizer{merges: map[string]int{"x x": 0, "xx x": 1}}, []string{"▁", "xx", "xxx"}},
		{"score chain", &BpeTokenizer{merges: map[string]int{}, scores: map[string]float32{"xx": -1, "xxx": -2}}, []string{"▁", "xx", "xxx"}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			w := "▁xxx"
			if strings.HasSuffix(tt.name, "chain") {
				w = "▁xxxxx"
			}
			if got := tt.tok.bpe(w); !reflect.DeepEqual(got, tt.want) {
				t.Errorf("bpe(%q) = %q, want %q", w, got, tt.want)
			}
		})
	}
}
