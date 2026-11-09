package main

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

// The hf_*.json files in testdata/tokenizer come from Hugging Face
// tokenizers, not from this package. gen.py documents its inputs: the
// cases in cases.json and the Llama 3.2 1B and Llama 3 8B tokenizer.json
// files whose SHA-256 sums hf_ids.json records.
//
//go:generate sh -c "cd testdata/tokenizer && python gen.py $LLAMA32_1B_TOKENIZER_JSON $LLAMA3_8B_TOKENIZER_JSON"

type tokenizerCase struct {
	Name string `json:"name"`
	Text string `json:"text"`
}

func readTokenizerCases(t *testing.T) map[string]string {
	t.Helper()
	var cases []tokenizerCase
	readJSON(t, "testdata/tokenizer/cases.json", &cases)
	m := make(map[string]string, len(cases))
	for _, c := range cases {
		m[c.Name] = c.Text
	}
	return m
}

func readJSON(t *testing.T, name string, v any) {
	t.Helper()
	data, err := os.ReadFile(name)
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(data, v); err != nil {
		t.Fatalf("%s: %v", name, err)
	}
}

// tokenizerRequired reports whether a test must fail, not skip, when the
// Hugging Face cache lacks a tokenizer file it checks.
func tokenizerRequired() bool { return os.Getenv("LLAMA_INFER_TOKENIZER_REQUIRED") == "1" }

// skipMissing skips t, or fails it when LLAMA_INFER_TOKENIZER_REQUIRED=1.
func skipMissing(t *testing.T, format string, args ...any) {
	t.Helper()
	if tokenizerRequired() {
		t.Fatalf(format+" (LLAMA_INFER_TOKENIZER_REQUIRED=1)", args...)
	}
	t.Skipf(format, args...)
}

// findTokenizerFile returns a file named name in a Hugging Face cache
// snapshot whose SHA-256 sum is sum, or "".
func findTokenizerFile(name, sum string) string {
	home, _ := os.UserHomeDir()
	hub := filepath.Join(home, ".cache/huggingface/hub")
	if dir := os.Getenv("HF_HUB_CACHE"); dir != "" {
		hub = dir
	}
	matches, _ := filepath.Glob(filepath.Join(hub, "models--*/snapshots/*", name))
	for _, m := range matches {
		data, err := os.ReadFile(m)
		if err != nil {
			continue
		}
		h := sha256.Sum256(data)
		if hex.EncodeToString(h[:]) == sum {
			return m
		}
	}
	return ""
}

// TestLlama3EncodeHF checks Encode against the token IDs Hugging Face
// tokenizers produces without special tokens, and Decode of those IDs
// against the text. Callers add BOS; hf_ids.json
// was produced only after checking that Hugging Face's encoding with
// special tokens is BOS followed by these IDs.
func TestLlama3EncodeHF(t *testing.T) {
	texts := readTokenizerCases(t)
	var file struct {
		Tokenizers map[string]struct {
			SHA256 string `json:"sha256"`
		}
		Cases []struct {
			Name string             `json:"name"`
			IDs  map[string][]int32 `json:"ids"`
		}
	}
	readJSON(t, "testdata/tokenizer/hf_ids.json", &file)
	if len(file.Cases) != len(texts) {
		t.Fatalf("hf_ids.json has %d cases, cases.json %d", len(file.Cases), len(texts))
	}
	for name, src := range file.Tokenizers {
		t.Run(name, func(t *testing.T) {
			path := findTokenizerFile("tokenizer.json", src.SHA256)
			if path == "" {
				skipMissing(t, "no tokenizer.json with SHA-256 %s in the Hugging Face cache", src.SHA256)
			}
			tok, err := LoadHFTokenizer(path)
			if err != nil {
				t.Fatal(err)
			}
			for _, c := range file.Cases {
				text, ok := texts[c.Name]
				if !ok {
					t.Fatalf("case %s not in cases.json", c.Name)
				}
				want := c.IDs[name]
				got, err := tok.Encode(text)
				if err != nil {
					t.Errorf("%s: Encode: %v", c.Name, err)
					continue
				}
				if !slices.Equal(got, want) && !(len(got) == 0 && len(want) == 0) {
					t.Errorf("%s: Encode(%.40q) = %v, want %v", c.Name, text, got, want)
				}
				// gen.py checked that Hugging Face decodes want to text.
				if dec, err := tok.Decode(want); err != nil || dec != text {
					t.Errorf("%s: Decode = %.40q, %v, want %.40q", c.Name, dec, err, text)
				}
			}
		})
	}
}

// sentencePiecePinFiles are the SHA-256 sums of the TinyLlama-1.1B-Chat-v1.0
// files that sentencepiece_pin.json was recorded from.
var sentencePiecePinFiles = map[string]string{
	"tokenizer.json":  "bcd04f0eadf90287bd26e1a183ac487d8a141b09b06aecb7725bbdd343640f2e",
	"tokenizer.model": "9e556afd44213b6bd1be2b850ebbbd98f5481437a8021afaf58ee7fb1818d347",
}

// TestSentencePiecePinned pins the SentencePiece encodings of the
// fixture cases, for the TinyLlama tokenizer.json and tokenizer.model.
// sentencepiece_pin.json was recorded from this package at 5fbdbe545,
// before byte-level pre-tokenization. It is not a reference: it shows
// that the SentencePiece path did not change.
func TestSentencePiecePinned(t *testing.T) {
	texts := readTokenizerCases(t)
	var pin map[string]map[string][]int32
	readJSON(t, "testdata/tokenizer/sentencepiece_pin.json", &pin)
	if len(pin) != len(sentencePiecePinFiles) {
		t.Fatalf("pin has %d files, want %d", len(pin), len(sentencePiecePinFiles))
	}
	for file, want := range pin {
		t.Run(file, func(t *testing.T) {
			sum, ok := sentencePiecePinFiles[file]
			if !ok {
				t.Fatalf("no SHA-256 for %s", file)
			}
			path := findTokenizerFile(file, sum)
			if path == "" {
				skipMissing(t, "no %s with SHA-256 %s in the Hugging Face cache", file, sum)
			}
			tok, err := LoadHFTokenizer(path)
			if err != nil {
				t.Fatal(err)
			}
			if tok.hf != nil {
				t.Fatal("SentencePiece tokenizer loaded as byte-level")
			}
			if len(want) != len(texts) {
				t.Fatalf("pin has %d cases, cases.json %d", len(want), len(texts))
			}
			for name, ids := range want {
				got, err := tok.Encode(texts[name])
				if err != nil || !slices.Equal(got, ids) {
					t.Errorf("%s: Encode = %v, %v, want %v", name, got, err, ids)
				}
			}
		})
	}
}

// TestSentencePieceJSONPinned pins the SentencePiece path of an HF
// tokenizer.json without a cached model. The expected IDs were recorded
// from this package at 5fbdbe545; among them, strings.Fields drops the
// newline and the doubled space.
func TestSentencePieceJSONPinned(t *testing.T) {
	const tokJSON = `{
	"normalizer": {"type": "Sequence", "normalizers": [{"type": "Prepend", "prepend": "▁"}, {"type": "Replace", "pattern": {"String": " "}, "content": "▁"}]},
	"pre_tokenizer": null,
	"model": {
		"vocab": {"<unk>": 0, "<s>": 1, "</s>": 2, "▁": 3, "T": 4, "h": 5, "e": 6, "▁T": 7, "▁The": 8, "he": 9, "k": 10, "y": 11, "▁k": 12, "ey": 13, "▁key": 14, "<0x0A>": 15, "x": 16},
		"merges": ["h e", "▁ T", "▁T he", "e y", "▁ k", "▁k ey"]
	},
	"added_tokens": [{"id": 0, "content": "<unk>"}, {"id": 1, "content": "<s>"}, {"id": 2, "content": "</s>"}]
}`
	path := filepath.Join(t.TempDir(), "tokenizer.json")
	if err := os.WriteFile(path, []byte(tokJSON), 0o600); err != nil {
		t.Fatal(err)
	}
	tok, err := LoadHFTokenizer(path)
	if err != nil {
		t.Fatal(err)
	}
	tests := []struct {
		text string
		want []int32
	}{
		{"The key", []int32{1, 8, 14}},
		{"The  key\nThe", []int32{1, 8, 14, 8}},
		{" The", []int32{1, 8}},
		{"", []int32{1}},
		{"Thx</s>", []int32{1, 7, 5, 16, 2}},
		{"é", []int32{1, 3, 195, 169}},
	}
	for _, tt := range tests {
		got, err := tok.Encode(tt.text)
		if err != nil || !slices.Equal(got, tt.want) {
			t.Errorf("Encode(%q) = %#v, %v, want %v", tt.text, got, err, tt.want)
		}
	}
}

// TestByteLevelDecodeEachToken checks that decoding a byte-level
// tokenizer's tokens one at a time returns their raw bytes, not U+FFFD:
// stopFilter can complete a split rune only from the bytes.
func TestByteLevelDecodeEachToken(t *testing.T) {
	tok, err := LoadHFTokenizer("../../hf/hftokenizer/testdata/llama.json")
	if err != nil {
		t.Fatal(err)
	}
	if tok.hf == nil {
		t.Fatal("byte-level tokenizer not loaded with hftokenizer")
	}
	const text = "aé😀中 <tag>€"
	ids, err := tok.Encode(text)
	if err != nil {
		t.Fatal(err)
	}
	var each string
	for _, id := range ids {
		s, err := tok.Decode([]int32{id})
		if err != nil {
			t.Fatal(err)
		}
		each += s
	}
	all, err := tok.Decode(ids)
	if err != nil || all != text || each != text {
		t.Fatalf("Decode = %q, %v; one at a time %q; want %q", all, err, each, text)
	}
	if got, _ := tok.Decode([]int32{-1}); got != "<unk:-1>" {
		t.Fatalf("Decode(-1) = %q, want <unk:-1>", got)
	}
}

// TestLoadModelTokenizer checks the tokenizer the engines load from a model
// directory: the byte tokenizer only when it has no tokenizer file, and an
// error, not a silent fallback, for a file that does not load.
func TestLoadModelTokenizer(t *testing.T) {
	fixture, err := os.ReadFile("../../hf/hftokenizer/testdata/qwen.json")
	if err != nil {
		t.Fatal(err)
	}
	var digits map[string]any
	if err := json.Unmarshal(fixture, &digits); err != nil {
		t.Fatal(err)
	}
	// SmolLM's pre-tokenizer, which hftokenizer does not support.
	digits["pre_tokenizer"] = map[string]any{"type": "Sequence", "pretokenizers": []any{
		map[string]any{"type": "Digits", "individual_digits": true},
		map[string]any{"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true},
	}}
	unsupported, err := json.Marshal(digits)
	if err != nil {
		t.Fatal(err)
	}
	tests := []struct {
		name    string
		file    []byte // tokenizer.json, or nil for none
		wantErr bool
		wantHF  bool
	}{
		{"no tokenizer", nil, false, false},
		{"byte-level with NFC", fixture, false, true},
		{"unsupported pre-tokenizer", unsupported, true, false},
		{"invalid JSON", []byte("{"), true, false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			dir := t.TempDir()
			if tt.file != nil {
				if err := os.WriteFile(filepath.Join(dir, "tokenizer.json"), tt.file, 0o600); err != nil {
					t.Fatal(err)
				}
			}
			tok, err := loadModelTokenizer(dir)
			if (err != nil) != tt.wantErr {
				t.Fatalf("loadModelTokenizer: %v, want error %v", err, tt.wantErr)
			}
			if err != nil {
				return
			}
			if (tok.hf != nil) != tt.wantHF {
				t.Fatalf("byte-level = %v, want %v", tok.hf != nil, tt.wantHF)
			}
			if !tt.wantHF && tok.VocabSize() != 256 {
				t.Fatalf("VocabSize = %d, want the byte tokenizer's 256", tok.VocabSize())
			}
		})
	}
}

// BenchmarkLlama3EncodeRun encodes long runs that Llama 3 pre-tokenizes
// into one piece each. BPE on such a piece must not be quadratic.
func BenchmarkLlama3EncodeRun(b *testing.B) {
	path := findTokenizerFile("tokenizer.json", "6b9e4e7fb171f92fd137b777cc2714bf87d11576700a1dcd7a399e7bbe39537b")
	if path == "" {
		b.Skip("no Llama 3.2 1B tokenizer.json in the Hugging Face cache")
	}
	tok, err := LoadHFTokenizer(path)
	if err != nil {
		b.Fatal(err)
	}
	for _, tt := range []struct{ name, text string }{
		{"x", strings.Repeat("x", 20000)},
		{"space", strings.Repeat(" ", 20000)},
		{"ab", strings.Repeat("ab", 10000)},
	} {
		b.Run(tt.name, func(b *testing.B) {
			b.SetBytes(int64(len(tt.text)))
			for b.Loop() {
				if _, err := tok.Encode(tt.text); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

// BenchmarkSentencePieceEncodeRun is BenchmarkLlama3EncodeRun for the
// TinyLlama SentencePiece tokenizer.model.
func BenchmarkSentencePieceEncodeRun(b *testing.B) {
	path := findTokenizerFile("tokenizer.model", sentencePiecePinFiles["tokenizer.model"])
	if path == "" {
		b.Skip("no TinyLlama tokenizer.model in the Hugging Face cache")
	}
	tok, err := LoadHFTokenizer(path)
	if err != nil {
		b.Fatal(err)
	}
	for _, tt := range []struct{ name, text string }{
		{"x", strings.Repeat("x", 20000)},
		{"ab", strings.Repeat("ab", 10000)},
	} {
		b.Run(tt.name, func(b *testing.B) {
			b.SetBytes(int64(len(tt.text)))
			for b.Loop() {
				if _, err := tok.Encode(tt.text); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}
