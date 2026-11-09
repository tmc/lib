package main

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"os"
	"path/filepath"
	"slices"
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

// TestByteLevelPreTokenizeHF checks the Llama 3 pre-tokenizer, built from
// the pre_tokenizer that tokenizer.json holds, against the pieces Hugging
// Face's pre_tokenize_str returns. Besides the fixture cases, the file
// holds every string of up to four runes over an alphabet of spaces,
// newlines, carriage returns, no-break spaces, letters, digits, a period
// and an apostrophe: the inputs on which the hand-written \s+(?!\S) can
// differ from the real one.
func TestByteLevelPreTokenizeHF(t *testing.T) {
	var file struct {
		PreTokenizer json.RawMessage `json:"pre_tokenizer"`
		Cases        [][2]json.RawMessage
	}
	readJSON(t, "testdata/tokenizer/hf_pretokenize.json", &file)
	bl, err := parseByteLevel(file.PreTokenizer)
	if err != nil || bl == nil {
		t.Fatalf("parseByteLevel = %v, %v", bl, err)
	}
	if len(file.Cases) < 7000 {
		t.Fatalf("%d cases, want at least 7000", len(file.Cases))
	}
	failed := 0
	for _, c := range file.Cases {
		var text string
		var want []string
		if err := json.Unmarshal(c[0], &text); err != nil {
			t.Fatal(err)
		}
		if err := json.Unmarshal(c[1], &want); err != nil {
			t.Fatal(err)
		}
		if got := bl.preTokenize(text); !slices.Equal(got, want) && !(len(got) == 0 && len(want) == 0) {
			if failed++; failed <= 10 {
				t.Errorf("preTokenize(%q) = %q, want %q", text, got, want)
			}
		}
	}
	if failed > 0 {
		t.Errorf("%d of %d cases differ from Hugging Face", failed, len(file.Cases))
	}
}

// findTokenizerJSON returns a tokenizer.json in the Hugging Face cache
// whose SHA-256 sum is sum, or "".
func findTokenizerJSON(sum string) string {
	home, _ := os.UserHomeDir()
	hub := filepath.Join(home, ".cache/huggingface/hub")
	if dir := os.Getenv("HF_HUB_CACHE"); dir != "" {
		hub = dir
	}
	matches, _ := filepath.Glob(filepath.Join(hub, "models--*/snapshots/*/tokenizer.json"))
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
			path := findTokenizerJSON(src.SHA256)
			if path == "" {
				t.Skipf("no tokenizer.json with SHA-256 %s in the Hugging Face cache", src.SHA256)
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

// TestSentencePiecePinned pins the SentencePiece encodings of the
// fixture cases, for the TinyLlama tokenizer.json and tokenizer.model.
// sentencepiece_pin.json was recorded from this package at 5fbdbe545,
// before byte-level pre-tokenization. It is not a reference: it shows
// that the SentencePiece path did not change.
func TestSentencePiecePinned(t *testing.T) {
	texts := readTokenizerCases(t)
	var pin map[string]map[string][]int32
	readJSON(t, "testdata/tokenizer/sentencepiece_pin.json", &pin)
	home, _ := os.UserHomeDir()
	dirs, _ := filepath.Glob(filepath.Join(home, ".cache/huggingface/hub/models--TinyLlama--TinyLlama-1.1B-Chat-v1.0/snapshots/*"))
	for file, want := range pin {
		t.Run(file, func(t *testing.T) {
			if len(dirs) == 0 {
				t.Skip("no cached TinyLlama tokenizer")
			}
			tok, err := LoadHFTokenizer(filepath.Join(dirs[0], file))
			if err != nil {
				t.Fatal(err)
			}
			if tok.byteLevel != nil {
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
