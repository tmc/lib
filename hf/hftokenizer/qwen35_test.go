package hftokenizer

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"os"
	"slices"
	"strings"
	"testing"
)

// qwen35TokenizerSHA256 is the SHA-256 of tokenizer.json of
// nvidia/Qwen3.5-122B-A10B-NVFP4 at revision
// 98915d837c4e7c87ac8296d02e89de19b3207e6d.
const qwen35TokenizerSHA256 = "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42"

// qwen35Header is the provenance that testdata/gen_qwen35.py records.
type qwen35Header struct {
	Source   string
	SHA256   map[string]string
	Versions map[string]string
}

func readQwen35(t *testing.T, name string, v any) {
	t.Helper()
	data, err := os.ReadFile("testdata/" + name)
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(data, v); err != nil {
		t.Fatalf("%s: %v", name, err)
	}
}

func checkQwen35Header(t *testing.T, h qwen35Header) {
	t.Helper()
	if h.SHA256["tokenizer.json"] != qwen35TokenizerSHA256 || h.SHA256["chat_template.jinja"] != qwen35ChatTemplateSHA256 {
		t.Fatalf("fixture provenance %v does not match the pinned files", h.SHA256)
	}
}

// qwen35Tokenizer returns the tokenizer named by $QWEN35_TOKENIZER, the
// real tokenizer.json, which is too large to check in. It skips the test
// if the variable is unset.
func qwen35Tokenizer(t *testing.T) *Tokenizer {
	t.Helper()
	path := os.Getenv("QWEN35_TOKENIZER")
	if path == "" {
		t.Skip("SKIPPED, NOT VERIFIED: set QWEN35_TOKENIZER to the Qwen3.5 tokenizer.json (SHA-256 " + qwen35TokenizerSHA256 + ")")
	}
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	sum := sha256.Sum256(data)
	if got := hex.EncodeToString(sum[:]); got != qwen35TokenizerSHA256 {
		t.Fatalf("%s: SHA-256 %s, want %s", path, got, qwen35TokenizerSHA256)
	}
	tok, err := New(strings.NewReader(string(data)))
	if err != nil {
		t.Fatal(err)
	}
	return tok
}

// splitQwen35Checked is splitText for splitQwen35 that reports, rather
// than loops forever on, an alternative that matches nothing.
func splitQwen35Checked(t *testing.T, s string) []string {
	t.Helper()
	var out []string
	for s != "" {
		n := splitLength(s, splitQwen35)
		if n <= 0 {
			t.Errorf("split stalled at %q", s)
			return append(out, s)
		}
		out = append(out, s[:n])
		s = s[n:]
	}
	return out
}

func TestQwen35Split(t *testing.T) {
	tests := []struct {
		name, text string
		want       []string
	}{
		{"mark joins letters", "Ame\u0301lie", []string{"Ame\u0301lie"}},
		{"mark is a prefix", "!\u0301a", []string{"!\u0301a"}},
		{"mark run after punctuation", "!\u0301!", []string{"!\u0301", "!"}},
		{"lone mark backtracks the prefix", "\u0301!", []string{"\u0301", "!"}},
		{"marks end a punctuation run", "!!\u0301", []string{"!!", "\u0301"}},
		{"space prefix", " \u0301", []string{" \u0301"}},
		{"newline is not a prefix", "\n\u0301", []string{"\n", "\u0301"}},
		{"digit is not a prefix", "1\u0301", []string{"1", "\u0301"}},
		{"enclosing mark", "a\u20dd!", []string{"a\u20dd", "!"}},
		{"variation selector", "\u2764\ufe0f!", []string{"\u2764\ufe0f", "!"}},
		{"contraction", "I'M", []string{"I", "'M"}},
	}
	for _, tt := range tests {
		if got := splitQwen35Checked(t, tt.text); !slices.Equal(got, tt.want) {
			t.Errorf("%s: split %q = %q, want %q", tt.name, tt.text, got, tt.want)
		}
	}
}

// TestQwen35PreTokenize checks the Qwen 3.5 split of NFC-normalized text
// against the pieces Hugging Face's pre_tokenize_str returns, written by
// testdata/gen_qwen35.py. Besides chosen strings with combining marks, the
// file holds every string of up to three runes over an alphabet of white
// space, a letter, a digit, punctuation, an apostrophe and three kinds of
// mark, and seeded random strings over a wider one.
func TestQwen35PreTokenize(t *testing.T) {
	var file struct {
		qwen35Header
		PreTokenizer json.RawMessage `json:"pre_tokenizer"`
		Cases        [][2]json.RawMessage
	}
	readQwen35(t, "qwen35_pretokenize.json", &file)
	checkQwen35Header(t, file.qwen35Header)
	kind, prefix, err := parsePreTokenizer(file.PreTokenizer)
	if err != nil || kind != splitQwen35 || prefix {
		t.Fatalf("parsePreTokenizer = %v, %v, %v", kind, prefix, err)
	}
	if len(file.Cases) < 1000 {
		t.Fatalf("%d cases, want at least 1000", len(file.Cases))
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
		norm := normalizeNFC(text)
		if strings.Join(want, "") != norm {
			t.Fatalf("NFC(%q) = %q, want %q", text, norm, strings.Join(want, ""))
		}
		if got := splitQwen35Checked(t, norm); !slices.Equal(got, want) {
			if failed++; failed <= 10 {
				t.Errorf("split %q = %q, want %q", norm, got, want)
			}
		}
	}
	if failed > 0 {
		t.Errorf("%d of %d cases differ from Hugging Face", failed, len(file.Cases))
	}
	t.Logf("compared %d cases", len(file.Cases))
}

// TestQwen35IDs checks Encode and Decode against Hugging Face on the real
// Qwen 3.5 tokenizer.json.
func TestQwen35IDs(t *testing.T) {
	var file struct {
		qwen35Header
		Cases []struct {
			Text       string
			IDs        []int32
			Decoded    string
			DecodedAll string `json:"decoded_all"`
		}
	}
	readQwen35(t, "qwen35_ids.json", &file)
	checkQwen35Header(t, file.qwen35Header)
	if len(file.Cases) == 0 {
		t.Fatal("no cases")
	}
	tok := qwen35Tokenizer(t)
	for _, c := range file.Cases {
		ids, err := tok.Encode(c.Text)
		if err != nil {
			t.Fatalf("Encode(%q): %v", c.Text, err)
		}
		if !slices.Equal(ids, c.IDs) {
			t.Errorf("Encode(%q) = %v, want %v", c.Text, ids, c.IDs)
			continue
		}
		if text, err := tok.Decode(ids); err != nil || text != c.Decoded {
			t.Errorf("Decode(%v) = %q, %v; want %q", ids, text, err, c.Decoded)
		}
		var all []byte
		for _, id := range ids {
			all, _ = tok.AppendToken(all, id)
		}
		if text := lossyUTF8(all); text != c.DecodedAll {
			t.Errorf("AppendToken(%v) = %q, want %q", ids, text, c.DecodedAll)
		}
	}
	t.Logf("compared %d cases", len(file.Cases))
}

type qwen35ChatCase struct {
	Name                string
	Messages            []ChatMessage
	AddGenerationPrompt bool  `json:"add_generation_prompt"`
	EnableThinking      *bool `json:"enable_thinking"`
	Text                string
	Error               string
	IDs                 []int32
}

func readQwen35Chat(t *testing.T) []qwen35ChatCase {
	t.Helper()
	var file struct {
		qwen35Header
		Cases []qwen35ChatCase
	}
	readQwen35(t, "qwen35_chat.json", &file)
	checkQwen35Header(t, file.qwen35Header)
	if len(file.Cases) == 0 {
		t.Fatal("no cases")
	}
	return file.Cases
}

// TestQwen35Chat checks RenderQwen35Chat against transformers'
// apply_chat_template, including the template's exceptions.
func TestQwen35Chat(t *testing.T) {
	compared := 0
	for _, c := range readQwen35Chat(t) {
		opts := ChatOptions{
			AddGenerationPrompt: c.AddGenerationPrompt,
			DisableThinking:     c.EnableThinking != nil && !*c.EnableThinking,
		}
		got, err := RenderQwen35Chat(c.Messages, opts)
		if c.Error != "" {
			// transformers fails on an empty list before the template runs.
			want, ok := strings.CutPrefix(c.Error, "TemplateError: ")
			want = strings.ToLower(strings.TrimSuffix(want, "."))
			if err == nil || ok && !strings.Contains(err.Error(), want) {
				t.Errorf("%s: error %v, want %q", c.Name, err, c.Error)
			}
		} else if err != nil || got != c.Text {
			t.Errorf("%s: render = %q, %v; want %q", c.Name, got, err, c.Text)
		}
		compared++
	}
	t.Logf("compared %d cases", compared)
}

// TestQwen35ChatIDs checks the encoding of each rendered conversation.
func TestQwen35ChatIDs(t *testing.T) {
	cases := readQwen35Chat(t)
	tok := qwen35Tokenizer(t)
	compared := 0
	for _, c := range cases {
		if c.Error != "" {
			continue
		}
		ids, err := tok.Encode(c.Text)
		if err != nil || !slices.Equal(ids, c.IDs) {
			t.Errorf("%s: Encode = %v, %v; want %v", c.Name, ids, err, c.IDs)
		}
		compared++
	}
	if compared == 0 {
		t.Fatal("no cases compared")
	}
	t.Logf("compared %d cases", compared)
}

func TestPyStrip(t *testing.T) {
	tests := []struct{ in, want string }{
		{"\x1c\x1d a \x1e\x1f", "a"},
		{"\t\n\v\f\r a \u0085\u00a0\u1680\u2000\u200a\u2028\u2029\u202f\u205f\u3000", "a"},
		{"\u200b a \u180e", "\u200b a \u180e"},
		{"", ""},
	}
	for _, tt := range tests {
		if got := pyStrip(tt.in); got != tt.want {
			t.Errorf("pyStrip(%q) = %q, want %q", tt.in, got, tt.want)
		}
	}
}
