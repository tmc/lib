package hftokenizer

import (
	"bytes"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"testing"
)

type encodeCase struct {
	Text    string
	IDs     []int32
	Decoded string
}
type decodeCase struct {
	IDs     []int32
	Decoded string
	Bytes   []byte
}

func readTokenizer(t *testing.T, path string) *Tokenizer {
	t.Helper()
	f, err := os.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	tok, err := New(f)
	if err != nil {
		t.Fatal(err)
	}
	return tok
}

func checkEncoding(t *testing.T, tok *Tokenizer, cases []encodeCase) {
	t.Helper()
	for i, c := range cases {
		ids, err := tok.Encode(c.Text)
		if err != nil {
			t.Fatalf("case %d: %v", i, err)
		}
		if !slices.Equal(ids, c.IDs) {
			t.Fatalf("case %d %q: IDs %v, want %v", i, c.Text, ids, c.IDs)
		}
		text, err := tok.Decode(ids)
		if err != nil || text != c.Decoded {
			t.Fatalf("case %d decode: %q, %v; want %q", i, text, err, c.Decoded)
		}
	}
}

func TestReference(t *testing.T) {
	data, err := os.ReadFile("testdata/reference.json")
	if err != nil {
		t.Fatal(err)
	}
	var reference []struct {
		File     string
		Cases    []encodeCase
		Decoding []decodeCase
	}
	if err := json.Unmarshal(data, &reference); err != nil {
		t.Fatal(err)
	}
	for _, r := range reference {
		t.Run(r.File, func(t *testing.T) {
			tok := readTokenizer(t, filepath.Join("testdata", r.File))
			checkEncoding(t, tok, r.Cases)
			for i, c := range r.Decoding {
				text, err := tok.Decode(c.IDs)
				if err != nil || text != c.Decoded {
					t.Fatalf("decode %d: %q, %v; want %q", i, text, err, c.Decoded)
				}
				raw, err := tok.DecodeBytes(c.IDs)
				if err != nil || !bytes.Equal(raw, c.Bytes) {
					t.Fatalf("decode bytes %d: %x, %v; want %x", i, raw, err, c.Bytes)
				}
			}
		})
	}
}

func TestQwenReference(t *testing.T) {
	dir := os.Getenv("HF_TOKENIZER_REFERENCE_DIR")
	if dir == "" {
		t.Skip("set HF_TOKENIZER_REFERENCE_DIR to pinned Qwen tokenizer and reference files")
	}
	tok := readTokenizer(t, filepath.Join(dir, "tokenizer.json"))
	data, err := os.ReadFile(filepath.Join(dir, "reference.json"))
	if err != nil {
		t.Fatal(err)
	}
	var cases []encodeCase
	if err := json.Unmarshal(data, &cases); err != nil {
		t.Fatal(err)
	}
	if len(cases) == 0 {
		t.Fatal("empty tokenizer oracle")
	}
	checkEncoding(t, tok, cases)
}

func TestConcurrentEncode(t *testing.T) {
	tok := readTokenizer(t, "testdata/llama.json")
	want, err := tok.Encode("abc café 😀 <tag>")
	if err != nil {
		t.Fatal(err)
	}
	var wg sync.WaitGroup
	for i := 0; i < 8; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for j := 0; j < 20; j++ {
				got, err := tok.Encode("abc café 😀 <tag>")
				if err != nil || !slices.Equal(got, want) {
					t.Errorf("Encode: %v, %v", got, err)
				}
				if _, err := tok.Decode(got); err != nil {
					t.Error(err)
				}
			}
		}()
	}
	wg.Wait()
}

func TestRejectUnsupported(t *testing.T) {
	data, err := os.ReadFile("testdata/qwen.json")
	if err != nil {
		t.Fatal(err)
	}
	for _, tt := range []struct {
		name   string
		change func(map[string]any)
	}{
		{"normalizer", func(s map[string]any) { s["normalizer"] = map[string]any{"type": "NFKC"} }},
		{"padding", func(s map[string]any) { s["padding"] = map[string]any{} }},
		{"unknown option", func(s map[string]any) { s["unknown"] = true }},
		{"dropout", func(s map[string]any) { s["model"].(map[string]any)["dropout"] = 0.1 }},
		{"fallback", func(s map[string]any) { s["model"].(map[string]any)["byte_fallback"] = true }},
		{"missing byte", func(s map[string]any) { delete(s["model"].(map[string]any)["vocab"].(map[string]any), "a") }},
		{"ID collision", func(s map[string]any) { v := s["model"].(map[string]any)["vocab"].(map[string]any); v["b"] = v["a"] }},
		{"normalized added", func(s map[string]any) {
			// Normalization would rewrite this token, so matching it against
			// the raw text is not equivalent.
			a := s["added_tokens"].([]any)[0].(map[string]any)
			a["content"], a["normalized"] = "e\u0301", true
		}},
		{"rstrip added", func(s map[string]any) { s["added_tokens"].([]any)[0].(map[string]any)["rstrip"] = true }},
		{"decoder", func(s map[string]any) { s["decoder"] = map[string]any{"type": "Metaspace"} }},
	} {
		t.Run(tt.name, func(t *testing.T) {
			var s map[string]any
			if err := json.Unmarshal(data, &s); err != nil {
				t.Fatal(err)
			}
			tt.change(s)
			b, err := json.Marshal(s)
			if err != nil {
				t.Fatal(err)
			}
			if tok, err := New(bytes.NewReader(b)); err == nil || tok != nil {
				t.Fatalf("accepted unsupported pipeline: %v", err)
			}
		})
	}
}

func TestInputErrors(t *testing.T) {
	tok := readTokenizer(t, "testdata/qwen.json")
	if _, err := tok.Encode(string([]byte{0xff})); err == nil {
		t.Fatal("accepted invalid UTF-8")
	}
	for _, id := range []int32{-1, tok.MaxTokenID() + 1} {
		if _, err := tok.Decode([]int32{id}); err == nil {
			t.Fatalf("accepted unknown ID %d", id)
		}
	}
	if _, err := New(strings.NewReader("{} {}")); err == nil {
		t.Fatal("accepted trailing JSON")
	}
	var zero Tokenizer
	if _, err := zero.Encode("abc"); err == nil {
		t.Fatal("accepted zero tokenizer")
	}
	if _, err := zero.Decode(nil); err == nil {
		t.Fatal("decoded with zero tokenizer")
	}
}

func TestLossyUTF8(t *testing.T) {
	for _, tt := range []struct {
		bytes []byte
		want  string
	}{
		{[]byte{0xff, 0xff}, "��"},
		{[]byte{0xef, 0xbb}, "�"},
		{[]byte{0xe0, 0x80, 0x80}, "���"},
		{[]byte{0xf0, 0x9f, 0x98, 0x80}, "😀"},
	} {
		t.Run(fmt.Sprintf("%x", tt.bytes), func(t *testing.T) {
			if got := lossyUTF8(tt.bytes); got != tt.want {
				t.Fatalf("%q, want %q", got, tt.want)
			}
		})
	}
}

func TestSplitterReference(t *testing.T) {
	path := os.Getenv("HF_SPLITTER_REFERENCE")
	if path == "" {
		t.Skip("set HF_SPLITTER_REFERENCE to the Unicode split oracle")
	}
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	var reference []struct {
		Name  string
		Cases []struct {
			Text  string
			Parts []string
		}
	}
	if err := json.Unmarshal(data, &reference); err != nil {
		t.Fatal(err)
	}
	for _, r := range reference {
		t.Run(r.Name, func(t *testing.T) {
			kind, ok := map[string]splitKind{"gpt2": splitGPT2, "qwen": splitQwen, "llama": splitLlama}[r.Name]
			if !ok || len(r.Cases) == 0 {
				t.Fatal("invalid split oracle")
			}
			for i, c := range r.Cases {
				if got := splitText(c.Text, kind); !slices.Equal(got, c.Parts) {
					t.Fatalf("case %d %q: split %q, want %q", i, c.Text, got, c.Parts)
				}
			}
		})
	}
}

func TestNormalizationReference(t *testing.T) {
	dir := os.Getenv("HF_NORMALIZATION_REFERENCE_DIR")
	if dir == "" {
		t.Skip("set HF_NORMALIZATION_REFERENCE_DIR to the full scalar normalization oracle")
	}
	input, err := os.ReadFile(filepath.Join(dir, "normalization-input.txt"))
	if err != nil {
		t.Fatal(err)
	}
	want, err := os.ReadFile(filepath.Join(dir, "normalization-output.txt"))
	if err != nil {
		t.Fatal(err)
	}
	got := normalizeNFC(string(input))
	if got != string(want) {
		a, b := []rune(got), []rune(string(want))
		for i := 0; i < len(a) && i < len(b); i++ {
			if a[i] != b[i] {
				t.Fatalf("normalization rune %d = U+%04X, want U+%04X", i, a[i], b[i])
			}
		}
		t.Fatalf("normalization lengths differ: %d, want %d", len(a), len(b))
	}
}

func TestPinnedUnicode(t *testing.T) {
	for _, tt := range []struct{ text, want string }{
		{"cafe\u0301", "café"},
		{"\U00010041\u0301", "\U00010041\u0301"},
		{"\u1df6\u0301", "\u1df6\u0301"},
		{"\u1100\u1161\u11a8", "각"},
		{"a" + strings.Repeat("\u0301", 35), "á" + strings.Repeat("\u0301", 34)},
	} {
		if got := normalizeNFC(tt.text); got != tt.want {
			t.Errorf("NFC(%q) = %q, want %q", tt.text, got, tt.want)
		}
	}
	if !isLetter('\U00013f01') {
		t.Error("missing Unicode 16 letter")
	}
	if isLetter('\U00032b6c') {
		t.Error("accepted a Unicode 17 letter")
	}
}

func TestDuplicateJSONKeys(t *testing.T) {
	data, err := os.ReadFile("testdata/gpt2.json")
	if err != nil {
		t.Fatal(err)
	}
	input := strings.Replace(string(data), `"version": "1.0"`, `"version": "1.0", "version": "1.0"`, 1)
	if input == string(data) {
		t.Fatal("duplicate-key fixture did not apply")
	}
	if _, err := New(strings.NewReader(input)); err == nil || !strings.Contains(err.Error(), "duplicate key") {
		t.Fatalf("duplicate keys: %v", err)
	}
}

func TestNormalizationConformance(t *testing.T) {
	path := os.Getenv("HF_NORMALIZATION_TEST")
	if path == "" {
		t.Skip("set HF_NORMALIZATION_TEST to Unicode 9 NormalizationTest.txt")
	}
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	count := 0
	for lineNo, line := range strings.Split(string(data), "\n") {
		line = strings.TrimSpace(strings.SplitN(line, "#", 2)[0])
		if line == "" || strings.HasPrefix(line, "@") {
			continue
		}
		fields := strings.Split(line, ";")
		if len(fields) < 5 {
			t.Fatalf("line %d: malformed conformance data", lineNo+1)
		}
		var text [5]string
		for i, field := range fields[:5] {
			for _, hex := range strings.Fields(field) {
				var r rune
				if _, err := fmt.Sscanf(hex, "%X", &r); err != nil {
					t.Fatal(err)
				}
				text[i] += string(r)
			}
		}
		for i, wantIndex := range []int{1, 1, 1, 3, 3} {
			if got := normalizeNFC(text[i]); got != text[wantIndex] {
				t.Fatalf("line %d column %d NFC = %U, want %U", lineNo+1, i+1, []rune(got), []rune(text[wantIndex]))
			}
		}
		count++
	}
	if count == 0 {
		t.Fatal("empty conformance corpus")
	}
	t.Logf("checked %d NFC conformance rows", count)
}

func TestJSONSurrogates(t *testing.T) {
	data, err := os.ReadFile("testdata/gpt2.json")
	if err != nil {
		t.Fatal(err)
	}
	for _, tt := range []struct {
		content string
		valid   bool
	}{
		{`\ud800`, false},
		{`\udc00`, false},
		{`\ud800\u0041`, false},
		{`\ud83d\ude00`, true},
		{`\\ud800`, true},
	} {
		t.Run(tt.content, func(t *testing.T) {
			input := strings.Replace(string(data), `"content": "<BOS>"`, `"content": "`+tt.content+`"`, 1)
			if input == string(data) {
				t.Fatal("surrogate fixture did not apply")
			}
			_, err := New(strings.NewReader(input))
			if (err == nil) != tt.valid {
				t.Fatalf("valid=%v, want %v; error=%v", err == nil, tt.valid, err)
			}
		})
	}
}

func BenchmarkEncode(b *testing.B) {
	data, err := os.ReadFile("testdata/qwen.json")
	if err != nil {
		b.Fatal(err)
	}
	tok, err := New(bytes.NewReader(data))
	if err != nil {
		b.Fatal(err)
	}
	for _, tt := range []struct{ name, text string }{
		{"short", "abc 123 café 😀\n"},
		{"long", strings.Repeat("abc 123 café 😀\n", 256)},
	} {
		b.Run(tt.name, func(b *testing.B) {
			b.SetBytes(int64(len(tt.text)))
			b.ReportAllocs()
			for b.Loop() {
				ids, err := tok.Encode(tt.text)
				if err != nil || len(ids) == 0 {
					b.Fatalf("Encode = %v, %v", ids, err)
				}
			}
		})
	}
}

// BenchmarkEncodeRun encodes long runs that are each one pre-tokenized
// piece, so BPE must merge in about n log n steps, not n squared.
func BenchmarkEncodeRun(b *testing.B) {
	tok, err := newMutated(b, "testdata/llama.json", func(map[string]any) {})
	if err != nil {
		b.Fatal(err)
	}
	for _, tt := range []struct{ name, text string }{
		{"a", strings.Repeat("a", 20000)},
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

// TestAddedTokenNormalizedInvariant accepts a normalized added token when the
// normalizer leaves its content unchanged, as ModernBERT's whitespace runs do.
func TestAddedTokenNormalizedInvariant(t *testing.T) {
	tok := loadMutated(t, func(s map[string]any) {
		s["added_tokens"].([]any)[0].(map[string]any)["normalized"] = true
	})
	if _, err := tok.Encode("hello <BOS> world"); err != nil {
		t.Fatal(err)
	}
}

// TestAddedTokenLStrip checks that an lstrip added token absorbs the whitespace
// that precedes it instead of leaving it to the BPE merges.
func TestAddedTokenLStrip(t *testing.T) {
	plain := loadMutated(t, func(s map[string]any) {})
	strip := loadMutated(t, func(s map[string]any) {
		s["added_tokens"].([]any)[0].(map[string]any)["lstrip"] = true
	})
	got, err := strip.Encode("a   <BOS>b")
	if err != nil {
		t.Fatal(err)
	}
	want, err := plain.Encode("a<BOS>b")
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != len(want) {
		t.Fatalf("lstrip did not absorb spaces: got %v, want %v", got, want)
	}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("lstrip mismatch: got %v, want %v", got, want)
		}
	}
}

// loadMutated builds a tokenizer from the Qwen fixture with change applied.
func loadMutated(t *testing.T, change func(map[string]any)) *Tokenizer {
	t.Helper()
	tok, err := newMutated(t, "testdata/qwen.json", change)
	if err != nil {
		t.Fatal(err)
	}
	return tok
}

// newMutated builds a tokenizer from the fixture file with change applied.
func newMutated(t testing.TB, file string, change func(map[string]any)) (*Tokenizer, error) {
	t.Helper()
	data, err := os.ReadFile(file)
	if err != nil {
		t.Fatal(err)
	}
	var s map[string]any
	if err := json.Unmarshal(data, &s); err != nil {
		t.Fatal(err)
	}
	change(s)
	b, err := json.Marshal(s)
	if err != nil {
		t.Fatal(err)
	}
	return New(bytes.NewReader(b))
}

// TestIgnoreMerges checks that with ignore_merges a pre-tokenized piece in
// the vocabulary is one token. The vocabulary gains "aaaa", which no merge
// produces. The IDs come from tokenizers 0.23.3 on the same mutation.
func TestIgnoreMerges(t *testing.T) {
	for _, tt := range []struct {
		ignore bool
		want   []int32
	}{
		{false, []int32{264, 256, 256, 32, 256, 257, 265}},
		{true, []int32{264, 270, 32, 256, 257, 265}},
	} {
		t.Run(fmt.Sprint(tt.ignore), func(t *testing.T) {
			tok, err := newMutated(t, "testdata/llama.json", func(s map[string]any) {
				m := s["model"].(map[string]any)
				m["vocab"].(map[string]any)["aaaa"] = 270
				m["ignore_merges"] = tt.ignore
			})
			if err != nil {
				t.Fatal(err)
			}
			got, err := tok.Encode("aaaa aaaaa")
			if err != nil || !slices.Equal(got, tt.want) {
				t.Fatalf("Encode = %v, %v, want %v", got, err, tt.want)
			}
		})
	}
}

// TestPostProcessorSequence checks Llama 3's post-processor shape: a
// Sequence of ByteLevel, which changes only offsets, and TemplateProcessing.
func TestPostProcessorSequence(t *testing.T) {
	plain := readTokenizer(t, "testdata/llama.json")
	want, err := plain.Encode("abc <tag> é")
	if err != nil {
		t.Fatal(err)
	}
	byteLevel := map[string]any{"type": "ByteLevel", "add_prefix_space": true, "trim_offsets": false, "use_regex": true}
	for _, tt := range []struct {
		name  string
		procs func(template any) []any
		valid bool
	}{
		{"ByteLevel then template", func(tp any) []any { return []any{byteLevel, tp} }, true},
		{"template then ByteLevel", func(tp any) []any { return []any{tp, byteLevel} }, true},
		{"template only", func(tp any) []any { return []any{tp} }, true},
		{"empty", func(tp any) []any { return []any{} }, true},
		{"two templates", func(tp any) []any { return []any{tp, tp} }, false},
		{"unknown processor", func(tp any) []any { return []any{map[string]any{"type": "BertProcessing"}, tp} }, false},
		{"unknown field", func(tp any) []any {
			return []any{map[string]any{"type": "ByteLevel", "add_prefix_space": true, "trim_offsets": false, "use_regex": true, "x": 1}, tp}
		}, false},
	} {
		t.Run(tt.name, func(t *testing.T) {
			tok, err := newMutated(t, "testdata/llama.json", func(s map[string]any) {
				s["post_processor"] = map[string]any{"type": "Sequence", "processors": tt.procs(s["post_processor"])}
			})
			if !tt.valid {
				if err == nil {
					t.Fatal("accepted unsupported post-processor")
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			got, err := tok.Encode("abc <tag> é")
			if err != nil {
				t.Fatal(err)
			}
			if tt.name == "empty" {
				want, _ = plain.EncodeRaw("abc <tag> é")
			}
			if !slices.Equal(got, want) {
				t.Fatalf("Encode = %v, want %v", got, want)
			}
		})
	}
}

// TestLlama3PreTokenize checks the Llama 3 split against the pieces Hugging
// Face's pre_tokenize_str returns. Besides the cases of
// examples/llama-infer/testdata/tokenizer/cases.json, the file holds every
// string of up to four runes over an alphabet of white space (space, tab,
// newline, carriage return, U+0085, no-break space, U+2028, U+3000), letters,
// a digit, a period and an apostrophe: the inputs on which the hand-written
// \s+(?!\S) can differ from the real one. That directory's gen.py writes it.
func TestLlama3PreTokenize(t *testing.T) {
	data, err := os.ReadFile("testdata/llama3_pretokenize.json")
	if err != nil {
		t.Fatal(err)
	}
	var file struct {
		PreTokenizer json.RawMessage `json:"pre_tokenizer"`
		Cases        [][2]json.RawMessage
	}
	if err := json.Unmarshal(data, &file); err != nil {
		t.Fatal(err)
	}
	kind, prefix, err := parsePreTokenizer(file.PreTokenizer)
	if err != nil || kind != splitLlama || prefix {
		t.Fatalf("parsePreTokenizer = %v, %v, %v", kind, prefix, err)
	}
	if len(file.Cases) < 30000 {
		t.Fatalf("%d cases, want at least 30000", len(file.Cases))
	}
	alphabet, _ := byteAlphabet()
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
		var got []string
		for _, p := range splitText(text, kind) {
			var r []rune
			for i := 0; i < len(p); i++ {
				r = append(r, alphabet[p[i]])
			}
			got = append(got, string(r))
		}
		if !slices.Equal(got, want) && !(len(got) == 0 && len(want) == 0) {
			if failed++; failed <= 10 {
				t.Errorf("split %q = %q, want %q", text, got, want)
			}
		}
	}
	if failed > 0 {
		t.Errorf("%d of %d cases differ from Hugging Face", failed, len(file.Cases))
	}
}
