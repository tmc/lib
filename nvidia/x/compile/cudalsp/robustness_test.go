package cudalsp

import (
	"bytes"
	"io"
	"testing"
)

var languageFixtures = []struct {
	uri  string
	text string
}{
	{"file:///kernel.cu", "__global__ void kernel() {}\n"},
	{"file:///kernel.ptx", ".version 8.0\n.target sm_90\n.address_size 64\n.visible .entry kernel() { ret; }\n"},
	{"file:///kernel.tileir", "cuda_tile.module @m {\n cuda_tile.entry @kernel() {\n cuda_tile.return\n }\n}"},
	{"file:///kernel.sass", ".text.kernel:\n /*0000*/ EXIT ;\n"},
	{"file:///launch.go", "package host\nfunc launch() {}\n"},
	{"file:///trace.cudaprof.json", "{}"},
}

func FuzzReadMessage(f *testing.F) {
	f.Add([]byte("Content-Length: 2\r\n\r\n{}"))
	f.Add([]byte("Content-Length: -1\r\n\r\n"))
	f.Fuzz(func(t *testing.T, wire []byte) {
		_, _ = NewConn(bytes.NewReader(wire), io.Discard).ReadMessage()
	})
}

func FuzzAnalyze(f *testing.F) {
	for i, fixture := range languageFixtures {
		f.Add(uint8(i), fixture.text)
	}
	f.Fuzz(func(t *testing.T, lang uint8, text string) {
		if len(text) > 64<<10 {
			t.Skip()
		}
		uri := languageFixtures[int(lang)%len(languageFixtures)].uri
		engine := NewEngine(EngineOptions{})
		if DetectLanguage(uri, "") == LangProfile {
			_, _, _ = engine.AttachProfile("fuzz", []byte(text), ProfileProvenance{})
			return
		}
		snap := engine.OpenDocument(uri, "", 1, text)
		snap.Diagnostics(uri)
		snap.Hover(uri, Position{})
		snap.SemanticTokens(uri)
	})
}

func BenchmarkAnalysis(b *testing.B) {
	for _, fixture := range languageFixtures[:4] {
		eng := NewEngine(EngineOptions{})
		b.Run(string(DetectLanguage(fixture.uri, "")), func(b *testing.B) {
			b.Run("Analyze", func(b *testing.B) {
				for b.Loop() {
					eng.OpenDocument(fixture.uri, "", 1, fixture.text)
				}
			})
			snap := eng.OpenDocument(fixture.uri, "", 1, fixture.text)
			b.Run("Hover", func(b *testing.B) {
				for b.Loop() {
					snap.Hover(fixture.uri, Position{})
				}
			})
			b.Run("SemanticTokens", func(b *testing.B) {
				for b.Loop() {
					snap.SemanticTokens(fixture.uri)
				}
			})
		})
	}
}

func TestUTF16Positions(t *testing.T) {
	text := "é😀xy\r\n"
	got, err := ApplyTextChanges(text, []TextDocumentContentChangeEvent{{
		Range: &Range{Start: Position{Character: 3}, End: Position{Character: 4}},
		Text:  "Z",
	}})
	if err != nil || got != "é😀Zy\r\n" {
		t.Fatalf("changed text = %q, err = %v", got, err)
	}
	got, err = ApplyTextChanges(text, []TextDocumentContentChangeEvent{{
		Range: &Range{Start: Position{Character: 99}, End: Position{Character: 99}},
		Text:  "!",
	}})
	if err != nil || got != "é😀xy!\r\n" {
		t.Fatalf("end of line = %q, err = %v", got, err)
	}
	uri := "file:///kernel.cu"
	snap := NewEngine(EngineOptions{}).OpenDocument(uri, "", 1, "/* é😀 */ __global__ void k() {}")
	tokens := snap.SemanticTokens(uri).Data
	if len(tokens) < 5 || tokens[1] != 10 {
		t.Fatalf("expected CUDA qualifier at UTF-16 column 10: %v", tokens)
	}
}
