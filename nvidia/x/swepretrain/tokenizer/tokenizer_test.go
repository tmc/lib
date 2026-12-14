// Copyright 2026 The Authors. All rights reserved.

package tokenizer

import (
	"compress/gzip"
	"encoding/json"
	"os"
	"os/exec"
	"strings"
	"testing"
)

func TestLlama3PreTokenizerBasic(t *testing.T) {
	tests := []struct {
		in   string
		want []string
	}{
		{
			in:   "Hello, world! It's 12345.",
			want: []string{"Hello", ",", " world", "!", " It", "'s", " ", "123", "45", "."},
		},
		{
			in:   "    def foo():\n        return 1\n",
			want: []string{"   ", " def", " foo", "():\n", "       ", " return", " ", "1", "\n"},
		},
		{
			in:   "café 🚀 αβγ",
			want: []string{"café", " 🚀", " αβγ"},
		},
	}
	for _, tc := range tests {
		var got []string
		for pos := 0; pos < len(tc.in); {
			n := nextLlama3Token(tc.in[pos:])
			if n <= 0 {
				t.Fatalf("stuck at pos %d in %q", pos, tc.in)
			}
			got = append(got, tc.in[pos:pos+n])
			pos += n
		}
		if len(got) != len(tc.want) {
			t.Fatalf("pretok(%q) = %q, want %q", tc.in, got, tc.want)
		}
		for i := range got {
			if got[i] != tc.want[i] {
				t.Errorf("pretok(%q)[%d] = %q, want %q", tc.in, i, got[i], tc.want[i])
			}
		}
	}
}

// TestParityAgainstPythonDev495 verifies 100% bit-exact token IDs, character
// offsets, and lossless roundtrip against Python `tokenizers` on all 495 real
// dev sessions when the local fixtures are present.
func TestParityAgainstPythonDev495(t *testing.T) {
	tokPath := os.Getenv("SWE_PRETRAIN_TOKENIZER")
	if tokPath == "" {
		tokPath = "/Users/tmc/tmp/swe-pretrain/20261207-gb10/fixtures/tokenizer.json"
	}
	sessPath := "/Users/tmc/tmp/swe-pretrain/20261207-gb10/fixtures/sessions.jsonl.gz"
	if _, err := os.Stat(tokPath); err != nil {
		t.Skipf("tokenizer.json fixture not present: %v", err)
	}
	if _, err := os.Stat(sessPath); err != nil {
		t.Skipf("sessions.jsonl.gz fixture not present: %v", err)
	}

	tok, err := Load(tokPath)
	if err != nil {
		t.Fatalf("Load: %v", err)
	}

	// Run Python tokenizers oracle to compute per-session SHA-256 of IDs and offsets.
	pyScript := `
import gzip, hashlib, json, struct, sys
from tokenizers import Tokenizer
tok = Tokenizer.from_file(sys.argv[1])
out = []
with gzip.open(sys.argv[2], "rt", encoding="utf-8") as f:
    for line in f:
        if not line.strip():
            continue
        r = json.loads(line)
        enc = tok.encode(r["text"], add_special_tokens=False)
        h_ids = hashlib.sha256(struct.pack(f"<{len(enc.ids)}i", *enc.ids)).hexdigest()
        flat_off = [x for pair in enc.offsets for x in pair]
        h_off = hashlib.sha256(struct.pack(f"<{len(flat_off)}q", *flat_off)).hexdigest()
        out.append({"id": r["id"], "n": len(enc.ids), "h_ids": h_ids, "h_off": h_off})
print(json.dumps(out))
`
	cmd := exec.Command("python3", "-c", pyScript, tokPath, sessPath)
	rawOut, err := cmd.CombinedOutput()
	if err != nil {
		if strings.Contains(string(rawOut), "No module named 'tokenizers'") {
			t.Skipf("python3 tokenizers not installed on host: %s", rawOut)
		}
		t.Fatalf("python oracle failed: %v\n%s", err, rawOut)
	}
	var want []struct {
		ID   string `json:"id"`
		N    int    `json:"n"`
		HIDs string `json:"h_ids"`
		HOff string `json:"h_off"`
	}
	if err := json.Unmarshal(rawOut, &want); err != nil {
		t.Fatalf("unmarshal python output: %v", err)
	}
	if len(want) < 495 {
		t.Fatalf("expected >=495 sessions, got %d", len(want))
	}

	f, err := os.Open(sessPath)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	gz, err := gzip.NewReader(f)
	if err != nil {
		t.Fatal(err)
	}
	defer gz.Close()

	dec := json.NewDecoder(gz)
	idx := 0
	totalTokens := 0
	idMismatches := 0
	offMismatches := 0
	rtFailures := 0
	for dec.More() {
		var s struct {
			ID   string `json:"id"`
			Text string `json:"text"`
		}
		if err := dec.Decode(&s); err != nil {
			t.Fatal(err)
		}
		if strings.TrimSpace(s.Text) == "" {
			continue
		}
		ids, offsets := tok.EncodeWithOffsets(s.Text)
		totalTokens += len(ids)
		if tok.Decode(ids) != s.Text {
			rtFailures++
			if rtFailures <= 3 {
				t.Errorf("session %d (%s): roundtrip mismatch", idx, s.ID)
			}
		}
		if len(ids) != want[idx].N {
			idMismatches++
			if idMismatches <= 5 {
				t.Errorf("session %d (%s): len(ids)=%d, want %d", idx, s.ID, len(ids), want[idx].N)
			}
		} else {
			if gotH := sha256Int32(ids); gotH != want[idx].HIDs {
				idMismatches++
				if idMismatches <= 5 {
					t.Errorf("session %d (%s): ids sha256=%s, want %s", idx, s.ID, gotH, want[idx].HIDs)
				}
			}
			if gotOffH := sha256Offsets(offsets); gotOffH != want[idx].HOff {
				offMismatches++
				if offMismatches <= 5 {
					t.Errorf("session %d (%s): offsets sha256=%s, want %s", idx, s.ID, gotOffH, want[idx].HOff)
				}
			}
		}
		idx++
	}
	if rtFailures > 0 || idMismatches > 0 || offMismatches > 0 {
		t.Fatalf("parity failed across %d sessions (%d tokens): rt=%d id_mismatches=%d off_mismatches=%d",
			idx, totalTokens, rtFailures, idMismatches, offMismatches)
	}
	t.Logf("495-session tokenizer parity EXACT: %d sessions, %d tokens, 0 roundtrip failures, 0 ID mismatches, 0 offset mismatches",
		idx, totalTokens)
}
