package main

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/host/txtar"
)

func TestVerifiedArchive(t *testing.T) {
	arc := &txtar.Archive{Comment: []byte("test\n"), Files: []txtar.File{
		{Name: "seed.cu", Data: []byte("valid\n")},
	}}
	digest := arc.Digest()
	manifest, err := arc.BuildManifest()
	if err != nil {
		t.Fatal(err)
	}
	arc.Files = append(arc.Files, txtar.File{Name: "manifest.json", Data: manifest})
	valid := txtar.Format(arc)
	for _, test := range []struct {
		name string
		data []byte
		ok   bool
	}{
		{"verified", valid, true},
		{"modified member", bytes.Replace(valid, []byte("valid\n"), []byte("other\n"), 1), false},
		{"modified archive digest", bytes.Replace(valid, []byte(digest), []byte(strings.Repeat("a", 64)), 1), false},
		{"extra member", append(bytes.Clone(valid), []byte("-- new.cu --\nextra\n")...), false},
		{"duplicate member", append(bytes.Clone(valid), []byte("-- seed.cu --\nvalid\n")...), false},
	} {
		t.Run(test.name, func(t *testing.T) {
			_, err := verifiedArchive(test.data)
			if (err == nil) != test.ok {
				t.Fatalf("verifiedArchive error = %v, want success = %t", err, test.ok)
			}
		})
	}
}

func TestModeAInventory(t *testing.T) {
	names := make([]string, 0, len(toolNames)+1)
	for _, tool := range toolNames {
		names = append(names, "mcp__cudalsp__"+tool)
	}
	for _, test := range []struct {
		name  string
		tools []string
		ok    bool
	}{
		{"exact", names, true},
		{"missing", names[1:], false},
		{"extra builtin", append(names, "Bash"), false},
	} {
		t.Run(test.name, func(t *testing.T) {
			var stream bytes.Buffer
			enc := json.NewEncoder(&stream)
			if err := enc.Encode(object{"type": "system", "subtype": "init", "tools": test.tools}); err != nil {
				t.Fatal(err)
			}
			if err := enc.Encode(object{"type": "result", "subtype": "success", "usage": object{"output_tokens": 5}}); err != nil {
				t.Fatal(err)
			}
			path := filepath.Join(t.TempDir(), "stream.jsonl")
			if err := os.WriteFile(path, stream.Bytes(), 0o600); err != nil {
				t.Fatal(err)
			}
			got, err := streamUsage(path, true)
			if (err == nil) != test.ok {
				t.Fatalf("streamUsage error = %v, want success = %t", err, test.ok)
			}
			if test.ok && (got.Output == nil || *got.Output != 5 || got.Input != nil) {
				t.Fatalf("invalid usage: %+v", got)
			}
		})
	}
}

func TestTranscriptCaughtErrors(t *testing.T) {
	tr := transcript{known: make(map[string]map[string]int)}
	for _, call := range []struct {
		name, reply string
		failed      bool
	}{
		{"lsp_diagnostics", `{"diagnostics_by_path":{"a.cu":[{"code":"cuda.parse","severity":1}]}}`, false},
		{"vfs_edit", `{"error":"rejected","detail":{"guard_errors":[{}]}}`, true},
		{"vfs_edit", `{"path":"a.cu","diagnostics":[]}`, false},
	} {
		if err := tr.record(call.name, call.reply, call.failed); err != nil {
			t.Fatal(err)
		}
	}
	card := scorecard{Correctness: correctness{StaticFailures: 2}}
	card.addTranscript(tr)
	if got := card.Correctness.CatchRate; got == nil || *got != 0.5 {
		t.Fatalf("want 2 catches over 4 total opportunities, rate=%v, transcript=%+v", got, tr)
	}
}
