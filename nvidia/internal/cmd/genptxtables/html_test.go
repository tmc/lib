package main

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestMirrorHTML(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "spec.html")
	input := `<p>Parallel Thread Execution ISA Version 9.5</p><h1>4. Syntax</h1><table><caption>Table 2 Reserved Instruction Keywords</caption><tr><td><code>trace</code></td></tr></table><h2>4.1. Example</h2><pre>add.u32 %r1, %r2, 1 &lt; 2;</pre><h1>10. Special Registers</h1><h2>10.36. Special Registers: <code>%locality_domain_id</code></h2>`
	if err := os.WriteFile(path, []byte(input), 0644); err != nil {
		t.Fatal(err)
	}
	mirror := filepath.Join(dir, "mirror")
	if err := mirrorHTML(path, mirror); err != nil {
		t.Fatal(err)
	}
	data, err := os.ReadFile(filepath.Join(mirror, "04-syntax.md"))
	if err != nil {
		t.Fatal(err)
	}
	s := string(data)
	for _, want := range []string{"| `trace` |", "Table 2 Reserved Instruction Keywords", "## 4.1. Example", "1 < 2"} {
		if !strings.Contains(s, want) {
			t.Errorf("missing %q in %s", want, s)
		}
	}
	if strings.Index(s, "| `trace` |") > strings.Index(s, "Table 2 Reserved") {
		t.Fatal("table caption must follow its rows")
	}
	version, _, err := source(mirror)
	if err != nil || version != "9.5" {
		t.Fatalf("source %q %v", version, err)
	}
}

func TestHTMLPreservesIndexedIdentifiers(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "spec.html")
	input := `<p>PTX ISA Version 9.5</p><h1>4. Syntax</h1><p><code>%envreg&lt;32&gt;</code></p><table><tr><td><code>%reserved_smem_offset_&lt;2&gt;</code></td></tr></table><pre>mov.u32 %r, %envreg&lt;32&gt;;</pre>`
	if err := os.WriteFile(path, []byte(input), 0644); err != nil {
		t.Fatal(err)
	}
	out := filepath.Join(dir, "mirror")
	if err := mirrorHTML(path, out); err != nil {
		t.Fatal(err)
	}
	data, err := os.ReadFile(filepath.Join(out, "04-syntax.md"))
	if err != nil {
		t.Fatal(err)
	}
	for _, want := range []string{"`%envreg<32>`", "`%reserved_smem_offset_<2>`", "%envreg<32>;"} {
		if !strings.Contains(string(data), want) {
			t.Errorf("lost %q: %s", want, data)
		}
	}
}

func TestToolkitFromReleaseHistory(t *testing.T) {
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "13-release-notes.md"), []byte("| PTX ISA 9.5 | CUDA 13.5, driver r620 |\n| PTX ISA 9.6 | CUDA 99.2, synthetic test |\n"), 0644); err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct{ version, want string }{{"9.5", "CUDA 13.5"}, {"9.6", "CUDA 99.2"}} {
		got, err := sourceToolkit(dir, tc.version)
		if err != nil || got != tc.want {
			t.Fatalf("version %s toolkit=%q err=%v", tc.version, got, err)
		}
	}
	if _, err := sourceToolkit(dir, "9.7"); err == nil {
		t.Fatal("guessed unknown toolkit")
	}
}
