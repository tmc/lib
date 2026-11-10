package main

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// TestRedactTree plants a hostname, an IP, a serial, a GPU UUID, a deny
// term and a private key in step output. Redact must replace the first
// four, and fail on the last two without recording their values.
func TestRedactTree(t *testing.T) {
	results := t.TempDir()
	host, err := os.Hostname()
	if err != nil {
		t.Fatal(err)
	}
	host, _, _ = strings.Cut(host, ".")
	out := filepath.Join(results, "steps", "01-a")
	if err := os.MkdirAll(out, 0o755); err != nil {
		t.Fatal(err)
	}
	clean := "node " + host + " at 10.20.30.40\nserial: 1654922004871\nGPU-0b2649cd-f5c3-ee67-5b8e-b18d60595e9d\n"
	write := func(name, data string) {
		t.Helper()
		if err := os.WriteFile(filepath.Join(out, name), []byte(data), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	write("stdout.txt", clean)
	deny := filepath.Join(t.TempDir(), "deny")
	if err := os.WriteFile(deny, []byte("# comment\nProjectRedwood\n"), 0o644); err != nil {
		t.Fatal(err)
	}

	rep, err := redactResults(redactConfig{results: results, deny: deny})
	if err != nil {
		t.Fatal(err)
	}
	if rep.Verdict != "pass" {
		t.Fatalf("clean tree: verdict %s, hits %+v", rep.Verdict, rep.Hits)
	}
	data, _ := os.ReadFile(filepath.Join(out, "stdout.txt"))
	for _, v := range []string{host, "10.20.30.40", "1654922004871", "0b2649cd"} {
		if len(v) >= 3 && strings.Contains(string(data), v) {
			t.Errorf("redacted output still holds %q:\n%s", v, data)
		}
	}
	for _, class := range []string{"site", "ipv4", "serial", "uuid"} {
		if rep.Replaced[class] == 0 {
			t.Errorf("replaced %v: no %s", rep.Replaced, class)
		}
	}

	write("stderr.txt", "codename projectredwood\n-----BEGIN OPENSSH PRIVATE KEY-----\n")
	rep, err = redactResults(redactConfig{results: results, deny: deny})
	if err != nil {
		t.Fatal(err)
	}
	if rep.Verdict != "fail" {
		t.Fatalf("planted deny term and key: verdict %s", rep.Verdict)
	}
	got := map[string]bool{}
	for _, h := range rep.Hits {
		got[h.File+" "+h.Class] = true
	}
	for _, want := range []string{"steps/01-a/stderr.txt deny", "steps/01-a/stderr.txt secret"} {
		if !got[want] {
			t.Errorf("hits %+v: missing %s", rep.Hits, want)
		}
	}
	red, _ := os.ReadFile(filepath.Join(results, "redaction.json"))
	if strings.Contains(strings.ToLower(string(red)), "redwood") || strings.Contains(string(red), host) {
		t.Errorf("redaction.json records a value:\n%s", red)
	}
}

func TestRedactKeyFile(t *testing.T) {
	key := filepath.Join(t.TempDir(), "key")
	a, err := loadKey(key)
	if err != nil {
		t.Fatal(err)
	}
	b, err := loadKey(key)
	if err != nil {
		t.Fatal(err)
	}
	if string(a) != string(b) {
		t.Errorf("key file not reused")
	}
	if fi, err := os.Stat(key); err != nil || fi.Mode().Perm() != 0o600 {
		t.Errorf("key file mode %v, %v", fi.Mode(), err)
	}
}
