package main

import (
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"testing"
)

var tokenPattern = regexp.MustCompile(`\[[a-z0-9]+-[0-9a-f]{8}\]`)

func TestRedactReplace(t *testing.T) {
	tests := []struct {
		name, in string
		class    string // "" means unchanged
	}{
		{"ipv4", "peer 10.1.2.3 up", "ipv4"},
		{"ipv6", "addr fe80::1c2:3ff:fe4a:5b6c%eth0", "ipv6"},
		{"ipv6 full", "2001:0db8:85a3:0000:0000:8a2e:0370:7334", "ipv6"},
		{"mac", "ether 0c:42:a1:3b:9e:f0", "mac"},
		{"gpu uuid", "GPU-0b2649cd-f5c3-ee67-5b8e-b18d60595e9d", "uuid"},
		{"cluster uuid", `"cluster_uuid": "3f1e8f0e-2a6b-4c1d-9e7f-0123456789ab"`, "uuid"},
		{"pci", "bus 0000000F:01:00.0", "pci"},
		{"home", "/home/alice/ckpt", "path"},
		{"users", "/Users/alice/x", "path"},
		{"host field", `{"host": "rack-node-17"}`, "field"},
		{"serial field", `{"serial": "1654922004871"}`, "field"},
		{"clique field", `{"clique_id": 32766}`, "field"},
		{"serial text", "Serial Number: 1654922004871", "serial"},
		{"hostname text", "hostname=rack-node-17", "serial"},
		{"time", "2026-11-09T12:34:56.789Z", ""},
		{"driver", "driver 580.173.02 cuda 13.5", ""},
		{"nvml version", "13.580.173.02", ""},
		{"cxx", "std::vector<int> Foo::Bar", ""},
		{"token", `{"host": "[field-0123abcd]"}`, ""},
		{"empty", `{"host": ""}`, ""},
		{"word", "the host is ready", ""},
	}
	r := &redactor{key: []byte("0123456789abcdef"), count: map[string]int{}}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := string(r.replace([]byte(tt.in)))
			if tt.class == "" {
				if got != tt.in {
					t.Errorf("replace(%q) = %q, want unchanged", tt.in, got)
				}
				return
			}
			if !strings.Contains(got, "["+tt.class+"-") {
				t.Errorf("replace(%q) = %q, want a %s token", tt.in, got, tt.class)
			}
			if n := len(r.scan([]byte(got))); n != 0 {
				t.Errorf("scan(%q) found %d classes", got, n)
			}
			if again := string(r.replace([]byte(got))); again != got {
				t.Errorf("replace is not idempotent: %q -> %q", got, again)
			}
		})
	}
}

func TestRedactStable(t *testing.T) {
	r := &redactor{key: []byte("0123456789abcdef"), count: map[string]int{}}
	a := string(r.replace([]byte("10.1.2.3 and 10.1.2.3 and 10.1.2.4")))
	toks := tokenPattern.FindAllString(a, -1)
	if len(toks) != 3 || toks[0] != toks[1] || toks[0] == toks[2] {
		t.Errorf("tokens %q: want two equal, one different", toks)
	}
	r2 := &redactor{key: []byte("fedcba9876543210"), count: map[string]int{}}
	if b := string(r2.replace([]byte("10.1.2.3"))); b == toks[0] {
		t.Errorf("token does not depend on the key")
	}
}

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

	rep, err := redact(redactConfig{results: results, deny: deny})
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
	rep, err = redact(redactConfig{results: results, deny: deny})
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
