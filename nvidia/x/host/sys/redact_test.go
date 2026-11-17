package sys

import (
	"bytes"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strings"
	"testing"
)

var tokenPattern = regexp.MustCompile(`\[[a-z0-9]+-[0-9a-f]{8}\]`)

func TestReplace(t *testing.T) {
	tests := []struct {
		name, in string
		class    string // "" means unchanged
	}{
		{"ipv4", "peer 10.1.2.3 up", "ipv4"},
		{"ipv6", "addr fe80::1c2:3ff:fe4a:5b6c%eth0", "ipv6"},
		{"ipv6 full", "2001:0db8:85a3:0000:0000:8a2e:0370:7334", "ipv6"},
		{"mac", "ether 0c:42:a1:3b:9e:f0", "mac"},
		{"gpu uuid", "GPU-00000000-0000-4000-8000-000000000001", "uuid"},
		{"cluster uuid", `"cluster_uuid": "3f1e8f0e-2a6b-4c1d-9e7f-0123456789ab"`, "uuid"},
		{"pci", "bus 0000000F:01:00.0", "pci"},
		{"home", "/home/alice/ckpt", "path"},
		{"users", "/Users/alice/x", "path"},
		{"host field", `{"host": "rack-node-17"}`, "field"},
		{"serial field", `{"serial": "1654922004871"}`, "field"},
		{"clique field", `{"clique_id": 32766}`, "field"},
		{"serial text", "Serial Number: 1654922004871", "serial"},
		{"hostname text", "hostname=rack-node-17", "serial"},
		{"site", "ran on buildbox-7", "site"},
		{"time", "2026-11-09T12:34:56.789Z", ""},
		{"driver", "driver 580.173.02 cuda 13.5", ""},
		{"nvml version", "13.580.173.02", ""},
		{"cxx", "std::vector<int> Foo::Bar", ""},
		{"token", `{"host": "[field-0123abcd]"}`, ""},
		{"empty", `{"host": ""}`, ""},
		{"word", "the host is ready", ""},
		{"site inside word", "buildbox-7x", ""},
	}
	r := NewRedactor([]byte("0123456789abcdef"), []string{"buildbox-7"}, nil)
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := string(r.Replace([]byte(tt.in)))
			if tt.class == "" {
				if got != tt.in {
					t.Errorf("Replace(%q) = %q, want unchanged", tt.in, got)
				}
				return
			}
			if !strings.Contains(got, "["+tt.class+"-") {
				t.Errorf("Replace(%q) = %q, want a %s token", tt.in, got, tt.class)
			}
			if n := r.Scan([]byte(got)); len(n) != 0 {
				t.Errorf("Scan(%q) = %v, want nothing", got, n)
			}
			if again := string(r.Replace([]byte(got))); again != got {
				t.Errorf("Replace is not idempotent: %q -> %q", got, again)
			}
		})
	}
	if c := r.Replaced(); c["ipv4"] != 1 || c["site"] != 1 {
		t.Errorf("Replaced() = %v, want one ipv4 and one site", c)
	}
}

func TestReplaceStable(t *testing.T) {
	r := NewRedactor([]byte("0123456789abcdef"), nil, nil)
	a := string(r.Replace([]byte("10.1.2.3 and 10.1.2.3 and 10.1.2.4")))
	toks := tokenPattern.FindAllString(a, -1)
	if len(toks) != 3 || toks[0] != toks[1] || toks[0] == toks[2] {
		t.Errorf("tokens %q: want two equal, one different", toks)
	}
	r2 := NewRedactor([]byte("fedcba9876543210"), nil, nil)
	if b := string(r2.Replace([]byte("10.1.2.3"))); b == toks[0] {
		t.Errorf("token does not depend on the key")
	}
}

func TestScan(t *testing.T) {
	r := NewRedactor(nil, []string{"dev", "buildbox-7"}, []string{"ProjectRedwood"})
	tests := []struct {
		in   string
		want map[string]int
	}{
		{"nothing to see", map[string]int{}},
		{"-----BEGIN OPENSSH PRIVATE KEY-----", map[string]int{"secret": 1}},
		{"api_key=abcdefghijklmnop", map[string]int{"secret": 1}},
		{"AKIAABCDEFGHIJKLMNOP", map[string]int{"secret": 1}},
		{"codename projectredwood", map[string]int{"deny": 1}},
		{"at 10.1.2.3", map[string]int{"ipv4": 1}},
		{"on buildbox-7x", map[string]int{"site": 1}}, // long site values match as substrings
		{"device ready", map[string]int{}},            // short ones match whole words only
		{"user dev", map[string]int{"site": 1}},
	}
	for _, tt := range tests {
		got := r.Scan([]byte(tt.in))
		if len(got) != len(tt.want) {
			t.Errorf("Scan(%q) = %v, want %v", tt.in, got, tt.want)
			continue
		}
		for k, v := range tt.want {
			if got[k] != v {
				t.Errorf("Scan(%q) = %v, want %v", tt.in, got, tt.want)
			}
		}
	}
}

func TestNewSiteValues(t *testing.T) {
	r := NewRedactor([]byte("0123456789abcdef"), []string{"ab", "box", " /home/alice/ ", "box.example.com", "/home/alice", "", "box"}, nil)
	if got, want := r.SiteValues(), []string{"box.example.com", "/home/alice", "box"}; !slices.Equal(got, want) {
		t.Errorf("SiteValues() = %q, want %q", got, want)
	}
	// A longer value is replaced before a shorter one inside it, so no
	// part of it is left behind.
	if got := string(r.Replace([]byte("on box.example.com"))); strings.Contains(got, "example") || len(tokenPattern.FindAllString(got, -1)) != 1 {
		t.Errorf("Replace = %q, want one site token", got)
	}
}

// TestScanTree plants a host name, a deny term and a private key, one in
// a file name, and checks ScanTree reports each without its value.
func TestScanTree(t *testing.T) {
	dir := t.TempDir()
	write := func(name, data string) {
		t.Helper()
		p := filepath.Join(dir, filepath.FromSlash(name))
		if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(p, []byte(data), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	write("a/clean.txt", "nothing here\n")
	write("a/key.txt", "-----BEGIN RSA PRIVATE KEY-----\nprojectredwood\n")
	write("b/buildbox-7.log", "ok\n")
	r := NewRedactor(nil, []string{"buildbox-7"}, []string{"ProjectRedwood"})
	hits, n, err := r.ScanTree(dir)
	if err != nil {
		t.Fatal(err)
	}
	want := []Hit{
		{File: "(file name withheld)", Class: "site in file name", Count: 1},
		{File: "a/key.txt", Class: "deny", Count: 1},
		{File: "a/key.txt", Class: "secret", Count: 1},
	}
	if n != 3 || !slices.Equal(hits, want) {
		t.Errorf("ScanTree = %+v, %d files; want %+v, 3 files", hits, n, want)
	}
}

func TestLoadKey(t *testing.T) {
	file := filepath.Join(t.TempDir(), "key")
	a, err := LoadKey(file)
	if err != nil {
		t.Fatal(err)
	}
	b, err := LoadKey(file)
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(a, b) || len(a) != 32 {
		t.Errorf("key file not reused: %x then %x", a, b)
	}
	if fi, err := os.Stat(file); err != nil || fi.Mode().Perm() != 0o600 {
		t.Errorf("key file mode %v, %v", fi.Mode(), err)
	}
	c, err := LoadKey("")
	if err != nil {
		t.Fatal(err)
	}
	if bytes.Equal(a, c) {
		t.Error("ephemeral key equals the file key")
	}
	short := filepath.Join(t.TempDir(), "short")
	if err := os.WriteFile(short, []byte("abcd\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	if _, err := LoadKey(short); err == nil {
		t.Error("LoadKey accepted a 2-byte key")
	}
}

func TestReadDenyFile(t *testing.T) {
	file := filepath.Join(t.TempDir(), "deny")
	if err := os.WriteFile(file, []byte("# codenames\nProjectRedwood\n\n  bluebird  \n#skip\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	got, err := ReadDenyFile(file)
	if err != nil {
		t.Fatal(err)
	}
	if want := []string{"ProjectRedwood", "bluebird"}; !slices.Equal(got, want) {
		t.Errorf("ReadDenyFile = %q, want %q", got, want)
	}
	if _, err := ReadDenyFile(filepath.Join(t.TempDir(), "missing")); err == nil {
		t.Error("ReadDenyFile read a missing file")
	}
}

// TestReplaceKeepsJSON replaces numeric and string identifying fields: the
// result must still be JSON.
func TestReplaceKeepsJSON(t *testing.T) {
	r := NewRedactor([]byte("0123456789abcdef"), nil, nil)
	in := `{"clique_id": 32766, "serial": -5, "host": "rack-node-17", "n": 3}`
	out := r.Replace([]byte(in))
	var m map[string]any
	if err := json.Unmarshal(out, &m); err != nil {
		t.Fatalf("Replace(%s) = %s, not JSON: %v", in, out, err)
	}
	if m["n"] != 3.0 || !tokenRE.MatchString(fmt.Sprint(m["clique_id"])) {
		t.Errorf("Replace(%s) = %s", in, out)
	}
}
