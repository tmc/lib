package bisect_test

import (
	"bytes"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/host/bisect"
)

func TestFromEnv(t *testing.T) {
	const key = "NN_BISECT_TEST_FROM_ENV"
	cases := []struct {
		name    string
		set     bool
		val     string
		wantNil bool
		wantErr bool
		enable  bool
		print   bool
		marker  bool
	}{
		{name: "unset", set: false, wantNil: true},
		{name: "empty", set: true, val: "", wantNil: true},
		{name: "all", set: true, val: "y", enable: true, print: true, marker: true},
		{name: "verbose_disable", set: true, val: "vn", enable: false, print: true, marker: false},
		{name: "quiet_disable", set: true, val: "qn", enable: false, print: false, marker: true},
		{name: "invalid", set: true, val: "0+1-01+001", wantErr: true},
	}
	h := bisect.Hash("nn.layer", 7, "attn", "fast_fp8")
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if tc.set {
				t.Setenv(key, tc.val)
			} else {
				t.Setenv(key, "")
				if err := os.Unsetenv(key); err != nil {
					t.Fatalf("unsetenv: %v", err)
				}
			}
			m, err := bisect.FromEnv(key)
			if tc.wantErr {
				if err == nil {
					t.Fatalf("FromEnv(%q) = %v, nil; want error", tc.val, m)
				}
				return
			}
			if err != nil {
				t.Fatalf("FromEnv(%q) unexpected error: %v", tc.val, err)
			}
			if tc.wantNil {
				if m != nil {
					t.Fatalf("FromEnv(%q) = non-nil, want nil", tc.val)
				}
				return
			}
			if m == nil {
				t.Fatalf("FromEnv(%q) = nil, want non-nil", tc.val)
			}
			if got := m.ShouldEnable(h); got != tc.enable {
				t.Errorf("ShouldEnable = %v, want %v", got, tc.enable)
			}
			if got := m.ShouldPrint(h); got != tc.print {
				t.Errorf("ShouldPrint = %v, want %v", got, tc.print)
			}
			if got := m.MarkerOnly(); got != tc.marker {
				t.Errorf("MarkerOnly = %v, want %v", got, tc.marker)
			}
		})
	}
}

func TestFromFile(t *testing.T) {
	dir := t.TempDir()
	ctrl := filepath.Join(dir, "bisect.pat")

	// Empty path and missing file return (nil, nil).
	if m, err := bisect.FromFile(""); err != nil || m != nil {
		t.Fatalf("FromFile(\"\") = (%v, %v), want (nil, nil)", m, err)
	}
	if m, err := bisect.FromFile(ctrl); err != nil || m != nil {
		t.Fatalf("FromFile(missing) = (%v, %v), want (nil, nil)", m, err)
	}

	// Whitespace-only file returns (nil, nil).
	if err := os.WriteFile(ctrl, []byte("  \n\t\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	if m, err := bisect.FromFile(ctrl); err != nil || m != nil {
		t.Fatalf("FromFile(whitespace) = (%v, %v), want (nil, nil)", m, err)
	}

	// Reload from "vy" to "n" without restarting.
	if err := os.WriteFile(ctrl, []byte("vy\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	m, err := bisect.FromFile(ctrl)
	if err != nil || m == nil {
		t.Fatalf("FromFile(vy) = (%v, %v), want non-nil", m, err)
	}
	h := bisect.Hash("nn.layer", 17, "attn", "fast_fp8")
	if !m.ShouldEnable(h) || !m.ShouldPrint(h) || m.MarkerOnly() {
		t.Fatalf("vy matcher state unexpected: enable=%v print=%v markerOnly=%v", m.ShouldEnable(h), m.ShouldPrint(h), m.MarkerOnly())
	}

	if err := os.WriteFile(ctrl, []byte("n\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	m, err = bisect.FromFile(ctrl)
	if err != nil || m == nil {
		t.Fatalf("FromFile(n) = (%v, %v), want non-nil", m, err)
	}
	if m.ShouldEnable(h) || !m.ShouldPrint(h) || !m.MarkerOnly() {
		t.Fatalf("n matcher state unexpected: enable=%v print=%v markerOnly=%v", m.ShouldEnable(h), m.ShouldPrint(h), m.MarkerOnly())
	}

	// Invalid pattern returns an error.
	if err := os.WriteFile(ctrl, []byte("not-a-pattern\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	if m, err := bisect.FromFile(ctrl); err == nil || m != nil {
		t.Fatalf("FromFile(invalid) = (%v, %v), want error", m, err)
	}
}

func TestGate(t *testing.T) {
	h := bisect.Hash("nn.layer", 17, "attn", "fast_fp8")
	wantMarker := bisect.Marker(h)

	cases := []struct {
		name         string
		pattern      string
		nilWriter    bool
		wantEnable   bool
		wantDescCall bool
		wantLine     string
	}{
		{
			name:         "nil_matcher",
			pattern:      "",
			wantEnable:   true,
			wantDescCall: false,
			wantLine:     "",
		},
		{
			name:         "marker_only",
			pattern:      "y",
			wantEnable:   true,
			wantDescCall: false,
			wantLine:     wantMarker + "\n",
		},
		{
			name:         "verbose_enable",
			pattern:      "vy",
			wantEnable:   true,
			wantDescCall: true,
			wantLine:     wantMarker + " layer=17 op=attn variant=fast_fp8\n",
		},
		{
			name:         "verbose_disable",
			pattern:      "vn",
			wantEnable:   false,
			wantDescCall: true,
			wantLine:     wantMarker + " layer=17 op=attn variant=fast_fp8\n",
		},
		{
			name:         "quiet_disable",
			pattern:      "qn",
			wantEnable:   false,
			wantDescCall: false,
			wantLine:     "",
		},
		{
			name:         "nil_writer_safe",
			pattern:      "vy",
			nilWriter:    true,
			wantEnable:   true,
			wantDescCall: false,
			wantLine:     "",
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			m, err := bisect.New(tc.pattern)
			if err != nil {
				t.Fatalf("bisect.New(%q): %v", tc.pattern, err)
			}
			var buf bytes.Buffer
			var w *bytes.Buffer
			if !tc.nilWriter {
				w = &buf
			}
			called := false
			desc := func() string {
				called = true
				return "layer=17 op=attn variant=fast_fp8"
			}
			var got bool
			if tc.nilWriter {
				got = bisect.Gate(m, nil, desc, "nn.layer", 17, "attn", "fast_fp8")
			} else {
				got = bisect.Gate(m, w, desc, "nn.layer", 17, "attn", "fast_fp8")
			}
			if got != tc.wantEnable {
				t.Errorf("Gate = %v, want %v", got, tc.wantEnable)
			}
			if called != tc.wantDescCall {
				t.Errorf("desc called = %v, want %v", called, tc.wantDescCall)
			}
			if buf.String() != tc.wantLine {
				t.Errorf("output = %q, want %q", buf.String(), tc.wantLine)
			}
		})
	}
}

func TestGateNilZeroAllocs(t *testing.T) {
	allocs := testing.AllocsPerRun(100, func() {
		if !bisect.Gate(nil, nil, nil, "nn.layer", 17, "attn", "fast_fp8") {
			t.Fatal("Gate(nil, ...) returned false")
		}
	})
	if allocs != 0 {
		t.Fatalf("Gate(nil, ...) allocated %.1f times/op, want 0", allocs)
	}
}

func BenchmarkGateNil(b *testing.B) {
	var sink bool
	b.ReportAllocs()
	for b.Loop() {
		sink = bisect.Gate(nil, nil, nil, "nn.layer", 17, "attn", "fast_fp8")
	}
	if !sink {
		b.Fatal("expected true")
	}
}

func TestCutMarkerRoundTrip(t *testing.T) {
	m, err := bisect.New("vy")
	if err != nil {
		t.Fatal(err)
	}
	var buf bytes.Buffer
	bisect.Gate(m, &buf, func() string { return "nn.layer layer=5 op=qkv variant=fast_fp8" }, "nn.layer", 5, "qkv", "fast_fp8")
	line := strings.TrimSuffix(buf.String(), "\n")
	short, id, ok := bisect.CutMarker(line)
	if !ok {
		t.Fatalf("CutMarker(%q) ok=false", line)
	}
	if want := bisect.Hash("nn.layer", 5, "qkv", "fast_fp8"); id != want {
		t.Fatalf("id = %#x, want %#x", id, want)
	}
	if short != "nn.layer layer=5 op=qkv variant=fast_fp8" {
		t.Fatalf("short = %q", short)
	}
}
