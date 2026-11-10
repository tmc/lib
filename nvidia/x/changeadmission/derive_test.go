package changeadmission

import (
	"slices"
	"strings"
	"testing"
)

func TestCountTestJSON(t *testing.T) {
	tests := []struct {
		name   string
		in     string
		exit   int
		want   Counts
		passed []string
	}{
		{name: "pass and skip", in: `{"Action":"run","Package":"p","Test":"TestA"}
{"Action":"pass","Package":"p","Test":"TestA"}
{"Action":"skip","Package":"p","Test":"TestB"}
{"Action":"pass","Package":"p"}`, want: Counts{Total: 2, Passed: 1, Skipped: 1}, passed: []string{"TestA"}},
		{name: "failing test fails its package once", in: `{"Action":"fail","Package":"p","Test":"TestA"}
{"Action":"fail","Package":"p"}`, exit: 1, want: Counts{Total: 1, Failed: 1}},
		{name: "build failure", in: `{"Action":"fail","Package":"p"}`, exit: 1, want: Counts{Total: 1, Failed: 1}},
		{name: "not test2json", in: "# p\n./p.go:1: syntax error", exit: 1, want: Counts{Total: 1, Failed: 1}},
		{name: "exit without failure event", in: `{"Action":"pass","Package":"p","Test":"TestA"}`, exit: 1,
			want: Counts{Total: 2, Passed: 1, Failed: 1}, passed: []string{"TestA"}},
		{name: "package without tests", in: `{"Action":"skip","Package":"p"}`, want: Counts{}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, passed := CountTestJSON([]byte(tt.in), tt.exit)
			if got != tt.want || !slices.Equal(passed, tt.passed) {
				t.Errorf("CountTestJSON = %+v %q, want %+v %q", got, passed, tt.want, tt.passed)
			}
		})
	}
}

func TestDeriveHost(t *testing.T) {
	tests := []struct {
		name     string
		recs     []*Record
		want     Counts
		required []string
		err      string
	}{
		{"exit pass and fail", []*Record{{Format: FormatExit}, {Format: FormatExit, ExitCode: 2, Output: []byte("vet: x")}}, Counts{Total: 2, Passed: 1, Failed: 1}, nil, ""},
		{"exit passes despite output", []*Record{{Format: FormatExit, Output: []byte("note")}}, Counts{Total: 1, Passed: 1}, nil, ""},
		{"quiet fails on output", []*Record{{Format: FormatQuiet, Output: []byte("m.go\n")}}, Counts{Total: 1, Failed: 1}, nil, ""},
		{"quiet fails on exit", []*Record{{Format: FormatQuiet, ExitCode: 1}}, Counts{Total: 1, Failed: 1}, nil, ""},
		{"quiet passes on blank output", []*Record{{Format: FormatQuiet, Output: []byte(" \n")}}, Counts{Total: 1, Passed: 1}, nil, ""},
		{"tests add up", []*Record{{Format: FormatQuiet}, {Format: FormatTest2JSON, Output: []byte(`{"Action":"pass","Test":"TestNew"}` + "\n" + `{"Action":"skip","Test":"TestOld"}`)}},
			Counts{Total: 3, Passed: 2, Skipped: 1}, []string{"TestNew"}, ""},
		{"unknown format", []*Record{{Name: "x", Format: "csv"}}, Counts{}, nil, "cannot read format"},
	}
	for _, tt := range tests {
		ev, err := DeriveHost([]string{"TestNew", "TestOld"}, tt.recs)
		if tt.err != "" {
			if err == nil || !strings.Contains(err.Error(), tt.err) {
				t.Errorf("%s: err %v, want %q", tt.name, err, tt.err)
			}
			continue
		}
		if err != nil || ev.Counts != tt.want || !slices.Equal(ev.RequiredPassed, tt.required) || ev.Timing != nil {
			t.Errorf("%s: %+v %v, want %+v required %q", tt.name, ev, err, tt.want, tt.required)
		}
	}
}

func TestDeriveTiming(t *testing.T) {
	ev, err := DeriveTiming(nil, timingRecords(10, -0.125))
	if err != nil {
		t.Fatal(err)
	}
	tm := ev.Timing
	if tm == nil || tm.Pairs != 10 || tm.Wins != 10 || tm.Losses != 0 || tm.Delta != -0.125 || ev.Counts != (Counts{}) {
		t.Fatalf("derived %+v", tm)
	}
	if want := 1.0 / 64; tm.FloorIncumbent != want {
		t.Errorf("incumbent floor %v, want %v", tm.FloorIncumbent, want)
	}
	if want := 1.0 / 32; tm.FloorCandidate != want {
		t.Errorf("candidate floor %v, want %v", tm.FloorCandidate, want)
	}
	// Two ABBA records are one series of blocks.
	split := timingRecords(10, -0.125)
	split = append([]*Record{{Format: FormatABBA, Samples: split[0].Samples[:20]}}, split...)
	split[1].Samples = split[1].Samples[20:]
	if ev2, err := DeriveTiming(nil, split); err != nil || *ev2.Timing != *tm {
		t.Errorf("split records derive %+v, %v; want %+v", ev2.Timing, err, tm)
	}
	bad := timingRecords(10, -0.125)
	bad[1].Format = FormatTest2JSON
	if _, err := DeriveTiming(nil, bad); err == nil || !strings.Contains(err.Error(), "cannot read format") {
		t.Errorf("timing with a test2json record: %v", err)
	}
}

func TestDerivationVerify(t *testing.T) {
	recs := hostRecords("pass")
	g := &GateResult{Gate: Host, Required: []string{"TestNew"}, Counts: Counts{Total: 12, Passed: 10, Skipped: 2}, RequiredPassed: []string{"TestNew"}}
	if err := Derivation(DeriveHost).Verify(g, recs); err != nil {
		t.Fatalf("Verify: %v", err)
	}
	g.RequiredPassed = nil
	if err := Derivation(DeriveHost).Verify(g, recs); err == nil || !strings.Contains(err.Error(), "records derive") {
		t.Errorf("Verify with a required pass dropped: %v", err)
	}
	if err := Derivation(DeriveHost).Verify(g, []*Record{{Format: "csv"}}); err == nil || !strings.Contains(err.Error(), "derive:") {
		t.Errorf("Verify of an unreadable record: %v", err)
	}
}
