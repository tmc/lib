package pdcost

import (
	"bytes"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/runid"
)

func runFor(p Provenance, settings string) *runid.ID {
	return &runid.ID{Driver: p.Driver, Config: p.Shape.ConfigSHA256, Settings: settings, Arch: "sm_89"}
}

func TestProvenanceRunIdentity(t *testing.T) {
	base := fixture().Provenance
	for _, tt := range []struct {
		name string
		run  func(Provenance) *runid.ID
		want string // error substring; empty for valid
	}{
		{"none", func(Provenance) *runid.ID { return nil }, ""},
		{"consistent", func(p Provenance) *runid.ID { return runFor(p, strings.Repeat("1", 64)) }, ""},
		{"driver", func(p Provenance) *runid.ID { r := runFor(p, ""); r.Driver = "590.1"; return r }, "driver"},
		{"config", func(p Provenance) *runid.ID { r := runFor(p, ""); r.Config = strings.Repeat("c", 64); return r }, "config"},
		{"commit", func(p Provenance) *runid.ID { r := runFor(p, ""); r.Commit = strings.Repeat("a", 40); return r }, "commit"},
		{"malformed", func(p Provenance) *runid.ID { r := runFor(p, ""); r.Weights = "xyz"; return r }, "run identity"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			p := base
			p.Run = tt.run(p)
			err := validateProvenance(p)
			if tt.want == "" && err != nil || tt.want != "" && (err == nil || !strings.Contains(err.Error(), tt.want)) {
				t.Fatalf("validateProvenance = %v, want %q", err, tt.want)
			}
		})
	}
}

func TestRunIdentityRoundTrip(t *testing.T) {
	c := fixture()
	c.Provenance.Run = runFor(c.Provenance, strings.Repeat("1", 64))
	m, err := Fit(c, []int{4})
	if err != nil {
		t.Fatal(err)
	}
	var buf bytes.Buffer
	if err := Write(&buf, m); err != nil {
		t.Fatal(err)
	}
	got, err := Read(&buf)
	if err != nil {
		t.Fatal(err)
	}
	if got.Provenance.Run == nil || got.Provenance.Run.Digest() != c.Provenance.Run.Digest() {
		t.Fatal("run identity lost")
	}
}

// TestSplitRefusesRelabelledRun holds out a configuration whose capture
// carries a fit configuration's run identity: the same run under another name.
func TestSplitRefusesRelabelledRun(t *testing.T) {
	tc := requiredSplits()[2]
	settings := []string{strings.Repeat("1", 64), strings.Repeat("2", 64), strings.Repeat("3", 64)}
	for i := range tc.captures {
		p := &tc.captures[i].Capture.Provenance
		p.Run = runFor(*p, settings[i])
	}
	m, err := FitSplit(tc.split, tc.captures, []int{64})
	if err != nil {
		t.Fatal(err)
	}
	if m.Provenance.Run != nil {
		t.Fatal("split model kept one configuration's run identity")
	}
	if _, err := m.EvaluateSplit(tc.captures); err != nil {
		t.Fatal(err)
	}
	tc.captures[2].Capture.Provenance.Run = runFor(tc.captures[2].Capture.Provenance, settings[0])
	if _, err := FitSplit(tc.split, tc.captures, []int{64}); err == nil || !strings.Contains(err.Error(), "run identity of fit configuration") {
		t.Fatalf("FitSplit accepted a relabelled run: %v", err)
	}
	if _, err := m.EvaluateSplit(tc.captures); err == nil || !strings.Contains(err.Error(), "run identity of fit configuration") {
		t.Fatalf("EvaluateSplit accepted a relabelled run: %v", err)
	}
}
