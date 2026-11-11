package main

import (
	"bytes"
	"encoding/json"
	"flag"
	"go/ast"
	"go/parser"
	"go/token"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/examples/internal/continuousbatch"
	"github.com/tmc/lib/examples/internal/regime"
	"github.com/tmc/lib/nvidia/x/loadprofile"
)

var updateRegimes = flag.Bool("update-regimes", false, "rewrite serve_regimes.json from the recorded load profiles")

// serveRegimeProfiles names the recorded load profile each calibrated
// regime is read from.
var serveRegimeProfiles = []struct{ name, path string }{
	{"chat", "../../nvidia/x/loadprofile/testdata/lane58_l4_poisson_var.profile.json"},
}

// serveRegimeCalibrationSpan is the window span arrival rates are read
// over. It divides serveRegimeWindow.
const serveRegimeCalibrationSpan = 5 * time.Second

// serveRegimesOwed are the thresholds no recorded load supplies.
var serveRegimesOwed = []loadprofile.Owed{
	{Input: "long_prompt", Reason: "no recorded load with prompts over 401 tokens; such load is outside every regime and re-extracts"},
	{Input: "decode_heavy", Reason: "no recorded load with outputs over 256 tokens; such load is outside every regime and re-extracts"},
	{Input: "chat.arrival_rate.min", Reason: "no recording shows a plan that differs at low arrival rates"},
	{Input: "dwell", Reason: "the 30s dwell is a policy choice; no recorded switch cost supports it"},
}

// buildServeRegimeCalibration reads the calibration from the recorded
// profiles.
func buildServeRegimeCalibration(t *testing.T) []byte {
	t.Helper()
	cal := regime.Calibration{Span: regime.Duration(serveRegimeCalibrationSpan), Owed: slices.Clone(serveRegimesOwed)}
	for _, rp := range serveRegimeProfiles {
		b, err := os.ReadFile(rp.path)
		if err != nil {
			t.Fatal(err)
		}
		var p loadprofile.Profile
		if err := json.Unmarshal(b, &p); err != nil {
			t.Fatalf("%s: %v", rp.path, err)
		}
		c, err := regime.FromProfile(rp.name, &p, serveRegimeCalibrationSpan)
		if err != nil {
			t.Fatalf("%s: %v", rp.path, err)
		}
		cal.Regimes = append(cal.Regimes, c)
		for _, o := range p.Owed {
			cal.Owed = append(cal.Owed, loadprofile.Owed{Input: rp.name + "." + o.Input, Reason: o.Reason})
		}
	}
	b, err := json.MarshalIndent(cal, "", "\t")
	if err != nil {
		t.Fatal(err)
	}
	return append(b, '\n')
}

// TestServeRegimeCalibration checks that serve_regimes.json is what the
// recorded profiles give, so a hand edit to it fails here.
func TestServeRegimeCalibration(t *testing.T) {
	want := buildServeRegimeCalibration(t)
	if *updateRegimes {
		if err := os.WriteFile("serve_regimes.json", want, 0o666); err != nil {
			t.Fatal(err)
		}
		serveRegimesJSON = want
	}
	if !bytes.Equal(serveRegimesJSON, want) {
		t.Fatalf("serve_regimes.json differs from the recorded profiles; run go test -run TestServeRegimeCalibration -update-regimes")
	}
	cal, err := serveRegimeCalibration()
	if err != nil {
		t.Fatal(err)
	}
	for _, r := range cal.Regimes {
		if r.Source.SHA256 == "" || r.Run.Commit == "" || r.Windows == 0 {
			t.Errorf("regime %s has no provenance: %+v %+v", r.Name, r.Source, r.Run)
		}
	}
}

// TestServeRegimeCalibrationRejects checks the decoder refuses an empty
// calibration and a span that does not divide the window.
func TestServeRegimeCalibrationRejects(t *testing.T) {
	saved := serveRegimesJSON
	t.Cleanup(func() { serveRegimesJSON = saved })
	for _, s := range []string{`{`, `{"span":"5s","regimes":[]}`, `{"span":"7s","regimes":[{"name":"chat"}]}`, `{"span":"0s","regimes":[{"name":"chat"}]}`} {
		serveRegimesJSON = []byte(s)
		if _, err := serveRegimeCalibration(); err == nil {
			t.Errorf("serveRegimeCalibration(%s) succeeded", s)
		}
	}
}

// TestServeRegimeSingleSource checks that the watcher classifies over the
// calibrated regimes and that no regime table is written in the server's
// source: the only regime.Regime built there is the one serveRegimeAround
// makes for an admitted re-extraction.
func TestServeRegimeSingleSource(t *testing.T) {
	cal, err := serveRegimeCalibration()
	if err != nil {
		t.Fatal(err)
	}
	h := newRegimeHarness(t)
	var want []regime.Regime
	for _, r := range cal.Regimes {
		want = append(want, r.Regime)
	}
	if got := h.w.ctl.Regimes(); !slices.Equal(got, want) {
		t.Errorf("watcher regimes = %+v, want the calibration's %+v", got, want)
	}

	files, err := filepath.Glob("*.go")
	if err != nil {
		t.Fatal(err)
	}
	fset := token.NewFileSet()
	for _, name := range files {
		if strings.HasSuffix(name, "_test.go") {
			continue
		}
		f, err := parser.ParseFile(fset, name, nil, parser.SkipObjectResolution)
		if err != nil {
			t.Fatal(err)
		}
		for _, d := range f.Decls {
			if fd, ok := d.(*ast.FuncDecl); ok && fd.Name.Name == "serveRegimeAround" {
				continue
			}
			ast.Inspect(d, func(n ast.Node) bool {
				if cl, ok := n.(*ast.CompositeLit); ok && mentionsRegime(cl.Type) {
					t.Errorf("%s: a regime.Regime literal outside serve_regimes.json", fset.Position(cl.Pos()))
				}
				return true
			})
		}
	}
}

// mentionsRegime reports whether type expression e is regime.Regime or a
// slice, array or map of it.
func mentionsRegime(e ast.Expr) bool {
	switch e := e.(type) {
	case *ast.SelectorExpr:
		id, ok := e.X.(*ast.Ident)
		return ok && id.Name == "regime" && e.Sel.Name == "Regime"
	case *ast.ArrayType:
		return mentionsRegime(e.Elt)
	case *ast.MapType:
		return mentionsRegime(e.Value)
	}
	return false
}

// TestServeRegimeReplay checks that the recorded load each regime is read
// from, replayed through the live watcher, stays in that regime: the
// window the server classifies agrees with the profile's.
func TestServeRegimeReplay(t *testing.T) {
	for _, rp := range serveRegimeProfiles {
		t.Run(rp.name, func(t *testing.T) {
			b, err := os.ReadFile(rp.path)
			if err != nil {
				t.Fatal(err)
			}
			var p loadprofile.Profile
			if err := json.Unmarshal(b, &p); err != nil {
				t.Fatal(err)
			}
			cal, err := serveRegimeCalibration()
			if err != nil {
				t.Fatal(err)
			}
			cls, err := cal.Classifier()
			if err != nil {
				t.Fatal(err)
			}
			h := newRegimeHarness(t)
			if h.w.ctl, err = regime.NewController(cls, rp.name, serveRegimeDwell); err != nil {
				t.Fatal(err)
			}
			n := 0
			for _, q := range p.Requests {
				if !q.Complete {
					continue
				}
				// Observing each request at its own arrival makes the
				// window end at every arrival, where its rate peaks.
				h.clock.set(q.Arrival)
				h.w.observe(continuousbatch.RequestObservation{FirstToken: true, SubmittedAt: q.Arrival, PromptTokens: q.PromptTokens, Generated: q.OutputTokens})
				n++
			}
			if n == 0 {
				t.Fatal("profile has no complete request")
			}
			s, cur := h.stats()
			if s.Fallbacks != 0 || s.Reextracts != 0 || s.Switches != 0 || cur != rp.name {
				t.Errorf("replayed %d requests: stats %+v, current %s; want all in %s", n, s, cur, rp.name)
			}
		})
	}
}
