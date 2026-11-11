package regime

import (
	"encoding/json"
	"errors"
	"os"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/loadprofile"
)

// profile has four requests over 3s: three in the first second, one in
// the second, and none in the third. Request 2 is still decoding at the
// end, so its output length does not bound the regime.
func profile() *loadprofile.Profile {
	at := func(ms int64) time.Time { return time.Unix(0, ms*1e6).UTC() }
	return &loadprofile.Profile{
		Source: loadprofile.Source{SHA256: "ab", Records: 9, EndNs: 3000 * 1e6},
		Run:    &loadprofile.Run{Commit: "c", Model: "m", Device: "d"},
		Requests: []loadprofile.Request{
			{ID: "0", Arrival: at(0), PromptTokens: 100, OutputTokens: 40, Complete: true},
			{ID: "1", Arrival: at(100), PromptTokens: 300, OutputTokens: 20, Complete: true},
			{ID: "2", Arrival: at(200), PromptTokens: 200, OutputTokens: 999, Complete: false},
			{ID: "3", Arrival: at(1500), PromptTokens: 150, OutputTokens: 60, Complete: true},
		},
		Shapes:         []loadprofile.Shape{{DecodeRows: 2, PromptRows: 0, Steps: 5}, {DecodeRows: 1, PromptRows: 0, Steps: 2}, {DecodeRows: 2, PromptRows: 64, Steps: 1}, {DecodeRows: 0, PromptRows: 100, Steps: 1}},
		DecodeContexts: []loadprofile.ContextBucket{{Lo: 128, Hi: 256, Rows: 13}},
		Owed:           []loadprofile.Owed{{Input: "prefix_hit_rate"}, {Input: "contention"}},
	}
}

func TestFromProfile(t *testing.T) {
	c, err := FromProfile("chat", profile(), time.Second)
	if err != nil {
		t.Fatal(err)
	}
	want := Regime{Name: "chat", ArrivalRate: Range{0, 3}, PromptTokens: Range{100, 300}, OutputTokens: Range{20, 60}}
	if c.Regime != want {
		t.Errorf("Regime = %+v, want %+v", c.Regime, want)
	}
	if c.Windows != 2 || c.Source.SHA256 != "ab" || c.Run.Commit != "c" {
		t.Errorf("Windows %d, Source %+v, Run %+v", c.Windows, c.Source, c.Run)
	}
	wantRows := []RowCount{{0, 1}, {1, 2}, {2, 6}}
	if !slicesEqual(c.DecodeRows, wantRows) {
		t.Errorf("DecodeRows = %v, want %v", c.DecodeRows, wantRows)
	}
	if len(c.DecodeContexts) != 1 || c.DecodeContexts[0].Rows != 13 {
		t.Errorf("DecodeContexts = %v", c.DecodeContexts)
	}
	// The features of any window over the profile's requests are inside.
	for _, w := range profile().Windows(time.Second) {
		if w.Arrivals > 0 && !c.Contains(FeaturesOf(w)) {
			t.Errorf("window %+v outside %+v", w, c.Regime)
		}
	}
	if c.Contains(Features{ArrivalRate: 3.5, PromptTokens: 200, OutputTokens: 30}) {
		t.Error("contains a rate above every recorded window")
	}
	if !c.Contains(Features{ArrivalRate: 0.1, PromptTokens: 200, OutputTokens: 30}) {
		t.Error("bounds the rate below")
	}
}

func TestFromProfileOwed(t *testing.T) {
	tests := []struct {
		name   string
		edit   func(*loadprofile.Profile)
		span   time.Duration
		owed   bool
		reason string
	}{
		{"no run", func(p *loadprofile.Profile) { p.Run = nil }, time.Second, true, "run_identity"},
		{"run owed", func(p *loadprofile.Profile) { p.Owed = append(p.Owed, loadprofile.Owed{Input: "run_identity"}) }, time.Second, true, "run_identity"},
		{"arrivals owed", func(p *loadprofile.Profile) { p.Owed = append(p.Owed, loadprofile.Owed{Input: "arrivals"}) }, time.Second, true, "arrivals"},
		{"outputs owed", func(p *loadprofile.Profile) { p.Owed = append(p.Owed, loadprofile.Owed{Input: "output_tokens"}) }, time.Second, true, "output_tokens"},
		{"none complete", func(p *loadprofile.Profile) {
			for i := range p.Requests {
				p.Requests[i].Complete = false
			}
		}, time.Second, true, "output_tokens"},
		{"no full window", func(*loadprofile.Profile) {}, time.Hour, true, "arrivals"},
		{"no span", func(*loadprofile.Profile) {}, 0, false, "invalid span"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			p := profile()
			tt.edit(p)
			_, err := FromProfile("chat", p, tt.span)
			if err == nil || errors.Is(err, ErrOwed) != tt.owed || !strings.Contains(err.Error(), tt.reason) {
				t.Errorf("FromProfile error = %v, want owed %v mentioning %q", err, tt.owed, tt.reason)
			}
		})
	}
	if _, err := FromProfile("chat", nil, time.Second); err == nil {
		t.Error("FromProfile(nil) succeeded")
	}
}

func TestCalibration(t *testing.T) {
	c1, err := FromProfile("chat", profile(), time.Second)
	if err != nil {
		t.Fatal(err)
	}
	cal := Calibration{Span: Duration(time.Second), Regimes: []Calibrated{c1}, Owed: []loadprofile.Owed{{Input: "long_prompt", Reason: "r"}}}
	b, err := json.Marshal(cal)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(b), `"span":"1s"`) || !strings.Contains(string(b), `"name":"chat"`) {
		t.Errorf("JSON = %s", b)
	}
	var back Calibration
	if err := json.Unmarshal(b, &back); err != nil {
		t.Fatal(err)
	}
	if back.Span != cal.Span || len(back.Regimes) != 1 || back.Regimes[0].Regime != c1.Regime || back.Regimes[0].Source != c1.Source {
		t.Errorf("round trip = %+v, want %+v", back, cal)
	}
	if err := json.Unmarshal([]byte(`{"span":"x"}`), &back); err == nil {
		t.Error("bad span decoded")
	}
	cls, err := back.Classifier()
	if err != nil {
		t.Fatal(err)
	}
	if name, in := cls.Classify(Features{ArrivalRate: 1, PromptTokens: 200, OutputTokens: 30}); name != "chat" || !in {
		t.Errorf("Classify = %s, %v; want chat, true", name, in)
	}
	if _, err := (&Calibration{}).Classifier(); err == nil {
		t.Error("empty calibration has a classifier")
	}
}

// TestFromProfileBoundsWindow checks that a Window whose span is a
// multiple of the calibration span, ending at any arrival of the recorded
// load, reads features inside the regime FromProfile returns for it.
func TestFromProfileBoundsWindow(t *testing.T) {
	b, err := os.ReadFile("../../../nvidia/x/loadprofile/testdata/lane58_l4_poisson_var.profile.json")
	if err != nil {
		t.Fatal(err)
	}
	var p loadprofile.Profile
	if err := json.Unmarshal(b, &p); err != nil {
		t.Fatal(err)
	}
	const span = 5 * time.Second
	c, err := FromProfile("chat", &p, span)
	if err != nil {
		t.Fatal(err)
	}
	for _, k := range []time.Duration{1, 2, 12} {
		w, err := NewWindow(k * span)
		if err != nil {
			t.Fatal(err)
		}
		peak := 0.0
		for _, q := range p.Requests {
			if !q.Complete {
				continue
			}
			if err := w.Add(q.Arrival, q.PromptTokens, q.OutputTokens); err != nil {
				t.Fatal(err)
			}
			f, _ := w.Features(q.Arrival)
			peak = max(peak, f.ArrivalRate)
			if !c.Contains(f) {
				t.Fatalf("%v window ending %v reads %+v, outside %+v", k*span, q.Arrival, f, c.Regime)
			}
		}
		if k == 1 && peak != c.ArrivalRate.Max {
			t.Errorf("%v window peaks at %g/s, regime bound %g/s; want the bound tight", span, peak, c.ArrivalRate.Max)
		}
	}
}

func TestPeakArrivals(t *testing.T) {
	at := func(ms ...int64) []loadprofile.Request {
		var rs []loadprofile.Request
		for _, m := range ms {
			rs = append(rs, loadprofile.Request{Arrival: time.Unix(0, m*1e6)})
		}
		return rs
	}
	tests := []struct {
		name string
		rs   []loadprofile.Request
		want int
	}{
		{"none", nil, 0},
		{"one", at(0), 1},
		{"open start", at(0, 1000), 1},
		{"closed end", at(0, 999), 2},
		{"straddle", at(0, 900, 1100, 1200, 1300, 2500), 4},
		{"same instant", at(5, 5, 5), 3},
	}
	for _, tt := range tests {
		if got := peakArrivals(tt.rs, time.Second); got != tt.want {
			t.Errorf("%s: peakArrivals = %d, want %d", tt.name, got, tt.want)
		}
	}
}

func slicesEqual[T comparable](a, b []T) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}
