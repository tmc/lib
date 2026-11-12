package kernelrank_test

import (
	"encoding/json"
	"errors"
	"os"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/egraph/kernelrank"
)

// TestTrigger checks the record of where a dependent launch is released.
// Without it a kernel that releases its successor part way through could
// be recorded only as released at the end, and tied with one that is.
func TestTrigger(t *testing.T) {
	dev := gb10Device(t)
	zero := 0
	chain := func(name, follows, trigger string, count int) kernelrank.Candidate {
		return kernelrank.Candidate{
			Name: name,
			Launches: []kernelrank.Launch{{Kernel: "piece", Count: count, Grid: [3]uint32{48, 1, 1}, Block: [3]uint32{128, 1, 1},
				Registers: &zero, StaticShared: &zero, FrameBytes: &zero, Follows: follows, Trigger: trigger}},
			Work: kernelrank.Work{ScalarFLOPs: 1 << 20, Derivation: "test"},
		}
	}
	span := kernelrank.Decision{Device: dev, Boundary: kernelrank.Boundary{Kind: kernelrank.DeviceSpan, SubmitGaps: true}}
	sum := kernelrank.Decision{Device: dev, Boundary: kernelrank.Boundary{Kind: kernelrank.KernelSum}}
	rate := kernelrank.Rate{NsPerUnit: 1, Basis: kernelrank.CorpusFit, Note: "test"}
	m := &kernelrank.Model{Product: dev.Product, AllowUnverified: true, Scalar: rate, LaunchFloor: rate, Launch: rate}

	end := chain("end", kernelrank.GraphPDL, kernelrank.TriggerEnd, 16)
	plain := chain("plain", kernelrank.GraphPDL, "", 16)
	body := chain("body", kernelrank.GraphPDL, kernelrank.TriggerBody, 16)
	entry := chain("entry", kernelrank.GraphPDLEarly, kernelrank.TriggerEntry, 16)
	early := chain("early", kernelrank.GraphPDLEarly, "", 16)

	// The two ends say what the boundary kinds already say.
	for _, pair := range [][2]kernelrank.Candidate{{end, plain}, {entry, early}} {
		if v := m.Rank(span, pair[0], pair[1]); v.Class != "identical" {
			t.Errorf("%s against %s: class %q (%s), want identical", pair[0].Name, pair[1].Name, v.Class, v.Reason)
		}
	}
	if v := m.Rank(span, entry, end); !(v.Ratio < 1) || v.Class == "identical" {
		t.Errorf("entry against end: ratio %g class %q, want the entry trigger faster", v.Ratio, v.Class)
	}

	// A trigger in the body is not the end, not the entry, and not
	// another trigger in a body; it is declined by name, at neither
	// end's cost and not at the fitted gap.
	for _, other := range []kernelrank.Candidate{end, plain, entry, body} {
		v := m.Rank(span, body, other)
		if v.Call != kernelrank.Unknown || !strings.Contains(v.Reason, "triggered in the kernel body") {
			t.Errorf("body against %s: %v class %q (%s); want unknown naming the trigger", other.Name, v.Call, v.Class, v.Reason)
		}
	}
	if _, err := m.Predict(span, body); !errors.Is(err, kernelrank.ErrUnknown) {
		t.Errorf("body trigger: %v, want ErrUnknown", err)
	}
	// One such launch among recorded ones is enough.
	one := chain("one in the body", kernelrank.GraphPDL, kernelrank.TriggerEnd, 15)
	one.Launches = append(one.Launches, body.Launches[0])
	one.Launches[1].Count = 1
	if _, err := m.Predict(span, one); !errors.Is(err, kernelrank.ErrUnknown) {
		t.Errorf("one body trigger among 16 launches: %v, want ErrUnknown", err)
	}
	f, err := kernelrank.Extract(kernelrank.LookupDeviceFacts(dev), one, true)
	if err != nil || f.BodyTriggers != 1 || f.BoundaryN != 16 || f.BoundaryNs != 15*448 {
		t.Errorf("one body trigger: %d body triggers, %d boundaries at %g ns, %v; want 1, 16 and %d", f.BodyTriggers, f.BoundaryN, f.BoundaryNs, err, 15*448)
	}
	// A timing that excludes the gaps cannot see where the trigger is.
	if v := m.Rank(sum, body, end); v.Class != "identical" {
		t.Errorf("body against end under a kernel sum: class %q (%s), want identical", v.Class, v.Reason)
	}

	for _, tt := range []struct {
		a, b kernelrank.Candidate
		want string
	}{
		{end, plain, ""},
		{entry, early, ""},
		{end, body, "pdl_trigger"},
		{plain, body, "pdl_trigger"},
		{entry, end, "pdl_trigger"},
		{early, plain, "pdl_trigger"},
		{body, chain("fewer", kernelrank.GraphPDL, kernelrank.TriggerBody, 8), "launch_count"},
		{end, one, "geometry pdl_trigger"},
		{body, one, "geometry pdl_trigger"},
		// A launch on no dependent edge has no trigger to differ by.
		{body, chain("queued", kernelrank.StreamQueued, "", 16), ""},
	} {
		if got := strings.Join(kernelrank.Differences(kernelrank.DeviceFacts{}, tt.a, tt.b), " "); got != tt.want {
			t.Errorf("differences of %s and %s: %q, want %q", tt.a.Name, tt.b.Name, got, tt.want)
		}
	}
}

// TestTriggerRecord checks that a trigger site is one of the three, sits
// on a dependent launch edge, and agrees with the edge's kind.
func TestTriggerRecord(t *testing.T) {
	b, err := os.ReadFile("testdata/synthetic.jsonl")
	if err != nil {
		t.Fatal(err)
	}
	line, _, _ := strings.Cut(string(b), "\n")
	for _, tt := range []struct {
		follows, trigger string
		want             string // empty: accepted
	}{
		{kernelrank.GraphPDL, "", ""},
		{kernelrank.GraphPDL, kernelrank.TriggerEnd, ""},
		{kernelrank.GraphPDL, kernelrank.TriggerBody, ""},
		{kernelrank.GraphPDLEarly, kernelrank.TriggerEntry, ""},
		{kernelrank.GraphPDL, kernelrank.TriggerEntry, "triggered at the entry but follows by graph_pdl"},
		{kernelrank.GraphPDLEarly, kernelrank.TriggerEnd, "triggered at the end but follows by graph_pdl_early"},
		{kernelrank.GraphPDLEarly, kernelrank.TriggerBody, "triggered at the body but follows by graph_pdl_early"},
		{kernelrank.GraphReplay, kernelrank.TriggerEnd, "not a dependent launch edge"},
		{"", kernelrank.TriggerBody, "not a dependent launch edge"},
		{kernelrank.GraphPDL, "middle", "unknown trigger site"},
	} {
		var d map[string]any
		if err := json.Unmarshal([]byte(line), &d); err != nil {
			t.Fatal(err)
		}
		l := d["candidates"].([]any)[0].(map[string]any)["launches"].([]any)[0].(map[string]any)
		if tt.follows != "" {
			l["follows"] = tt.follows
		}
		if tt.trigger != "" {
			l["trigger"] = tt.trigger
		}
		out, err := json.Marshal(d)
		if err != nil {
			t.Fatal(err)
		}
		ds, err := kernelrank.Read(strings.NewReader(string(out)))
		switch {
		case tt.want == "" && err != nil:
			t.Errorf("%s/%s: %v", tt.follows, tt.trigger, err)
		case tt.want == "" && ds[0].Candidates[0].Launches[0].Trigger != tt.trigger:
			t.Errorf("%s/%s: read as %q", tt.follows, tt.trigger, ds[0].Candidates[0].Launches[0].Trigger)
		case tt.want != "" && (err == nil || !strings.Contains(err.Error(), tt.want)):
			t.Errorf("%s/%s: %v; want an error containing %q", tt.follows, tt.trigger, err, tt.want)
		}
	}
}
