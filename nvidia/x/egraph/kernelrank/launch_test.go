package kernelrank_test

import (
	"bufio"
	"crypto/sha256"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/egraph/kernelrank"
)

// gb10Device reads the GB10's measured device facts.
func gb10Device(t *testing.T) kernelrank.Device {
	t.Helper()
	b, err := os.ReadFile("testdata/gb10-device.json")
	if err != nil {
		t.Fatal(err)
	}
	var dev kernelrank.Device
	dec := json.NewDecoder(strings.NewReader(string(b)))
	dec.DisallowUnknownFields()
	if err := dec.Decode(&dev); err != nil {
		t.Fatal(err)
	}
	return dev
}

// launchArms maps each boundary kind to the probe arm it was read from.
var launchArms = map[string]string{
	kernelrank.StreamQueued:      "gap:stream/all/fill/small/80",
	kernelrank.GraphReplay:       "gap:graph/all/fill/small/80",
	kernelrank.GraphPDL:          "gap:gpdl-late/all/fill/small/80",
	kernelrank.GraphPDLEarly:     "gap:gpdl-early/all/fill/small/80",
	kernelrank.Persistent:        "gap:persist-free/all/fill/small/80",
	kernelrank.PersistentBarrier: "gap:persist-barrier/all/fill/small/80",
	kernelrank.HostWait:          "gap:hostsync/all/fill/small/80",
}

// TestLaunchFacts checks the GB10 launch record: every kind but
// [kernelrank.EventWait], which no probe has measured, has a measured
// fact that cites its rows, and where the rows are on this machine the
// digest and each median are recomputed from them.
func TestLaunchFacts(t *testing.T) {
	dev := gb10Device(t)
	facts := kernelrank.LookupDeviceFacts(dev).LaunchNs
	kinds := slices.DeleteFunc(slices.Clone(kernelrank.Follows), func(k string) bool { return k == kernelrank.EventWait })
	if len(facts) != len(kinds) || len(launchArms) != len(kinds) || len(kinds) != len(kernelrank.Follows)-1 {
		t.Fatalf("%d launch facts and %d arms for %d boundary kinds", len(facts), len(launchArms), len(kernelrank.Follows))
	}
	if _, ok := facts[kernelrank.EventWait]; ok {
		t.Errorf("GB10 holds a %s fact; no probe has measured one", kernelrank.EventWait)
	}
	for _, kind := range kinds {
		f := facts[kind]
		if f.Basis != kernelrank.Measured || f.Value <= 0 || len(f.SourceSHA256) != 64 || !strings.Contains(f.Note, launchArms[kind]) {
			t.Errorf("%s: %+v; want a measured value citing its rows and arm %s", kind, f, launchArms[kind])
		}
		if f.Source != facts[kernelrank.StreamQueued].Source || f.SourceSHA256 != facts[kernelrank.StreamQueued].SourceSHA256 {
			t.Errorf("%s cites different rows from the other kinds", kind)
		}
	}
}

// launchRows names the directory holding the launch probe's raw rows
// (n9-00.jsonl to n9-09.jsonl). It has no default: the rows are not in
// the repository.
var launchRows = flag.String("kernelrank.launchrows", "", "directory of the launch probe's raw rows, to recompute the GB10 launch facts")

// TestLaunchFactsRows recomputes the digest and every median of the GB10
// launch record from the raw rows.
func TestLaunchFactsRows(t *testing.T) {
	facts := kernelrank.LookupDeviceFacts(gb10Device(t)).LaunchNs
	if *launchRows == "" {
		t.Skipf("NOT COMPUTED: -kernelrank.launchrows is not set; 0 of %d launch facts recomputed from their rows", len(facts))
	}
	raw, err := filepath.Glob(filepath.Join(*launchRows, "n9-0[0-9].jsonl"))
	if err != nil || len(raw) == 0 {
		t.Fatalf("no n9-0[0-9].jsonl in %s: %v", *launchRows, err)
	}
	slices.Sort(raw)
	h := sha256.New()
	samples := make(map[string][]int64)
	for _, name := range raw {
		b, err := os.ReadFile(name)
		if err != nil {
			t.Fatal(err)
		}
		h.Write(b)
		sc := bufio.NewScanner(strings.NewReader(string(b)))
		sc.Buffer(nil, 1<<20)
		for sc.Scan() {
			var row struct {
				Arm  string `json:"arm"`
				Null bool   `json:"null"`
				Ns   int64  `json:"ns"`
			}
			if err := json.Unmarshal(sc.Bytes(), &row); err != nil {
				t.Fatal(err)
			}
			if !row.Null {
				samples[row.Arm] = append(samples[row.Arm], row.Ns)
			}
		}
	}
	if got := fmt.Sprintf("%x", h.Sum(nil)); got != facts[kernelrank.StreamQueued].SourceSHA256 {
		t.Fatalf("raw rows digest %s, record cites %s", got, facts[kernelrank.StreamQueued].SourceSHA256)
	}
	for _, kind := range kernelrank.Follows {
		ns := samples[launchArms[kind]]
		slices.Sort(ns)
		if len(ns) != 20 {
			t.Errorf("%s: %d samples of %s, want 20", kind, len(ns), launchArms[kind])
			continue
		}
		if med := float64(ns[9]+ns[10]) / 2; med != facts[kind].Value {
			t.Errorf("%s: recorded %g ns, rows give a median of %g", kind, facts[kind].Value, med)
		}
	}
	t.Logf("%d of %d values recomputed from %d raw files", len(facts), len(facts), len(raw))
}

// TestLaunchBoundary checks that a launch is priced by how it follows the
// work before it, from the device's record of that boundary and nothing
// else.
func TestLaunchBoundary(t *testing.T) {
	dev := gb10Device(t)
	zero := 0
	chain := func(kind string) kernelrank.Candidate {
		return kernelrank.Candidate{
			Name: "chain " + kind,
			Launches: []kernelrank.Launch{{Kernel: "piece", Count: 16, Grid: [3]uint32{48, 1, 1}, Block: [3]uint32{128, 1, 1},
				Registers: &zero, StaticShared: &zero, FrameBytes: &zero, Follows: kind}},
			Work: kernelrank.Work{ScalarFLOPs: 1 << 20, Derivation: "test"},
		}
	}
	span := kernelrank.Decision{Device: dev, Boundary: kernelrank.Boundary{Kind: kernelrank.DeviceSpan, SubmitGaps: true}}
	sum := kernelrank.Decision{Device: dev, Boundary: kernelrank.Boundary{Kind: kernelrank.KernelSum}}
	rate := kernelrank.Rate{NsPerUnit: 1, Basis: kernelrank.CorpusFit, Note: "test"}
	m := &kernelrank.Model{Product: dev.Product, AllowUnverified: true, Scalar: rate, LaunchFloor: rate}
	ns := func(d kernelrank.Decision, kind string) float64 {
		t.Helper()
		v, err := m.Predict(d, chain(kind))
		if err != nil {
			t.Fatalf("%s: %v", kind, err)
		}
		return v
	}

	// 16 boundaries at each kind's recorded cost, over the same work.
	base := ns(sum, kernelrank.StreamQueued)
	for kind, want := range map[string]float64{
		kernelrank.StreamQueued: 16 * 736, kernelrank.GraphReplay: 16 * 608, kernelrank.GraphPDL: 16 * 448,
		kernelrank.GraphPDLEarly: 16 * 336, kernelrank.Persistent: 16 * 64, kernelrank.PersistentBarrier: 16 * 448,
		kernelrank.HostWait: 16 * 6768,
	} {
		if got := ns(span, kind) - base; got != want {
			t.Errorf("%s: boundaries cost %g ns, want %g", kind, got, want)
		}
		// A timing that excludes the gaps cannot see the kind.
		if got := ns(sum, kind); got != base {
			t.Errorf("%s under a kernel sum: %g ns, want %g", kind, got, base)
		}
	}

	// A persistent kernel whose blocks wait on a flag costs what a PDL
	// edge costs: launch overhead alone is no reason to prefer it.
	if v := m.Rank(span, chain(kernelrank.PersistentBarrier), chain(kernelrank.GraphPDL)); v.Class != "identical" || v.Call != kernelrank.Benchmark {
		t.Errorf("persistent with a barrier against a PDL edge: %v class %q, want benchmark and identical", v.Call, v.Class)
	}
	if v := m.Rank(span, chain(kernelrank.HostWait), chain(kernelrank.StreamQueued)); !(v.Ratio > 1) || v.Class == "identical" {
		t.Errorf("host wait against a queued stream: ratio %g class %q, want the host wait slower", v.Ratio, v.Class)
	}
	if v := m.Rank(sum, chain(kernelrank.HostWait), chain(kernelrank.StreamQueued)); v.Class != "identical" {
		t.Errorf("host wait against a queued stream under a kernel sum: class %q, want identical", v.Class)
	}

	// A kind the device has no record for is declined, by name; the cost
	// of another kind is not borrowed, and neither is the fitted gap.
	m.Launch = kernelrank.Rate{NsPerUnit: 9000, Basis: kernelrank.CorpusFit, Note: "test"}
	bare := span
	bare.Device.Facts = map[string]kernelrank.Fact{}
	for k, f := range dev.Facts {
		if k != kernelrank.FactLaunchNs+kernelrank.GraphPDL {
			bare.Device.Facts[k] = f
		}
	}
	if _, err := m.Predict(bare, chain(kernelrank.GraphPDL)); !errors.Is(err, kernelrank.ErrUnknown) || !strings.Contains(err.Error(), "launch_ns:graph_pdl") {
		t.Errorf("kind with no record: %v, want ErrUnknown naming launch_ns:graph_pdl", err)
	}
	if _, err := m.Predict(bare, chain(kernelrank.StreamQueued)); err != nil {
		t.Errorf("kind with a record beside one without: %v", err)
	}
	if v, err := m.Predict(sum, chain(kernelrank.GraphPDL)); err != nil || v != base {
		t.Errorf("kind with no record under a kernel sum: %g, %v; want %g", v, err, base)
	}
	// A datasheet figure for a boundary is used only when unverified
	// facts are allowed.
	sheet := span
	sheet.Device.Facts = map[string]kernelrank.Fact{kernelrank.FactLaunchNs + kernelrank.GraphPDL: {Value: 3000, Basis: kernelrank.Unverified, Note: "test"}}
	strict := *m
	strict.AllowUnverified = false
	if _, err := strict.Predict(sheet, chain(kernelrank.GraphPDL)); !errors.Is(err, kernelrank.ErrUnknown) {
		t.Errorf("unverified boundary cost under a strict model: %v, want ErrUnknown", err)
	}

	// A launch that does not say how it follows is priced at the fitted
	// gap, as before, and a recorded kind does not use that rate.
	if got := ns(span, "") - base; got != 16*9000 {
		t.Errorf("launches of no stated kind: gaps cost %g ns, want %d", got, 16*9000)
	}
	if got := ns(span, kernelrank.StreamQueued) - base; got != 16*736 {
		t.Errorf("stream-queued launches beside a fitted gap: %g ns, want %d", got, 16*736)
	}
	half := chain(kernelrank.StreamQueued)
	half.Launches[0].Count = 8
	half.Launches = append(half.Launches, half.Launches[0])
	half.Launches[1].Follows = ""
	if v, err := m.Predict(span, half); err != nil || v-base != 8*736+8*9000 {
		t.Errorf("8 queued and 8 unstated launches: %g ns over the work, %v; want %d", v-base, err, 8*736+8*9000)
	}
}

// TestCalibrateLaunchGap checks that the fitted launch gap is taken only
// from launches that do not say how they follow: one with a recorded
// boundary is priced from the device's record and would skew the fit.
func TestCalibrateLaunchGap(t *testing.T) {
	dev := gb10Device(t)
	zero := 0
	cand := func(name string, launches int, follows string, ns int64) kernelrank.Candidate {
		return kernelrank.Candidate{
			Name: name, Split: kernelrank.Fit,
			Launches: []kernelrank.Launch{{Kernel: "piece", Count: launches, Grid: [3]uint32{48, 1, 1}, Block: [3]uint32{128, 1, 1},
				Registers: &zero, StaticShared: &zero, FrameBytes: &zero, Follows: follows}},
			Work:    kernelrank.Work{ScalarFLOPs: 1 << 20, Derivation: "test"},
			Samples: []kernelrank.Sample{{Ns: ns}, {Ns: ns}, {Ns: ns}},
		}
	}
	// The kernel sums give a launch floor of 260 ns (1040 ns over four
	// launches) under 1000 ns of work, so a span of n launches of no
	// stated kind leaves (1000 + 500n) - 260n - 1000 = 240n ns of gap.
	ds := []kernelrank.Decision{
		{ID: "sum", Experiment: "sum", Device: dev, Boundary: kernelrank.Boundary{Kind: kernelrank.KernelSum},
			Candidates: []kernelrank.Candidate{cand("one", 1, "", 1000), cand("four", 4, "", 1040)}},
		{ID: "span", Experiment: "span", Device: dev, Boundary: kernelrank.Boundary{Kind: kernelrank.DeviceSpan, SubmitGaps: true},
			Candidates: []kernelrank.Candidate{
				cand("two", 2, "", 1000+2*500),
				cand("four", 4, "", 1000+4*500),
				cand("host", 4, kernelrank.HostWait, 1040+4*6768),
			}},
	}
	// A candidate that states the kind of only some of its launches is
	// not fitted either: its residual is not all gap.
	mixed := cand("mixed", 2, "", 1040+2*500+2*6768)
	mixed.Launches = append(mixed.Launches, mixed.Launches[0])
	mixed.Launches[1].Follows = kernelrank.HostWait
	ds[1].Candidates = append(ds[1].Candidates, mixed)
	m := kernelrank.Calibrate(dev.Product, ds, true)
	if !strings.Contains(m.Launch.Note, "2 fit candidates") || math.Abs(m.Launch.NsPerUnit-240) > 1e-6 {
		t.Errorf("launch gap %+v; want 240 ns from the 2 candidates of no stated kind", m.Launch)
	}
}

// TestCalibrateRecordedBoundary checks that a candidate timed with its
// submission gaps is fitted when the device records what each of its
// boundaries costs: a corpus timed only as graph replays gave no rate at
// all, and a held-out candidate on it was declined.
func TestCalibrateRecordedBoundary(t *testing.T) {
	dev := gb10Device(t)
	bare := dev
	bare.Facts = map[string]kernelrank.Fact{}
	for k, f := range dev.Facts {
		if k != kernelrank.FactLaunchNs+kernelrank.GraphPDL {
			bare.Facts[k] = f
		}
	}
	zero := 0
	cand := func(name string, launches int, follows string, frame int, ns int64) kernelrank.Candidate {
		return kernelrank.Candidate{
			Name: name, Split: kernelrank.Fit,
			Launches: []kernelrank.Launch{{Kernel: "piece", Count: launches, Grid: [3]uint32{48, 1, 1}, Block: [3]uint32{128, 1, 1},
				Registers: &zero, StaticShared: &zero, FrameBytes: &frame, Follows: follows}},
			Work:    kernelrank.Work{ScalarFLOPs: 1 << 20, Derivation: "test"},
			Samples: []kernelrank.Sample{{Ns: ns}, {Ns: ns}, {Ns: ns}},
		}
	}
	span := kernelrank.Boundary{Kind: kernelrank.DeviceSpan, SubmitGaps: true}
	replay := kernelrank.Decision{ID: "replay", Experiment: "replay", Device: dev, Boundary: span,
		Candidates: []kernelrank.Candidate{
			// 1000 ns of work; 260 ns a launch; 608 ns a replay boundary;
			// a 49152-byte frame at 1/16 ns a byte.
			cand("one", 1, kernelrank.GraphReplay, 0, 1000+608),
			cand("four", 4, kernelrank.GraphReplay, 0, 1040+4*608),
			cand("frame", 1, kernelrank.GraphReplay, 8, 1000+608+3072),
		}}
	held := cand("held", 2, kernelrank.GraphPDL, 0, 0)
	held.Split = kernelrank.HeldOut
	const want = 1000 + 2*260 + 2*448

	m := kernelrank.Calibrate(dev.Product, []kernelrank.Decision{replay}, true)
	if m.Scalar.NsPerUnit != 1000.0/(1<<20) || !strings.Contains(m.Scalar.Note, "replay/one") {
		t.Errorf("scalar rate %+v; want 1000 ns over 2^20 from replay/one", m.Scalar)
	}
	if m.LaunchFloor.NsPerUnit != 260 || !strings.Contains(m.LaunchFloor.Note, "replay/four") {
		t.Errorf("launch floor %+v; want 260 ns from replay/four", m.LaunchFloor)
	}
	if m.Local.NsPerUnit != 1.0/16 {
		t.Errorf("local frame rate %+v; want 1/16 ns a byte", m.Local)
	}
	if m.Launch.Basis != "" {
		t.Errorf("launch gap %+v; want none, since every launch states its kind", m.Launch)
	}
	if v, err := m.Predict(replay, held); err != nil || v != want {
		t.Errorf("held-out candidate: %g, %v; want %d", v, err, want)
	}

	// Candidates that must stay out of the fits, each faster than any
	// above if its time were read as work.
	for _, tt := range []struct {
		name string
		d    kernelrank.Decision
	}{
		{"a launch of no stated kind", kernelrank.Decision{ID: "x", Experiment: "x", Device: dev, Boundary: span,
			Candidates: []kernelrank.Candidate{cand("loose", 1, "", 0, 900)}}},
		{"a kind the device has no record for", kernelrank.Decision{ID: "x", Experiment: "x", Device: bare, Boundary: span,
			Candidates: []kernelrank.Candidate{cand("unrecorded", 1, kernelrank.GraphPDL, 0, 900)}}},
		{"a time shorter than its boundaries", kernelrank.Decision{ID: "x", Experiment: "x", Device: dev, Boundary: span,
			Candidates: []kernelrank.Candidate{cand("short", 4, kernelrank.HostWait, 0, 20000)}}},
	} {
		m := kernelrank.Calibrate(dev.Product, []kernelrank.Decision{replay, tt.d}, true)
		if m.Scalar.NsPerUnit != 1000.0/(1<<20) || m.LaunchFloor.NsPerUnit != 260 {
			t.Errorf("%s: scalar %+v, launch floor %+v; want them unchanged", tt.name, m.Scalar, m.LaunchFloor)
		}
	}
	alone := kernelrank.Calibrate(dev.Product, []kernelrank.Decision{{ID: "x", Experiment: "x", Device: dev, Boundary: span,
		Candidates: []kernelrank.Candidate{cand("loose", 1, "", 0, 900)}}}, true)
	if _, err := alone.Predict(replay, held); !errors.Is(err, kernelrank.ErrUnknown) {
		t.Errorf("fit on a launch of no stated kind alone: %v; want ErrUnknown", err)
	}

	// A timing that excludes the gaps has nothing to take out, whatever
	// its launches say.
	sum := kernelrank.Decision{ID: "sum", Experiment: "sum", Device: dev, Boundary: kernelrank.Boundary{Kind: kernelrank.KernelSum},
		Candidates: []kernelrank.Candidate{cand("queued", 1, kernelrank.StreamQueued, 0, 1000)}}
	if m := kernelrank.Calibrate(dev.Product, []kernelrank.Decision{sum}, true); m.Scalar.NsPerUnit != 1000.0/(1<<20) {
		t.Errorf("kernel sum of a queued launch: scalar %+v; want 1000 ns over 2^20", m.Scalar)
	}
}
