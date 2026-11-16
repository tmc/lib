package rank

import (
	"encoding/json"
	"slices"
	"strings"
	"testing"
)

// reportedProduct is a product cudadevicetable knows only from an outside
// report.
const reportedProduct = "GB300 Max-Q"

// reportedDecision returns an invented decision on reportedProduct whose
// device record holds facts. One candidate reads its working set twice,
// so its split between DRAM and L2 reads the L2 capacity.
func reportedDecision(t *testing.T, facts map[string]Fact) Decision {
	t.Helper()
	zero := 0
	cand := func(name string, grid uint32, read int64) Candidate {
		return Candidate{Name: name, Split: HeldOut,
			Launches: []Launch{{Kernel: "k", Count: 1, Grid: [3]uint32{grid, 1, 1}, Block: [3]uint32{256, 1, 1}, Registers: &zero, StaticShared: &zero, FrameBytes: &zero}},
			Work:     Work{ReadBytes: read, WorkingSetBytes: 1 << 20, ScalarFLOPs: 1 << 20, Access: Sweep, Derivation: "invented"},
			Samples:  []Sample{{Ns: 1000, Marking: Synthetic}}}
	}
	d := Decision{Schema: Schema, ID: "reported", Experiment: "reported", Workload: Workload{Label: "invented"},
		Device:    Device{Product: reportedProduct, Arch: "sm_103a", Driver: "none", Marking: Synthetic, Facts: facts},
		Toolchain: Toolchain{Compiler: "none", Flags: "none", Marking: Synthetic},
		Boundary:  Boundary{Kind: KernelSum, Method: "invented", Marking: Synthetic},
		Provenance: Provenance{Custody: SyntheticStand, Source: "invented in this test", Date: "2026-11-12", Contention: "none: no device",
			Waived: []string{NeedRepeats, NeedInterleaved, NeedCapture, NeedSource, NeedResidency, NeedStalls}},
		Candidates: []Candidate{cand("once", 152, 1<<20), cand("twice", 76, 2<<20)}}
	if err := d.Validate(); err != nil {
		t.Fatal(err)
	}
	return d
}

func reportedModel() *Model {
	// The product's residency limits are a datasheet's, so pricing it
	// at all takes AllowUnverified. That is separate from what is
	// tested here.
	return &Model{Product: reportedProduct, AllowUnverified: true,
		DRAM:   Rate{NsPerUnit: 0.01, Basis: CorpusFit, Note: "invented"},
		L2:     Rate{NsPerUnit: 0.001, Basis: CorpusFit, Note: "invented"},
		Scalar: Rate{NsPerUnit: 0.0001, Basis: CorpusFit, Note: "invented"},
		Bands:  map[string]Band{"dram|dram|coverage": {Log: 0.01, Pairs: MinBandPairs}}}
}

// TestTableFactsCarryTheSource checks that a device row reaches a
// decision's device record on the basis the table holds it on.
func TestTableFactsCarryTheSource(t *testing.T) {
	facts, err := TableFacts(reportedProduct)
	if err != nil {
		t.Fatal(err)
	}
	for name, want := range map[string]float64{FactSMCount: 152, FactL2Bytes: 135266304, FactMemoryBytes: 298013687808} {
		f := facts[name]
		if f.Value != want || f.Basis != Reported || !strings.Contains(f.Note, "reported by an outside user, 2026-11-12") {
			t.Errorf("%s = %+v, want %v, reported, with the table's note of the report", name, f, want)
		}
	}
	if len(facts) != 3 {
		t.Errorf("%d facts, want 3", len(facts))
	}
	// The basis survives the corpus encoding and validation.
	d := reportedDecision(t, facts)
	js, err := json.Marshal(d)
	if err != nil {
		t.Fatal(err)
	}
	var back Decision
	if err := json.Unmarshal(js, &back); err != nil {
		t.Fatal(err)
	}
	if err := back.Validate(); err != nil {
		t.Error(err)
	}
	if got := back.Device.Facts[FactSMCount].Basis; got != Reported || !strings.Contains(string(js), `"basis":"reported"`) {
		t.Errorf("after a round trip the SM count is %q, want reported", got)
	}

	// A product the table probed is not reported, and one it does not
	// know is an error.
	probed, err := TableFacts("GB10")
	if err != nil {
		t.Fatal(err)
	}
	if f := probed[FactSMCount]; f.Basis != Probed || f.Value != 48 {
		t.Errorf("GB10 SM count = %+v, want 48 probed", f)
	}
	for name, f := range probed {
		if f.Basis == Reported {
			t.Errorf("GB10 %s is reported", name)
		}
	}
	if _, err := TableFacts("no such product"); err == nil {
		t.Error("TableFacts of an unknown product: no error")
	}
	// A value the table does not know is no fact, not a zero.
	rubin, err := TableFacts("Rubin")
	if err != nil {
		t.Fatal(err)
	}
	if f, ok := rubin[FactMemoryBytes]; ok {
		t.Errorf("Rubin memory = %+v; the table does not know it", f)
	}
	if f := rubin[FactSMCount]; f.Basis != Unverified || f.Value != 224 {
		t.Errorf("Rubin SM count = %+v, want 224 unverified", f)
	}
}

// TestReportedReachesPricedOutputs checks that a time and a call priced
// from reported device facts name them, each fact only where it was read,
// and that a fact the record holds on a better basis is not named.
func TestReportedReachesPricedOutputs(t *testing.T) {
	facts, err := TableFacts(reportedProduct)
	if err != nil {
		t.Fatal(err)
	}
	m := reportedModel()
	prefixes := func(rs []string) []string {
		var out []string
		for _, r := range rs {
			name, note, _ := strings.Cut(r, ": ")
			if !strings.Contains(note, "reported by an outside user") {
				t.Errorf("%s: note %q does not cite the report", name, note)
			}
			out = append(out, name)
		}
		return out
	}

	d := reportedDecision(t, facts)
	once, err := m.Price(d, d.Candidates[0])
	if err != nil {
		t.Fatal(err)
	}
	if got, want := prefixes(once.Reported), []string{FactMemoryBytes, FactSMCount}; !slices.Equal(got, want) {
		t.Errorf("once: rests on reported %v, want %v", got, want)
	}
	twice, err := m.Price(d, d.Candidates[1])
	if err != nil {
		t.Fatal(err)
	}
	all := []string{FactL2Bytes, FactMemoryBytes, FactSMCount}
	if got := prefixes(twice.Reported); !slices.Equal(got, all) {
		t.Errorf("twice: rests on reported %v, want %v", got, all)
	}
	if s := twice.String(); !strings.Contains(s, "rests on reported l2_bytes: ") || !strings.Contains(s, "reported by an outside user") {
		t.Errorf("price prints as %q, without its reported facts", s)
	}
	if ns, err := m.Predict(d, d.Candidates[1]); err != nil || ns != twice.Ns || ns <= 0 {
		t.Errorf("Predict = %v, %v; Price gave %v", ns, err, twice.Ns)
	}

	// The call on the pair rests on what either candidate read.
	v := m.Rank(d, d.Candidates[0], d.Candidates[1])
	if v.Call != PickFirst && v.Call != PickSecond {
		t.Fatalf("call %v (%s), want a pick", v.Call, v.Reason)
	}
	if got := prefixes(v.Reported); !slices.Equal(got, all) {
		t.Errorf("verdict rests on reported %v, want %v", got, all)
	}
	if got := prefixes(m.Rank(d, d.Candidates[1], d.Candidates[0]).Reported); !slices.Equal(got, all) {
		t.Errorf("verdict on the reversed pair rests on reported %v, want %v", got, all)
	}
	if s := (PairResult{Decision: d.ID, First: "once", Second: "twice", Verdict: v}).String(); !strings.Contains(s, "rests on reported l2_bytes: ") {
		t.Errorf("pair prints as %q, without its reported facts", s)
	}

	// With no facts in the record the SM count still comes from the
	// table, reported; nothing else is read.
	bare := reportedDecision(t, nil)
	if dev := LookupDeviceFacts(bare.Device); dev.SMs.Basis != Reported || dev.SMs.Value != 152 {
		t.Errorf("table SM count = %+v, want 152 reported", dev.SMs)
	}
	p, err := m.Price(bare, bare.Candidates[0])
	if err != nil {
		t.Fatal(err)
	}
	if got, want := prefixes(p.Reported), []string{FactSMCount}; !slices.Equal(got, want) {
		t.Errorf("bare record: rests on reported %v, want %v", got, want)
	}

	// Control: the same numbers held by the record as probed are not
	// reported, and the price is the same.
	held := make(map[string]Fact)
	for name, f := range facts {
		held[name] = Fact{Value: f.Value, Basis: Probed, Note: "invented: as if read from the device"}
	}
	hd := reportedDecision(t, held)
	hp, err := m.Price(hd, hd.Candidates[1])
	if err != nil {
		t.Fatal(err)
	}
	if len(hp.Reported) != 0 || strings.Contains(hp.String(), "reported") || hp.Ns != twice.Ns {
		t.Errorf("probed record: price %v rests on reported %v; want none and %v ns", hp, hp.Reported, twice.Ns)
	}
	if v := m.Rank(hd, hd.Candidates[0], hd.Candidates[1]); len(v.Reported) != 0 {
		t.Errorf("probed record: verdict rests on reported %v", v.Reported)
	}
}

// TestReportedBasisRank checks where a reported number stands: over a
// datasheet figure, under a fit and a reading, and usable without leave
// to use unverified numbers.
func TestReportedBasisRank(t *testing.T) {
	order := []Basis{"", Unverified, Reported, CorpusFit, Probed, Measured}
	for i := 1; i < len(order); i++ {
		if order[i-1].rank() >= order[i].rank() {
			t.Errorf("%q ranks at or above %q", order[i-1], order[i])
		}
	}
	if !Reported.valid() || !usable(Reported, false) || usable(Unverified, false) {
		t.Errorf("reported valid %v usable %v; unverified usable %v", Reported.valid(), usable(Reported, false), usable(Unverified, false))
	}
	// The table's reported SM count replaces a record's datasheet
	// figure and yields to a record's probed one.
	for _, tt := range []struct {
		basis Basis
		want  float64
	}{{Unverified, 152}, {Probed, 150}} {
		dev := LookupDeviceFacts(Device{Product: reportedProduct, Arch: "sm_103a",
			Facts: map[string]Fact{FactSMCount: {Value: 150, Basis: tt.basis, Note: "invented"}}})
		if dev.SMs.Value != tt.want {
			t.Errorf("record SM count on basis %s: used %v, want %v", tt.basis, dev.SMs.Value, tt.want)
		}
	}
}
