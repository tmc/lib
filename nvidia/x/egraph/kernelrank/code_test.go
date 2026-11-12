package kernelrank_test

import (
	"bufio"
	"crypto/sha256"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"os"
	"slices"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/egraph/kernelrank"
)

// TestCodeFacts checks the GB10's instruction-cache bounds: both are
// measured and cite the same rows.
func TestCodeFacts(t *testing.T) {
	facts := kernelrank.LookupDeviceFacts(gb10Device(t))
	clean, over := facts.CodeClean, facts.CodePenalized
	if clean.Basis != kernelrank.Measured || over.Basis != kernelrank.Measured || clean.Value != 126848 || over.Value != 131072 ||
		clean.Source != over.Source || clean.SourceSHA256 != over.SourceSHA256 || len(clean.SourceSHA256) != 64 {
		t.Fatalf("code bounds %+v and %+v; want measured 126848 and 131072 citing the same rows", clean, over)
	}
}

// kneeRows names the file of the instruction-cache knee probe's raw rows.
// It has no default: the rows are not in the repository.
var kneeRows = flag.String("kernelrank.kneerows", "", "file of the instruction-cache knee probe's raw rows, to recompute the GB10 code bounds")

// TestCodeFactsRows recomputes, from the raw rows, the digest and the two
// ratios the GB10's code bounds rest on.
func TestCodeFactsRows(t *testing.T) {
	facts := kernelrank.LookupDeviceFacts(gb10Device(t))
	clean, over := facts.CodeClean, facts.CodePenalized
	if *kneeRows == "" {
		t.Skip("NOT COMPUTED: -kernelrank.kneerows is not set; 0 of 2 code bounds recomputed from their rows")
	}
	b, err := os.ReadFile(*kneeRows)
	if err != nil {
		t.Fatal(err)
	}
	if got := fmt.Sprintf("%x", sha256.Sum256(b)); got != clean.SourceSHA256 {
		t.Fatalf("raw rows digest %s, record cites %s", got, clean.SourceSHA256)
	}
	samples := make(map[string][]float64)
	bytes := make(map[string]float64)
	sc := bufio.NewScanner(strings.NewReader(string(b)))
	sc.Buffer(nil, 1<<20)
	for sc.Scan() {
		var row struct {
			Arm       string  `json:"arm"`
			Ns        float64 `json:"ns"`
			CodeBytes float64 `json:"code_bytes"`
		}
		if err := json.Unmarshal(sc.Bytes(), &row); err != nil {
			t.Fatal(err)
		}
		samples[row.Arm] = append(samples[row.Arm], row.Ns)
		bytes[row.Arm] = row.CodeBytes
	}
	med := func(arm string) float64 {
		ns := samples[arm]
		if len(ns) != 12 {
			t.Fatalf("%s: %d samples, want 12", arm, len(ns))
		}
		slices.Sort(ns)
		return (ns[5] + ns[6]) / 2
	}
	ratio := func(pair string) float64 { return med(pair+"/alt") / (med(pair+"/soloA") + med(pair+"/soloB")) }
	if r := ratio("62+62"); bytes["62+62/alt"] != clean.Value || r > 1.005 {
		t.Errorf("clean bound: %g bytes run at %.4f of alone; the record says %g bytes with no penalty", bytes["62+62/alt"], r, clean.Value)
	}
	if r := ratio("64+64"); bytes["64+64/alt"] != over.Value || r < 1.1 {
		t.Errorf("penalized bound: %g bytes run at %.4f of alone; the record says %g bytes pay a penalty", bytes["64+64/alt"], r, over.Value)
	}
	// Nothing smaller than the clean bound pays, and nothing larger than
	// the penalized bound among the alternating arms of equal blocks is
	// free: the bounds are not contradicted by their own rows.
	for _, pair := range []string{"16+32", "58+58", "60+60", "61+61"} {
		if r := ratio(pair); r > 1.005 {
			t.Errorf("%s (%g bytes, under the clean bound) runs at %.4f of alone", pair, bytes[pair+"/alt"], r)
		}
	}
	for _, pair := range []string{"65+65", "66+66"} {
		if r := ratio(pair); r < 1.1 {
			t.Errorf("%s (%g bytes, over the penalized bound) runs at %.4f of alone", pair, bytes[pair+"/alt"], r)
		}
	}
	t.Logf("2 of 2 bounds recomputed from %s", *kneeRows)
}

// TestCodeTerm checks how a candidate's kernel text is judged against the
// knee and what the model does with the answer.
func TestCodeTerm(t *testing.T) {
	dev := gb10Device(t)
	dev.Facts[kernelrank.FactL2Bytes] = kernelrank.Fact{Value: 24 << 20, Basis: kernelrank.Unverified, Note: "test"}
	facts := kernelrank.LookupDeviceFacts(dev)
	zero := 0
	type kernel struct {
		name  string
		bytes int // 0: not recorded
	}
	cand := func(group int, kernels ...kernel) kernelrank.Candidate {
		c := kernelrank.Candidate{Work: kernelrank.Work{ScalarFLOPs: 1 << 20, Derivation: "test"}}
		for _, k := range kernels {
			l := kernelrank.Launch{Kernel: k.name, Count: 1, Grid: [3]uint32{48, 1, 1}, Block: [3]uint32{128, 1, 1},
				Registers: &zero, StaticShared: &zero, FrameBytes: &zero}
			if k.bytes > 0 {
				l.CodeBytes = &k.bytes
			}
			c.Launches = append(c.Launches, l)
		}
		if group > 0 {
			c.Structure = &kernelrank.Structure{GroupCodeBytes: &group}
		}
		return c
	}
	for _, tt := range []struct {
		name  string
		c     kernelrank.Candidate
		state string
		bytes int
		exact bool
	}{
		{"no code bytes", cand(0, kernel{"a", 0}), kernelrank.CodeUnknown, 0, false},
		{"one launch without code bytes", cand(0, kernel{"a", 1000}, kernel{"b", 0}), kernelrank.CodeUnknown, 0, false},
		{"small kernel", cand(0, kernel{"a", 40000}), kernelrank.CodeClear, 40000, false},
		{"two kernels under the bound together", cand(0, kernel{"a", 60000}, kernel{"b", 60000}), kernelrank.CodeClear, 120000, false},
		{"one kernel launched twice counts once", cand(0, kernel{"a", 100000}, kernel{"a", 100000}), kernelrank.CodeClear, 100000, false},
		{"at the clean bound", cand(0, kernel{"a", 126848}), kernelrank.CodeClear, 126848, false},
		// The whole text is an upper bound: it cannot convict.
		{"two kernels over the bound together", cand(0, kernel{"a", 100000}, kernel{"b", 100000}), kernelrank.CodeUnknown, 200000, false},
		{"large kernel, placement unknown", cand(0, kernel{"a", 302000}), kernelrank.CodeUnknown, 302000, false},
		// What one group executes decides, whatever the kernel holds.
		{"large kernel, one group runs a small stage", cand(40000, kernel{"a", 302000}), kernelrank.CodeClear, 40000, true},
		{"group between the bounds", cand(129024, kernel{"a", 302000}), kernelrank.CodeUnknown, 129024, true},
		{"group at the penalized bound", cand(131072, kernel{"a", 302000}), kernelrank.CodeOver, 131072, true},
		{"group past the knee, kernels unrecorded", cand(160000, kernel{"a", 0}), kernelrank.CodeOver, 160000, true},
	} {
		f, err := kernelrank.Extract(facts, tt.c, true)
		if err != nil {
			t.Fatalf("%s: %v", tt.name, err)
		}
		if f.Code != tt.state || f.CodeBytes != tt.bytes || f.CodeExact != tt.exact {
			t.Errorf("%s: %s, %d bytes, exact %v; want %s, %d, %v", tt.name, f.Code, f.CodeBytes, f.CodeExact, tt.state, tt.bytes, tt.exact)
		}
	}

	// A device with no record of a knee judges nothing, and one with
	// only half the record does not either.
	for name, drop := range map[string][]string{
		"no bounds":          {kernelrank.FactCodeCleanBlockBytes, kernelrank.FactCodePenalizedBlockBytes},
		"no clean bound":     {kernelrank.FactCodeCleanBlockBytes},
		"no penalized bound": {kernelrank.FactCodePenalizedBlockBytes},
	} {
		bare := kernelrank.Device{Product: dev.Product, Arch: dev.Arch, Facts: map[string]kernelrank.Fact{}}
		for k, f := range dev.Facts {
			if !slices.Contains(drop, k) {
				bare.Facts[k] = f
			}
		}
		if f, err := kernelrank.Extract(kernelrank.LookupDeviceFacts(bare), cand(160000, kernel{"a", 302000}), true); err != nil || f.Code != "" {
			t.Errorf("%s: state %q, %v; want none", name, f.Code, err)
		}
	}

	rate := kernelrank.Rate{NsPerUnit: 1, Basis: kernelrank.CorpusFit, Note: "test"}
	m := &kernelrank.Model{Product: dev.Product, AllowUnverified: true, Scalar: rate, LaunchFloor: rate}
	d := kernelrank.Decision{Device: dev, Boundary: kernelrank.Boundary{Kind: kernelrank.KernelSum}}
	small, silent := cand(0, kernel{"a", 40000}), cand(0, kernel{"a", 0})
	over, between, bound := cand(160000, kernel{"a", 302000}), cand(129024, kernel{"a", 302000}), cand(0, kernel{"a", 302000})

	// Predict prices what it can show to be clear, and a record that is
	// silent; it declines the rest and says which case it is.
	for _, c := range []kernelrank.Candidate{small, silent, cand(40000, kernel{"a", 302000})} {
		if v, err := m.Predict(d, c); err != nil || v != 1<<20 {
			t.Errorf("priceable candidate: %g, %v; want %d", v, err, 1<<20)
		}
	}
	for want, c := range map[string]kernelrank.Candidate{
		"pays a penalty from 131072":             over,
		"between the 126848 measured clean":      between,
		"does not say how much one SM group":     bound,
		"more than the L2 capacity of other tra": cold(small, 64<<20),
	} {
		if _, err := m.Predict(d, c); !errors.Is(err, kernelrank.ErrUnknown) || !strings.Contains(err.Error(), want) {
			t.Errorf("Predict: %v; want ErrUnknown containing %q", err, want)
		}
	}
	// Text that last ran within the L2 capacity of traffic is not cold.
	if v, err := m.Predict(d, cold(small, 1<<20)); err != nil || v != 1<<20 {
		t.Errorf("reuse distance under L2: %g, %v", v, err)
	}
	// A reuse distance cannot be judged without the L2 capacity.
	noL2 := d
	noL2.Device.Facts = map[string]kernelrank.Fact{}
	if _, err := m.Predict(noL2, cold(small, 64<<20)); !errors.Is(err, kernelrank.ErrUnknown) || !strings.Contains(err.Error(), "L2 capacity") {
		t.Errorf("reuse distance with no L2 record: %v", err)
	}

	// Rank: the same work is identical only when the text stands the
	// same and clear; otherwise the pair is a class of its own.
	for _, tt := range []struct {
		name   string
		a, b   kernelrank.Candidate
		suffix string
	}{
		{"both clear", small, cand(0, kernel{"a", 50000}), ""},
		{"both silent", silent, silent, ""},
		{"clear against over", small, over, "|code"},
		{"clear against silent", small, silent, "|code"},
		{"clear against an upper bound past the clean size", small, bound, "|code"},
		{"both over", over, over, "|code"},
		{"hot against cold", small, cold(small, 64<<20), "|cold"},
		{"over and cold against clear", small, cold(over, 64<<20), "|code|cold"},
	} {
		v := m.Rank(d, tt.a, tt.b)
		want := "scalar|scalar" + tt.suffix
		if tt.suffix == "" {
			want = "identical"
		}
		if v.Class != want {
			t.Errorf("%s: class %q, want %q", tt.name, v.Class, want)
		}
		if tt.suffix != "" && v.Call != kernelrank.Unknown {
			t.Errorf("%s: %v with no band for the class", tt.name, v.Call)
		}
	}
}

// cold returns c with every launch recording a reuse distance.
func cold(c kernelrank.Candidate, bytes int64) kernelrank.Candidate {
	c.Launches = slices.Clone(c.Launches)
	for i := range c.Launches {
		c.Launches[i].ReuseBytes = &bytes
	}
	return c
}
