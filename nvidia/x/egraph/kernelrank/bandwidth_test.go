package kernelrank_test

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"math"
	"os"
	"slices"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/egraph/kernelrank"
)

// gb10Bandwidth lists the DRAM bandwidth facts the GB10 record holds:
// the arms of the bwprobe owned-slice record that a launch confined to a
// green context, or a pair of them, is priced by.
var gb10Bandwidth = []string{
	kernelrank.FactDRAMAlone + "8",
	kernelrank.FactDRAMAlone + "16",
	kernelrank.FactDRAMAlone + "24",
	kernelrank.FactDRAMAlone + "48",
	kernelrank.FactDRAMPair + "8+40",
	kernelrank.FactDRAMPair + "16+32",
	kernelrank.FactDRAMPair + "24+24",
}

// bwRecordSHA256 is the digest of the record the facts were read from,
// nvidia/x/cudaprobe/bwprobe/testdata/gb10-owned.json at 2d7db66a0.
const bwRecordSHA256 = "a5cac3785e52adc782205bf19ffd1438a57ef6b4421a096a1e0f2d1ef03dc1d0"

// bwRecord names that record. It has no default: the record is not in
// this package.
var bwRecord = flag.String("kernelrank.bwrecord", "", "bwprobe owned-slice record, to recompute the GB10 bandwidth facts")

// TestBandwidthFacts checks that the GB10 holds the bandwidth facts of
// the owned-slice record and no others, each measured and citing its raw
// samples.
func TestBandwidthFacts(t *testing.T) {
	var names []string
	for k, f := range gb10Device(t).Facts {
		if !strings.HasPrefix(k, kernelrank.FactDRAMPair) && !strings.HasPrefix(k, kernelrank.FactDRAMAlone) {
			continue
		}
		names = append(names, k)
		if f.Basis != kernelrank.Measured || !strings.Contains(f.Source, "bwprobe at 20a235b49") || !strings.Contains(f.Source, "gb10-owned.json at 2d7db66a0") ||
			f.SourceSHA256 != "cded67cfeb62c1231cb268189896714c2124e4bdd940617e570905583e3e22bc" {
			t.Errorf("%s: %+v does not cite the owned-slice record's raw samples", k, f)
		}
	}
	slices.Sort(names)
	want := slices.Sorted(slices.Values(gb10Bandwidth))
	if !slices.Equal(names, want) {
		t.Errorf("GB10 bandwidth facts %q, want %q", names, want)
	}
}

// TestBandwidthFactsRecord recomputes every GB10 bandwidth fact from the
// bwprobe record named by -kernelrank.bwrecord, after checking the
// record's digest.
func TestBandwidthFactsRecord(t *testing.T) {
	if *bwRecord == "" {
		t.Skipf("NOT COMPUTED: -kernelrank.bwrecord is not set; 0 of %d bandwidth facts recomputed from the record", len(gb10Bandwidth))
	}
	b, err := os.ReadFile(*bwRecord)
	if err != nil {
		t.Fatal(err)
	}
	if sum := sha256.Sum256(b); hex.EncodeToString(sum[:]) != bwRecordSHA256 {
		t.Fatalf("record sha256 %x, want %s", sum, bwRecordSHA256)
	}
	type spread struct{ Median float64 }
	var r struct {
		Rows []struct {
			Arm   string
			Parts []struct {
				SMs  int
				Rate spread
			}
			Sum *spread
		}
		Provenance struct {
			Raw       string
			RawSHA256 string `json:"raw_sha256"`
		}
	}
	if err := json.Unmarshal(b, &r); err != nil {
		t.Fatal(err)
	}
	want := make(map[string]float64)
	for _, row := range r.Rows {
		if k, ok := strings.CutPrefix(row.Arm, "owned/alone/20ms/"); ok {
			want[kernelrank.FactDRAMAlone+k] = row.Parts[0].Rate.Median / 1e9
		}
		if k, ok := strings.CutPrefix(row.Arm, "owned/pair/20ms/"); ok {
			want[kernelrank.FactDRAMPair+k] = row.Sum.Median / 1e9
		}
	}
	if got := slices.Sorted(func(yield func(string) bool) {
		for k := range want {
			if !yield(k) {
				return
			}
		}
	}); !slices.Equal(got, slices.Sorted(slices.Values(gb10Bandwidth))) {
		t.Errorf("record gives %q", got)
	}
	facts := gb10Device(t).Facts
	for name, v := range want {
		f := facts[name]
		if math.Abs(f.Value-v) > 0.005 {
			t.Errorf("%s = %g, record gives %.4f", name, f.Value, v)
		}
		if f.SourceSHA256 != r.Provenance.RawSHA256 || !strings.Contains(f.Source, r.Provenance.Raw) {
			t.Errorf("%s cites %s %s, record's raw samples are %s %s", name, f.Source, f.SourceSHA256, r.Provenance.Raw, r.Provenance.RawSHA256)
		}
	}
}

// copies returns a decision on the GB10's own record, a model that
// admits only device records, and a function building a candidate of
// one copy per entry of sms, each reading and writing 5e8 bytes once,
// confined to that many SMs (0 for the whole device) and run at once in
// one overlap group when overlap is not empty.
func copies(t *testing.T) (kernelrank.Decision, *kernelrank.Model, func(overlap string, sms ...int) kernelrank.Candidate) {
	t.Helper()
	dev := gb10Device(t)
	d := kernelrank.Decision{Device: dev, Boundary: kernelrank.Boundary{Kind: kernelrank.DeviceSpan}}
	m := &kernelrank.Model{Product: dev.Product,
		LaunchFloor: kernelrank.Rate{NsPerUnit: 0, Basis: kernelrank.CorpusFit, Note: "invented; candidates compared launch alike"}}
	zero := 0
	cand := func(overlap string, sms ...int) kernelrank.Candidate {
		c := kernelrank.Candidate{Name: fmt.Sprintf("copies on %v %s", sms, overlap)}
		for i, k := range sms {
			w := kernelrank.Work{ReadBytes: 5e8, WriteBytes: 5e8, WorkingSetBytes: 1e9, Access: kernelrank.Sweep, Derivation: "invented"}
			c.Launches = append(c.Launches, kernelrank.Launch{Kernel: fmt.Sprintf("copy%d", i), Count: 1, Grid: [3]uint32{48, 1, 1}, Block: [3]uint32{1024, 1, 1},
				Registers: &zero, StaticShared: &zero, FrameBytes: &zero, Work: &w, SMs: k, Overlap: overlap})
			c.Work.ReadBytes += w.ReadBytes
			c.Work.WriteBytes += w.WriteBytes
			c.Work.WorkingSetBytes += w.WorkingSetBytes
		}
		c.Work.Access, c.Work.Derivation = kernelrank.Sweep, "invented"
		return c
	}
	return d, m, cand
}

// TestBandwidthSplit prices two DRAM-bound copies on the GB10's record,
// one after the other on all 48 SMs and at once on 24 SMs each. The pair
// moves 217.82 bytes per ns against 220.64 for one copy on all 48, so
// splitting buys no bandwidth on this device: the sequence ranks first.
func TestBandwidthSplit(t *testing.T) {
	d, m, cand := copies(t)
	sequence, split := cand("", 48, 48), cand("split", 24, 24)
	p, err := m.Price(d, sequence)
	if err != nil {
		t.Fatal(err)
	}
	if want := 2e9 / 220.64; math.Abs(p.Ns-want) > 1e-6*want {
		t.Errorf("sequence: %v, want %g ns at dram_bytes_per_ns_alone:48", p, want)
	}
	if p, err = m.Price(d, split); err != nil {
		t.Fatal(err)
	}
	if want := 2e9 / 217.82; math.Abs(p.Ns-want) > 1e-6*want {
		t.Errorf("split: %v, want %g ns, bound by dram_bytes_per_ns_pair:24+24", p, want)
	}
	if v := kernelrank.Predictor(m.Predict).Ranker(0)(d, sequence, split); v.Call != kernelrank.PickFirst || !(v.Ratio < 1 && v.Ratio > 0.98) {
		t.Errorf("sequence against split: %v ratio %g, want the sequence first by under 2%%", v.Call, v.Ratio)
	}
}

// TestBandwidthWithdrawn checks that what the withdrawn record measured
// and the owned-slice record did not is declined, each by the name of
// the record it lacks: one copy alone on 32 or 40 SMs, copies limited by
// their grid rather than a green context, the splits that need those
// counts, an L2-resident copy or FLOPs beside a DRAM copy, and three or
// more copies at once.
func TestBandwidthWithdrawn(t *testing.T) {
	d, m, cand := copies(t)
	thin := func(blocks uint32) func(*kernelrank.Candidate) {
		return func(c *kernelrank.Candidate) { c.Launches[0].Grid[0] = blocks }
	}
	cached := func(c *kernelrank.Candidate) {
		// Reread 4 times a working set that fits in L2.
		*c.Launches[1].Work = kernelrank.Work{ReadBytes: 4 << 20, WriteBytes: 4 << 20, WorkingSetBytes: 2 << 20, Access: kernelrank.Sweep, Derivation: "invented"}
	}
	fma := func(c *kernelrank.Candidate) {
		*c.Launches[1].Work = kernelrank.Work{ScalarFLOPs: 1e9, Derivation: "invented"}
	}
	tests := []struct {
		name    string
		overlap string
		sms     []int
		edit    func(*kernelrank.Candidate)
		reason  string
	}{
		{"alone on 32", "", []int{32}, nil, "copy0 is confined to 32 SMs, and dram_bytes_per_ns_alone:32 of NVIDIA GB10 is not recorded"},
		{"alone on 40", "", []int{40}, nil, "copy0 is confined to 40 SMs, and dram_bytes_per_ns_alone:40 of NVIDIA GB10 is not recorded"},
		// The grid arms ran a copy on all SMs with too few blocks to
		// reach more than 1, 2 or 4 of them.
		{"grid on 4", "", []int{4}, nil, "dram_bytes_per_ns_alone:4 of NVIDIA GB10 is not recorded"},
		{"grid of 4 blocks", "", []int{8}, thin(4), "4 blocks on 8 SMs; dram_bytes_per_ns_alone:8 is for a launch that reaches all of them"},
		{"split 16+32", "split", []int{16, 32}, nil, "copy1 is confined to 32 SMs, and dram_bytes_per_ns_alone:32 of NVIDIA GB10 is not recorded"},
		{"split 8+40", "split", []int{8, 40}, nil, "copy1 is confined to 40 SMs, and dram_bytes_per_ns_alone:40 of NVIDIA GB10 is not recorded"},
		{"split 8+32", "split", []int{8, 32}, nil, "dram_bytes_per_ns_pair:8+32 of NVIDIA GB10 is not recorded"},
		{"L2 copy beside DRAM", "split", []int{24, 24}, cached, "no record holds L2 traffic beside DRAM traffic"},
		{"FLOPs beside DRAM", "split", []int{24, 24}, fma, "no record holds compute beside DRAM traffic"},
		{"three streams", "split", []int{16, 16, 16}, nil, "3 launches overlap in \"split\", and a device records DRAM bandwidth only for pairs"},
		{"six streams", "split", []int{8, 8, 8, 8, 8, 8}, nil, "6 launches overlap in \"split\", and a device records DRAM bandwidth only for pairs"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			c := cand(tt.overlap, tt.sms...)
			if tt.edit != nil {
				tt.edit(&c)
			}
			if _, err := m.Predict(d, c); !errors.Is(err, kernelrank.ErrUnknown) || !strings.Contains(err.Error(), tt.reason) {
				t.Errorf("Predict: %v, want ErrUnknown naming %q", err, tt.reason)
			}
		})
	}
	// The counts the record holds are priced, alone and in the pairs
	// whose sides it holds.
	for _, sms := range [][]int{{8}, {16}, {24}, {48}} {
		if _, err := m.Predict(d, cand("", sms...)); err != nil {
			t.Errorf("copy alone on %v: %v", sms, err)
		}
	}
}
