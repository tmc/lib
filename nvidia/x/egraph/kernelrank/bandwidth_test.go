package kernelrank_test

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"maps"
	"math"
	"os"
	"slices"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/egraph/kernelrank"
)

// gb10Bandwidth lists the DRAM bandwidth facts the GB10 record holds
// from the bwprobe owned-slice record: the arms that a copy confined to a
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

// gb10Mix lists the facts the GB10 record holds from the bwprobe mix
// record, testdata/gb10-mix.json: a copy alone on 32 and 40 SMs, a
// read-only stream alone, a copy's rate over the stream's alone on each
// count, and the share of its alone rate each side of a
// copy beside a chain of dependent FMAs kept, in both orders. The mix
// record's absolute FMA rates and its absolute rates beside FMAs are not
// facts here: its chain runs in other blocks than the two-stage compute
// stage, and the run reads 1 to 2.4% below the owned-slice one.
var gb10Mix = []string{
	kernelrank.FactDRAMAlone + "32",
	kernelrank.FactDRAMAlone + "40",
	kernelrank.FactDRAMReadAlone + "8",
	kernelrank.FactDRAMReadAlone + "16",
	kernelrank.FactDRAMReadAlone + "24",
	kernelrank.FactDRAMReadAlone + "32",
	kernelrank.FactDRAMReadAlone + "40",
	kernelrank.FactDRAMReadAlone + "48",
	kernelrank.FactDRAMCopyOfStream + "8",
	kernelrank.FactDRAMCopyOfStream + "16",
	kernelrank.FactDRAMCopyOfStream + "24",
	kernelrank.FactDRAMCopyOfStream + "32",
	kernelrank.FactDRAMCopyOfStream + "40",
	kernelrank.FactDRAMCopyOfStream + "48",
	kernelrank.FactDRAMBesideFMA + "8+40",
	kernelrank.FactDRAMBesideFMA + "16+32",
	kernelrank.FactDRAMBesideFMA + "24+24:dram-first",
	kernelrank.FactDRAMBesideFMA + "24+24:fma-first",
	kernelrank.FactDRAMBesideFMA + "32+16",
	kernelrank.FactDRAMBesideFMA + "40+8",
	kernelrank.FactFMABesideDRAM + "8+40",
	kernelrank.FactFMABesideDRAM + "16+32",
	kernelrank.FactFMABesideDRAM + "24+24:dram-first",
	kernelrank.FactFMABesideDRAM + "24+24:fma-first",
	kernelrank.FactFMABesideDRAM + "32+16",
	kernelrank.FactFMABesideDRAM + "40+8",
}

// The mix record's digest, the same bytes as
// nvidia/x/cudaprobe/bwprobe/testdata/gb10-mix.json at b187fd91c, and
// that of the raw samples it was computed from.
const (
	mixRecordSHA256 = "5479bf6cc2dd901fb959fa8c1f0d74753ff6991aaa23a5f64be8d9b4bfcf6f55"
	mixRawSHA256    = "1a920c025c86b2ec5b10233ad47df81c020aa30fb859cafea0569add66aa7f3e"
)

// bwRecordSHA256 is the digest of the record the facts were read from,
// nvidia/x/cudaprobe/bwprobe/testdata/gb10-owned.json at 2d7db66a0.
const bwRecordSHA256 = "a5cac3785e52adc782205bf19ffd1438a57ef6b4421a096a1e0f2d1ef03dc1d0"

// bwRecord names that record. It has no default: the record is not in
// this package.
var bwRecord = flag.String("kernelrank.bwrecord", "", "bwprobe owned-slice record, to recompute the GB10 bandwidth facts")

// TestBandwidthFacts checks that the GB10 holds the bandwidth facts of
// the owned-slice and mix records and no others, each measured and
// citing its record's raw samples.
func TestBandwidthFacts(t *testing.T) {
	var names []string
	for k, f := range gb10Device(t).Facts {
		if !bandwidthFact(k) {
			continue
		}
		names = append(names, k)
		switch {
		case slices.Contains(gb10Mix, k):
			if f.Basis != kernelrank.Measured || !strings.Contains(f.Source, "bwprobe at f688564f1") || !strings.Contains(f.Source, "gb10-mix.json at b187fd91c") || f.SourceSHA256 != mixRawSHA256 {
				t.Errorf("%s: %+v does not cite the mix record's raw samples", k, f)
			}
		case f.Basis != kernelrank.Measured || !strings.Contains(f.Source, "bwprobe at 20a235b49") || !strings.Contains(f.Source, "gb10-owned.json at 2d7db66a0") ||
			f.SourceSHA256 != "cded67cfeb62c1231cb268189896714c2124e4bdd940617e570905583e3e22bc":
			t.Errorf("%s: %+v does not cite the owned-slice record's raw samples", k, f)
		}
	}
	slices.Sort(names)
	want := slices.Sorted(slices.Values(slices.Concat(gb10Bandwidth, gb10Mix)))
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
	alone := make(map[string]float64)
	for _, row := range r.Rows {
		if k, ok := strings.CutPrefix(row.Arm, "alone/20ms/"); ok {
			alone[k] = row.Parts[0].Rate.Median
		}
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

// TestMixFacts recomputes every GB10 fact of the mix record from its copy
// in testdata, after checking the copy's digest. A pair arm's first side
// took the device's first SMs, as the record's sms_seen shows.
func TestMixFacts(t *testing.T) {
	b, err := os.ReadFile("testdata/gb10-mix.json")
	if err != nil {
		t.Fatal(err)
	}
	if sum := sha256.Sum256(b); hex.EncodeToString(sum[:]) != mixRecordSHA256 {
		t.Fatalf("record sha256 %x, want %s", sum, mixRecordSHA256)
	}
	type spread struct{ Median float64 }
	var r struct {
		Rows []struct {
			Arm   string
			Parts []struct {
				Work    string
				SMs     int
				Rate    spread
				OfAlone spread `json:"of_alone"`
				SMsSeen []int  `json:"sms_seen"`
			}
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
	alone := make(map[string]float64)
	for _, row := range r.Rows {
		if k, ok := strings.CutPrefix(row.Arm, "alone/20ms/"); ok {
			alone[k] = row.Parts[0].Rate.Median
		}
		if k, ok := strings.CutPrefix(row.Arm, "alone/20ms/stream"); ok {
			want[kernelrank.FactDRAMReadAlone+k] = row.Parts[0].Rate.Median / 1e9
		}
		if k, ok := strings.CutPrefix(row.Arm, "alone/20ms/owned"); ok && (k == "32" || k == "40") {
			want[kernelrank.FactDRAMAlone+k] = row.Parts[0].Rate.Median / 1e9
		}
		if !strings.HasPrefix(row.Arm, "pair/20ms/") {
			continue
		}
		if len(row.Parts) != 2 || row.Parts[0].SMsSeen[0] != 0 || row.Parts[1].SMsSeen[0] != row.Parts[0].SMs {
			t.Fatalf("%s: sides do not take the first SMs and the rest in order", row.Arm)
		}
		first := row.Parts[0].Work
		for i, p := range row.Parts {
			key := fmt.Sprintf("%d+%d", p.SMs, row.Parts[1-i].SMs)
			if p.SMs == row.Parts[1-i].SMs {
				key += map[string]string{"owned": ":dram-first", "dep": ":fma-first"}[first]
			}
			switch p.Work {
			case "owned":
				want[kernelrank.FactDRAMBesideFMA+key] = p.OfAlone.Median
			case "dep":
				want[kernelrank.FactFMABesideDRAM+key] = p.OfAlone.Median
			default:
				t.Fatalf("%s: side of work %q", row.Arm, p.Work)
			}
		}
	}
	for _, k := range []string{"8", "16", "24", "32", "40", "48"} {
		want[kernelrank.FactDRAMCopyOfStream+k] = alone["owned"+k] / alone["stream"+k]
	}
	got := slices.Sorted(maps.Keys(want))
	if !slices.Equal(got, slices.Sorted(slices.Values(gb10Mix))) {
		t.Errorf("record gives %q", got)
	}
	if r.Provenance.RawSHA256 != mixRawSHA256 {
		t.Errorf("record's raw samples %s, want %s", r.Provenance.RawSHA256, mixRawSHA256)
	}
	facts := gb10Device(t).Facts
	for name, v := range want {
		f := facts[name]
		tol := 0.005 // rates, to the hundredth
		if strings.HasPrefix(name, kernelrank.FactDRAMBesideFMA) || strings.HasPrefix(name, kernelrank.FactFMABesideDRAM) || strings.HasPrefix(name, kernelrank.FactDRAMCopyOfStream) {
			tol = 5e-5 // shares and ratios, to the ten-thousandth
		}
		if math.Abs(f.Value-v) > tol {
			t.Errorf("%s = %g, record gives %.5f", name, f.Value, v)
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
// and the owned-slice and mix records did not is declined, each by the
// name of the record it lacks: copies limited by their grid rather than
// a green context, a split with no pair record, an L2-resident copy or
// FLOPs on a split with no record beside a DRAM copy, and three or more
// copies at once. The splits 8+40 and 16+32 are declined too: their pair
// and smaller side are of the owned-slice run and their larger side of
// the mix run, which read 1 to 2.4% apart, more than a pair effect.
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
		// The grid arms ran a copy on all SMs with too few blocks to
		// reach more than 1, 2 or 4 of them.
		{"grid on 4", "", []int{4}, nil, "dram_bytes_per_ns_alone:4 of NVIDIA GB10 is not recorded"},
		{"grid of 4 blocks", "", []int{8}, thin(4), "4 blocks on 8 SMs; dram_bytes_per_ns_alone:8 is for a launch that reaches all of them"},
		{"split 16+32", "split", []int{16, 32}, nil, "dram_bytes_per_ns_alone:16 and dram_bytes_per_ns_alone:32 of NVIDIA GB10 come from different runs (cded67cf and 1a920c02)"},
		{"split 8+40", "split", []int{8, 40}, nil, "dram_bytes_per_ns_alone:8 and dram_bytes_per_ns_alone:40 of NVIDIA GB10 come from different runs (cded67cf and 1a920c02)"},
		{"split 8+16", "split", []int{8, 16}, nil, "dram_bytes_per_ns_pair:8+16 of NVIDIA GB10 is not recorded"},
		{"L2 copy beside DRAM", "split", []int{24, 24}, cached, "no record holds L2 traffic beside DRAM traffic"},
		{"FLOPs beside DRAM on 8+16", "split", []int{8, 16}, fma, "dram_of_alone_beside_fma:8+16 of NVIDIA GB10 is not recorded"},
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
	for _, sms := range [][]int{{8}, {16}, {24}, {32}, {40}, {48}} {
		if _, err := m.Predict(d, cand("", sms...)); err != nil {
			t.Errorf("copy alone on %v: %v", sms, err)
		}
	}
}

// TestBandwidthBesideFMA prices a copy on 24 SMs beside FMAs on the
// other 24 on the GB10's record. The copy takes 1e9 bytes over
// dram_bytes_per_ns_alone:24 alone; beside the FMAs it keeps the share
// of that rate the mix record holds for its order on the device. The
// FMAs, 1e7 of them at an invented rate, are the faster side.
func TestBandwidthBesideFMA(t *testing.T) {
	d, m, cand := copies(t)
	m.Scalar = kernelrank.Rate{NsPerUnit: 0.001, Basis: kernelrank.CorpusFit, Note: "invented"}
	for _, tt := range []struct {
		fma   int     // the launch that does FMAs
		share float64 // the copy's, beside them
	}{
		{1, 0.9920}, // dram_of_alone_beside_fma:24+24:dram-first
		{0, 0.9896}, // dram_of_alone_beside_fma:24+24:fma-first
	} {
		c := cand("split", 24, 24)
		*c.Launches[tt.fma].Work = kernelrank.Work{ScalarFLOPs: 1e7, Derivation: "invented"}
		p, err := m.Price(d, c)
		if err != nil {
			t.Errorf("FMAs on launch %d: %v", tt.fma, err)
			continue
		}
		if want := 1e9 / 222.78 / tt.share; math.Abs(p.Ns-want) > 1e-6*want {
			t.Errorf("FMAs on launch %d: %v, want %g ns", tt.fma, p, want)
		}
	}
}

// totalWork returns the work of ls together.
func totalWork(ls []kernelrank.Launch) kernelrank.Work {
	w := kernelrank.Work{Access: kernelrank.Sweep, Derivation: "sum"}
	for _, l := range ls {
		w.ReadBytes += l.Work.ReadBytes
		w.WriteBytes += l.Work.WriteBytes
		w.WorkingSetBytes += l.Work.WorkingSetBytes
		w.ScalarFLOPs += l.Work.ScalarFLOPs
	}
	return w
}

// TestBandwidthDirection prices launches confined to 24 SMs that read
// and write in other proportions than a copy, on the GB10's record. One
// that reads 3e8 bytes and writes 1e8 is a copy of 1e8 and a read-only
// stream of 2e8: 2e8/(234.17*0.9397) + 2e8/234.17 ns. A copy beside a
// read-only launch in one candidate is priced at the stream's rate times
// the copy's ratio to it in the same run, 234.17*0.9397; a copy alone
// keeps the owned-slice record, 222.78.
func TestBandwidthDirection(t *testing.T) {
	d, m, _ := copies(t)
	zero := 0
	launch := func(name string, r, w int64) kernelrank.Launch {
		return kernelrank.Launch{Kernel: name, Count: 1, Grid: [3]uint32{48, 1, 1}, Block: [3]uint32{1024, 1, 1},
			Registers: &zero, StaticShared: &zero, FrameBytes: &zero, SMs: 24,
			Work: &kernelrank.Work{ReadBytes: r, WriteBytes: w, WorkingSetBytes: r + w, Access: kernelrank.Sweep, Derivation: "invented"}}
	}
	const read, ratio, copy = 234.17, 0.9397, 222.78
	tests := []struct {
		name     string
		launches []kernelrank.Launch
		want     float64 // ns
	}{
		{"read only", []kernelrank.Launch{launch("r", 4e8, 0)}, 4e8 / read},
		{"copy", []kernelrank.Launch{launch("c", 2e8, 2e8)}, 4e8 / copy},
		{"reads three times its writes", []kernelrank.Launch{launch("m", 3e8, 1e8)}, 2e8/(read*ratio) + 2e8/read},
		{"copy after a read-only launch", []kernelrank.Launch{launch("r", 4e8, 0), launch("c", 2e8, 2e8)}, 4e8/read + 4e8/(read*ratio)},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			c := kernelrank.Candidate{Name: tt.name, Launches: tt.launches}
			c.Work = totalWork(c.Launches)
			got, err := m.Predict(d, c)
			if err != nil {
				t.Fatal(err)
			}
			if math.Abs(got/tt.want-1) > 1e-4 {
				t.Errorf("priced %.1f ns, want %.1f", got, tt.want)
			}
		})
	}
	// Past the largest write share the write-mix record measured, a
	// launch that reads more than it writes is declined.
	c := kernelrank.Candidate{Name: "writes 30%", Launches: []kernelrank.Launch{launch("m", 2.8e8, 1.2e8)}}
	c.Work = totalWork(c.Launches)
	reason := "m writes 30.0% of the bytes it moves; reads and writes are priced apart only up to 25% written"
	if _, err := m.Predict(d, c); !errors.Is(err, kernelrank.ErrUnknown) || !strings.Contains(err.Error(), reason) {
		t.Errorf("writes 30%%: Predict: %v, want ErrUnknown naming %q", err, reason)
	}
}
