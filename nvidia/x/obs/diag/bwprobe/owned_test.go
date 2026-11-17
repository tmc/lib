package bwprobe

import (
	"encoding/json"
	"math"
	"reflect"
	"strings"
	"testing"
)

func TestOwnedPlan(t *testing.T) {
	arms, err := OwnedPlan(8, 6, 24576, 8, 2e7, 4e8, 2e9)
	if err != nil {
		t.Fatal(err)
	}
	var names []string
	for _, a := range arms {
		names = append(names, a.Name)
		small := strings.Contains(a.Name, "/"+OwnedCached+"/")
		if (a.SliceChunks == 8) != small || (a.Passes == 1) != strings.Contains(a.Name, "/"+OwnedOnce+"/") {
			t.Errorf("%s: slice %d, passes %d", a.Name, a.SliceChunks, a.Passes)
		}
	}
	want := []string{
		"owned/alone/20ms/8", "owned/alone/20ms/16", "owned/alone/20ms/24", "owned/alone/20ms/48",
		"owned/alone/400ms/8", "owned/alone/400ms/16", "owned/alone/400ms/24", "owned/alone/400ms/48",
		"owned/once/once/8", "owned/once/once/16", "owned/once/once/24", "owned/once/once/48",
		"owned/cached/20ms/8", "owned/cached/20ms/16",
		"owned/pair/20ms/8+40", "owned/pair/20ms/16+32", "owned/pair/20ms/24+24",
		"owned/aa/20ms/16",
	}
	if !reflect.DeepEqual(names, want) {
		t.Errorf("OwnedPlan names\n got %v\nwant %v", names, want)
	}
	if _, err := OwnedPlan(8, 6, 24576, 8, 4e8, 2e7, 2e9); err == nil {
		t.Error("OwnedPlan with the long window shorter succeeded")
	}
}

// synthOwned returns samples of every owned arm over the given processes
// on a device of 6 units of 4 SMs: 200 per launch alone, 1000 cached, and
// 100 a side in a pair.
func synthOwned(processes int) []Sample {
	arms, err := OwnedPlan(4, 6, 512, 2, 2e7, 4e8, 2e9)
	if err != nil {
		panic(err)
	}
	var out []Sample
	for p := range processes {
		for i, a := range Order(arms, p) {
			x := Sample{Arm: a.Name, Kind: a.Kind, Process: p, Rep: i / len(arms), WindowNS: a.WindowNS}
			first := 0
			for _, part := range a.Parts {
				rate := 200.0
				switch {
				case strings.Contains(a.Name, "/cached/"):
					rate = 1000
				case a.Kind == KindPair:
					rate = 100
				}
				var seen []int
				for k := range part.SMs {
					seen = append(seen, first+k)
				}
				first += part.SMs
				x.Parts = append(x.Parts, Measured{Part: part, Rate: rate * (1 + float64(p)/1000), SMsSeen: seen})
			}
			if a.Kind == KindPair {
				x.Overlap = 0.99
			}
			out = append(out, x)
		}
	}
	return out
}

func validOwned() Owned {
	r := validRecord()
	r.Device.SMs = 24
	r.Green = Green{Granule: 2, Groups: 12, Unit: 4, Pools: "units"}
	o := Owned{Version: OwnedVersion, Scope: Scope, Device: r.Device, Conditions: r.Conditions, Green: r.Green,
		Preregistered: strings.Repeat("c", 64), PreregisteredAt: "nvidia/x/cudaprobe/bwprobe/testdata/owned-prereg.txt",
		Method: "synthetic", SliceBytes: 2 << 20, CachedSliceBytes: 2 * ChunkBytes,
		Supersedes: []string{}, NotMeasured: []string{"other devices"}, Deviations: []string{}, Provenance: r.Provenance}
	o.Rows, o.AA = ReduceOwned(synthOwned(5))
	return o
}

func TestReduceOwned(t *testing.T) {
	o := validOwned()
	if len(o.Rows) != 18 {
		t.Fatalf("%d rows", len(o.Rows))
	}
	near := func(a, b float64) bool { return math.Abs(a-b) < 1e-9 }
	for _, row := range o.Rows {
		switch row.Arm {
		case "owned/pair/20ms/4+20":
			if row.Sum == nil || !near(row.Sum.Median, 200*1.002) || !near(row.Overlap.Median, 0.99) || len(row.Parts[1].SMsSeen) != 20 {
				t.Errorf("%+v", row)
			}
		case "owned/once/once/8":
			if row.WindowNS != 2e9 || row.Sum != nil || !near(row.Parts[0].Rate.Median, 200*1.002) {
				t.Errorf("%+v", row)
			}
		}
	}
	if o.AA.Arm != "owned/aa/20ms/8" || o.AA.Of != "owned/alone/20ms/8" || o.AA.N != 5 || !near(o.AA.Ratio.Median, 1) {
		t.Errorf("A/A %+v", o.AA)
	}
}

func TestOwnedRoundTrip(t *testing.T) {
	o := validOwned()
	data, err := o.Encode()
	if err != nil {
		t.Fatal(err)
	}
	got, err := DecodeOwned(data)
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(got, o) {
		t.Error("round trip changed the owned record")
	}
	for _, n := range []int{0, len(data) / 2, len(data) - 3} {
		if _, err := DecodeOwned(data[:n]); err == nil {
			t.Errorf("an owned record cut to %d bytes decoded", n)
		}
	}
}

func TestDecodeOwnedMutated(t *testing.T) {
	row := func(o *Owned, arm string) *OwnedRow {
		for i := range o.Rows {
			if o.Rows[i].Arm == arm {
				return &o.Rows[i]
			}
		}
		panic("no row " + arm)
	}
	drop := func(o *Owned, role string) {
		var rows []OwnedRow
		for _, r := range o.Rows {
			if r.Role != role {
				rows = append(rows, r)
			}
		}
		o.Rows = rows
	}
	tests := []struct {
		name   string
		mutate func(*Owned)
	}{
		{"version", func(o *Owned) { o.Version = 2 }},
		{"no preregistration", func(o *Owned) { o.Preregistered = "" }},
		{"slice within reach of L2", func(o *Owned) { o.SliceBytes = int64(o.Device.L2Bytes) }},
		{"slice not whole chunks", func(o *Owned) { o.SliceBytes += 1 }},
		{"cached slices overflow L2", func(o *Owned) { o.CachedSliceBytes = int64(o.Device.L2Bytes) / 16 }},
		{"row repeated", func(o *Owned) { o.Rows = append(o.Rows, o.Rows[0]) }},
		{"unknown role", func(o *Owned) { r := row(o, "owned/alone/20ms/4"); r.Role, r.Arm = "warm", "owned/warm/20ms/4" }},
		{"name and window disagree", func(o *Owned) { row(o, "owned/alone/20ms/4").WindowNS = 4e8 }},
		{"pair of one part", func(o *Owned) { r := row(o, "owned/pair/20ms/4+20"); r.Parts = r.Parts[:1] }},
		{"part of other work", func(o *Owned) { row(o, "owned/alone/20ms/4").Parts[0].Work = WorkDRAM }},
		{"fewer SMs seen", func(o *Owned) { p := &row(o, "owned/alone/20ms/8").Parts[0]; p.SMsSeen = p.SMsSeen[1:] }},
		{"pair shares an SM", func(o *Owned) { r := row(o, "owned/pair/20ms/4+20"); r.Parts[1].SMsSeen[0] = r.Parts[0].SMsSeen[0] }},
		{"pair without sum", func(o *Owned) { row(o, "owned/pair/20ms/4+20").Sum = nil }},
		{"alone with sum", func(o *Owned) { s := Spread{1, 1, 1}; row(o, "owned/alone/20ms/4").Sum = &s }},
		{"overlap over one", func(o *Owned) { row(o, "owned/pair/20ms/4+20").Overlap.Max = 1.5 }},
		{"rate median under min", func(o *Owned) { p := &row(o, "owned/once/once/4").Parts[0]; p.Rate.Median = p.Rate.Min / 2 }},
		{"no once arm", func(o *Owned) { drop(o, OwnedOnce) }},
		{"no cached arm", func(o *Owned) { drop(o, OwnedCached) }},
		{"A/A against itself", func(o *Owned) { o.AA.Of = o.AA.Arm }},
		{"supersedes not a list", func(o *Owned) { o.Supersedes = nil }},
		{"supersedes a streams arm", func(o *Owned) { o.Supersedes = []string{"streams/dram/24+24"} }},
		{"deviations not a list", func(o *Owned) { o.Deviations = nil }},
		{"dirty commit", func(o *Owned) { o.Provenance.Commit = "abc+dirty" }},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			o := validOwned()
			tt.mutate(&o)
			data, err := json.Marshal(o)
			if err != nil {
				t.Fatal(err)
			}
			if _, err := DecodeOwned(data); err == nil {
				t.Error("decoded")
			}
		})
	}
}
