package bwprobe

import (
	"encoding/json"
	"math"
	"reflect"
	"strings"
	"testing"
)

func TestCheckPlan(t *testing.T) {
	arms, err := CheckPlan(8, 6, 4e8)
	if err != nil {
		t.Fatal(err)
	}
	var names []string
	for _, a := range arms {
		names = append(names, a.Name)
		if a.Parts[0].SMs != 8*len(a.Pool) || a.Parts[0].Work != WorkDRAM || a.Parts[0].Restrict != ByGreen {
			t.Errorf("%s: %+v", a.Name, a.Parts)
		}
		if (a.WindowNS != 0) != strings.HasPrefix(a.Name, CheckTimer+"/") {
			t.Errorf("%s: window %d", a.Name, a.WindowNS)
		}
	}
	want := []string{
		"fill/constant/0", "fill/constant/0,1", "fill/constant/0,1,2", "fill/constant/0,1,2,3,4,5",
		"fill/random/0", "fill/random/0,1", "fill/random/0,1,2", "fill/random/0,1,2,3,4,5",
		"timer/constant/0", "timer/constant/0,1", "timer/constant/0,1,2", "timer/constant/0,1,2,3,4,5",
		"place/constant/0,1", "place/constant/2,3", "place/constant/4,5",
		"place/constant/0,2", "place/constant/0,5", "place/constant/1,4",
		"place/constant/0", "place/constant/1", "place/constant/2", "place/constant/3", "place/constant/4", "place/constant/5",
	}
	if !reflect.DeepEqual(names, want) {
		t.Errorf("CheckPlan names\n got %v\nwant %v", names, want)
	}
	if _, err := CheckPlan(8, 5, 4e8); err == nil {
		t.Error("CheckPlan of 5 units succeeded")
	}
}

// synthCheck returns samples of every check arm over the given processes:
// rate 220 per pool, 280 for constant buffers on units {0,1}, and a timer
// ratio of 0.999.
func synthCheck(processes int) []Sample {
	arms, err := CheckPlan(4, 6, 4e8)
	if err != nil {
		panic(err)
	}
	var out []Sample
	for p := range processes {
		for i, a := range Order(arms, p) {
			rate := 220.0
			if a.Fill == FillConstant && reflect.DeepEqual(a.Pool, []int{0, 1}) {
				rate = 280
			}
			var seen []int
			for _, u := range a.Pool {
				for k := range 4 {
					seen = append(seen, 4*u+k)
				}
			}
			x := Sample{Arm: a.Name, Kind: a.Kind, Process: p, Rep: i / len(arms), Fill: a.Fill, Pool: a.Pool, WindowNS: max(a.WindowNS, 2e7),
				Parts: []Measured{{Part: a.Parts[0], Rate: rate * (1 + float64(p)/1000), SMsSeen: seen}}}
			if a.WindowNS != 0 {
				x.HostNS, x.DeviceNS = 402_000_000, 401_598_000
			}
			out = append(out, x)
		}
	}
	return out
}

func validCheck() Check {
	r := validRecord()
	r.Green = Green{Granule: 2, Groups: 12, Unit: 4, Pools: "units"}
	c := Check{Version: CheckVersion, Scope: Scope, Device: r.Device, Conditions: r.Conditions, Green: r.Green,
		Preregistered: strings.Repeat("c", 64), PreregisteredAt: "nvidia/x/cudaprobe/bwprobe/testdata/check-prereg.txt",
		Method: "synthetic", Supersedes: []string{}, NotMeasured: []string{"other devices"}, Deviations: []string{}, Provenance: r.Provenance}
	c.Device.SMs = 24
	c.Rows, c.AA = ReduceCheck(synthCheck(5), "place/constant/0,1", "fill/constant/0,1")
	return c
}

func TestReduceCheck(t *testing.T) {
	c := validCheck()
	if len(c.Rows) != 24 {
		t.Fatalf("%d rows", len(c.Rows))
	}
	near := func(a, b float64) bool { return math.Abs(a-b) < 1e-9 }
	for _, row := range c.Rows {
		switch row.Arm {
		case "fill/constant/0,1":
			if !near(row.Rate.Median, 280*1.002) || row.SMs != 8 || len(row.SMsSeen) != 8 || row.TimerRatio != nil {
				t.Errorf("%+v", row)
			}
		case "timer/constant/0,1,2":
			if row.TimerRatio == nil || !near(row.TimerRatio.Median, 401_598_000.0/402_000_000) || row.WindowNS != 4e8 {
				t.Errorf("%+v", row)
			}
		}
	}
	if c.AA.N != 5 || !near(c.AA.Ratio.Median, 1) {
		t.Errorf("A/A %+v", c.AA)
	}
}

func TestCheckRoundTrip(t *testing.T) {
	c := validCheck()
	data, err := c.Encode()
	if err != nil {
		t.Fatal(err)
	}
	got, err := DecodeCheck(data)
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(got, c) {
		t.Error("round trip changed the check record")
	}
	for _, n := range []int{0, len(data) / 2, len(data) - 3} {
		if _, err := DecodeCheck(data[:n]); err == nil {
			t.Errorf("a check record cut to %d bytes decoded", n)
		}
	}
}

func TestDecodeCheckMutated(t *testing.T) {
	row := func(c *Check, arm string) *CheckRow {
		for i := range c.Rows {
			if c.Rows[i].Arm == arm {
				return &c.Rows[i]
			}
		}
		panic("no row " + arm)
	}
	tests := []struct {
		name   string
		mutate func(*Check)
	}{
		{"version", func(c *Check) { c.Version = 2 }},
		{"scope", func(c *Check) { c.Scope = "" }},
		{"no unit", func(c *Check) { c.Green.Unit = 0 }},
		{"no preregistration", func(c *Check) { c.Preregistered = "" }},
		{"preregistration at a local path", func(c *Check) { c.PreregisteredAt = "/home/someone/prereg.txt" }},
		{"no rows", func(c *Check) { c.Rows = nil }},
		{"row repeated", func(c *Check) { c.Rows = append(c.Rows, c.Rows[0]) }},
		{"name and fill disagree", func(c *Check) { row(c, "fill/random/0").Fill = FillConstant }},
		{"unknown fill", func(c *Check) { r := row(c, "fill/random/0"); r.Fill, r.Arm = "zeros", "fill/zeros/0" }},
		{"SMs not the pool", func(c *Check) { row(c, "place/constant/0,1").SMs = 12 }},
		{"pool not ascending", func(c *Check) { r := row(c, "place/constant/0,5"); r.Pool, r.Arm = []int{5, 0}, "place/constant/5,0" }},
		{"pool off the units", func(c *Check) { r := row(c, "place/constant/0,5"); r.Pool, r.Arm = []int{0, 6}, "place/constant/0,6" }},
		{"fewer SMs seen", func(c *Check) { r := row(c, "place/constant/0,1"); r.SMsSeen = r.SMsSeen[1:] }},
		{"rate median under min", func(c *Check) { r := row(c, "place/constant/0,1"); r.Rate.Median = r.Rate.Min / 2 }},
		{"timer arm without ratio", func(c *Check) { row(c, "timer/constant/0").TimerRatio = nil }},
		{"fill arm with ratio", func(c *Check) { s := Spread{1, 1, 1}; row(c, "fill/random/0").TimerRatio = &s }},
		{"timer ratio median over max", func(c *Check) { row(c, "timer/constant/0").TimerRatio.Median = 2 }},
		{"no window", func(c *Check) { row(c, "fill/random/0").WindowNS = 0 }},
		{"A/A against itself", func(c *Check) { c.AA.Of = c.AA.Arm }},
		{"supersedes not a list", func(c *Check) { c.Supersedes = nil }},
		{"supersedes not an alone arm", func(c *Check) { c.Supersedes = []string{"pair/dram+dram/8+40"} }},
		{"deviations not a list", func(c *Check) { c.Deviations = nil }},
		{"empty deviation", func(c *Check) { c.Deviations = []string{""} }},
		{"dirty commit", func(c *Check) { c.Provenance.Commit = "abc+dirty" }},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			c := validCheck()
			tt.mutate(&c)
			data, err := json.Marshal(c)
			if err != nil {
				t.Fatal(err)
			}
			if _, err := DecodeCheck(data); err == nil {
				t.Error("decoded")
			}
		})
	}
}
