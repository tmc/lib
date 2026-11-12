package cudaroofline

import (
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudadevicetable"
)

// TestArchCeilingsNameOneProduct checks the rule the architecture table
// keeps: an entry exists only for an architecture exactly one
// cudadevicetable product has, and it repeats that product's device
// ceiling. An architecture shared by several products, such as sm_89's L4
// and L40S, has no one ceiling to give.
func TestArchCeilingsNameOneProduct(t *testing.T) {
	checkArchCeilings(t, knownCeilings)
}

func checkArchCeilings(t testing.TB, table map[ceilingKey]Ceiling) {
	t.Helper()
	if len(table) == 0 {
		t.Fatal("architecture table is empty")
	}
	for key, c := range table {
		arch := cudadevicetable.Normalize(key.arch)
		var products []string
		seen := map[string]bool{}
		for _, name := range cudadevicetable.ProfileNames() {
			p, err := cudadevicetable.LookupProfile(name)
			if err != nil {
				t.Fatal(err)
			}
			if cudadevicetable.Normalize(p.Target) == arch && !seen[p.Product] {
				seen[p.Product] = true
				products = append(products, p.Product)
			}
		}
		if len(products) != 1 {
			t.Errorf("%s: %d products (%s), want exactly 1", key.arch, len(products), strings.Join(products, ", "))
			continue
		}
		d, err := LookupDeviceCeiling("NVIDIA "+products[0], key.residency)
		if err != nil {
			t.Errorf("%s %s: sole product %s has no device ceiling: %v", key.arch, key.residency, products[0], err)
			continue
		}
		if c.PeakTFLOPS != d.PeakTFLOPS || c.PeakMemoryGBps != d.PeakMemoryGBps || c.L2BandwidthGBps != d.L2BandwidthGBps ||
			c.ComputeProvenance != d.ComputeProvenance || c.MemoryProvenance != d.MemoryProvenance {
			t.Errorf("%s %s: %+v disagrees with %s device ceiling %+v", key.arch, key.residency, c, d.Device, d)
		}
	}
}

// TestArchCeilingsRuleRejects checks that checkArchCeilings fails a
// multi-product architecture and a row that disagrees with its device.
func TestArchCeilingsRuleRejects(t *testing.T) {
	gb10 := knownCeilings[ceilingKey{"sm_121", DeviceResident}]
	bad := gb10
	bad.PeakMemoryGBps = 273
	for name, table := range map[string]map[ceilingKey]Ceiling{
		"sm_89":    {{"sm_89", DeviceResident}: {Architecture: "sm_89", PeakTFLOPS: 82.6, PeakMemoryGBps: 1008}},
		"sm_75":    {{"sm_75", DeviceResident}: {Architecture: "sm_75", PeakTFLOPS: 8.1, PeakMemoryGBps: 320}},
		"disagree": {{"sm_121", DeviceResident}: bad},
	} {
		ft := &fakeTB{}
		checkArchCeilings(ft, table)
		if !ft.failed {
			t.Errorf("%s: rule accepted %v", name, table)
		}
	}
	ft := &fakeTB{}
	checkArchCeilings(ft, map[ceilingKey]Ceiling{{"sm_121", DeviceResident}: gb10})
	if ft.failed {
		t.Error("rule rejected the GB10 row")
	}
}

type fakeTB struct {
	testing.TB
	failed bool
}

func (f *fakeTB) Helper()               {}
func (f *fakeTB) Errorf(string, ...any) { f.failed = true }
func (f *fakeTB) Fatal(...any)          { f.failed = true }

// TestFP8PeaksAreDenseDatasheet pins the FP8 tensor peaks the device table
// holds: dense datasheet figures, unverified, each citing its source. GB10
// has none: NVIDIA publishes only a sparse FP4 figure for it.
func TestFP8PeaksAreDenseDatasheet(t *testing.T) {
	for _, tt := range []struct {
		device string
		want   float64 // 0 for none
		cite   string
	}{
		{"NVIDIA H200", 1979, "1979 dense"},
		{"NVIDIA L4", 242.5, "without sparsity"},
		{"NVIDIA GB10", 0, ""},
	} {
		c, err := LookupDeviceCeiling(tt.device, DeviceResident)
		if err != nil {
			t.Fatal(err)
		}
		pk, ok := c.PrecisionPeaks[FP8Tensor]
		if tt.want == 0 {
			if ok {
				t.Errorf("%s: FP8 peak %+v, want none", tt.device, pk)
			}
			continue
		}
		if !ok || pk.PeakTFLOPS != tt.want || pk.Provenance != Unverified || !strings.Contains(pk.Citation, tt.cite) {
			t.Errorf("%s: FP8 peak %+v, want %v unverified citing %q", tt.device, pk, tt.want, tt.cite)
		}
	}
}
