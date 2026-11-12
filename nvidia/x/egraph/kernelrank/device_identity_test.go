package kernelrank_test

import (
	"errors"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/egraph/kernelrank"
)

// TestRecordSMCount checks that a device the table does not know is
// ranked on the SM count its own record carries, and that the table's
// count wins only when it stands on a better basis.
func TestRecordSMCount(t *testing.T) {
	fact := func(v float64, b kernelrank.Basis) map[string]kernelrank.Fact {
		return map[string]kernelrank.Fact{kernelrank.FactSMCount: {Value: v, Basis: b, Note: "test"}}
	}
	zero := 0
	grid := func(blocks uint32) kernelrank.Candidate {
		return kernelrank.Candidate{
			Launches: []kernelrank.Launch{{Kernel: "k", Count: 1, Grid: [3]uint32{blocks, 1, 1}, Block: [3]uint32{128, 1, 1},
				Registers: &zero, StaticShared: &zero, FrameBytes: &zero}},
			Work: kernelrank.Work{ScalarFLOPs: 1 << 20, Derivation: "test"},
		}
	}

	// A product name no table holds, on an architecture whose residency
	// limits are known.
	stranger := kernelrank.Device{Product: "synthetic device of 152 SMs", Arch: "sm_103"}
	if _, err := kernelrank.Extract(kernelrank.LookupDeviceFacts(stranger), grid(152), true); !errors.Is(err, kernelrank.ErrUnknown) || !strings.Contains(err.Error(), "SM count") {
		t.Fatalf("unknown product with no SM count: %v, want ErrUnknown naming the SM count", err)
	}
	stranger.Facts = fact(152, kernelrank.Probed)
	facts := kernelrank.LookupDeviceFacts(stranger)
	if facts.SMs.Value != 152 || facts.SMs.Basis != kernelrank.Probed {
		t.Fatalf("SM count %+v, want the record's probed 152", facts.SMs)
	}
	for blocks, want := range map[uint32]float64{152: 1, 76: 0.5, 1: 1.0 / 152, 304: 1} {
		f, err := kernelrank.Extract(facts, grid(blocks), true)
		if err != nil || f.Coverage != want {
			t.Errorf("grid %d on 152 SMs: coverage %g, %v; want %g", blocks, f.Coverage, err, want)
		}
	}
	m := &kernelrank.Model{Product: stranger.Product, AllowUnverified: true}
	if v := m.Rank(kernelrank.Decision{Device: stranger}, grid(76), grid(152)); v.Class != "coverage" || v.Ratio != 2 {
		t.Errorf("grid 76 vs 152: class %q ratio %g, want coverage and 2", v.Class, v.Ratio)
	}
	// An unverified count in the record is still a datasheet figure.
	stranger.Facts = fact(152, kernelrank.Unverified)
	if _, err := kernelrank.Extract(kernelrank.LookupDeviceFacts(stranger), grid(152), false); !errors.Is(err, kernelrank.ErrUnknown) {
		t.Errorf("unverified SM count under a strict model: %v, want ErrUnknown", err)
	}

	// The GB10's table entry is probed (48). Only a record on a basis at
	// least as good replaces it.
	gb10 := kernelrank.Device{Product: "NVIDIA GB10", Arch: "sm_121"}
	if got := kernelrank.LookupDeviceFacts(gb10).SMs; got.Value != 48 || got.Basis != kernelrank.Probed {
		t.Fatalf("GB10 table entry %+v, want probed 48", got)
	}
	for _, tt := range []struct {
		name  string
		basis kernelrank.Basis
		want  float64
	}{
		{"unverified record against a probed table", kernelrank.Unverified, 48},
		{"probed record against a probed table", kernelrank.Probed, 40},
		{"measured record against a probed table", kernelrank.Measured, 40},
	} {
		gb10.Facts = fact(40, tt.basis)
		if got := kernelrank.LookupDeviceFacts(gb10).SMs; got.Value != tt.want {
			t.Errorf("%s: SM count %g (%s), want %g", tt.name, got.Value, got.Basis, tt.want)
		}
	}

	// The L4's table entry is a datasheet row. A record that asked the
	// device outranks it, and an unverified record stands on the tie.
	l4dev := kernelrank.Device{Product: l4, Arch: "sm_89"}
	table := kernelrank.LookupDeviceFacts(l4dev).SMs
	if table.Basis != kernelrank.Unverified || table.Value <= 0 {
		t.Fatalf("L4 table entry %+v, want an unverified count", table)
	}
	for _, b := range []kernelrank.Basis{kernelrank.Probed, kernelrank.Unverified} {
		l4dev.Facts = fact(table.Value+2, b)
		if got := kernelrank.LookupDeviceFacts(l4dev).SMs; got.Value != table.Value+2 || got.Basis != b {
			t.Errorf("%s record against an unverified table: %+v, want the record's %g", b, got, table.Value+2)
		}
	}
}
