package cudaoccupancy

import (
	"bufio"
	"os"
	"strconv"
	"strings"
	"testing"
)

func TestSM90RegisterPartitionBoundaries(t *testing.T) {
	for _, tt := range []struct {
		name                                     string
		regs, threads, wantRegisters, wantBlocks int
	}{
		{"five warps regs32", 32, 160, 12, 12},
		{"five warps regs33", 33, 160, 9, 9},
		{"five warps regs96", 96, 160, 4, 4},
		{"five warps regs97", 97, 160, 3, 3},
		{"actual regs119", 119, 160, 3, 3},
		{"actual regs122", 122, 160, 3, 3},
		{"five warps regs128", 128, 160, 3, 3},
		{"five warps regs129", 129, 160, 2, 2},
		{"two CTA last allocation", 168, 160, 2, 2},
		{"two CTA partition boundary", 169, 160, 1, 1},
		{"pooled model false two CTA", 200, 160, 1, 1},
		{"above pooled boundary", 201, 160, 1, 1},
		{"partial fifth warp", 129, 129, 2, 2},
		{"four warps regs129", 129, 128, 3, 3},
		{"eight warps regs129", 129, 256, 1, 1},
	} {
		t.Run(tt.name, func(t *testing.T) {
			k := KernelResource{Registers: tt.regs}
			r := k.CalculateDevice(SM90, tt.threads, 0)
			if !r.Available || r.RegLimit != tt.wantRegisters || r.ActiveBlocks != tt.wantBlocks {
				t.Fatalf("got %+v; want RegLimit=%d blocks=%d", r, tt.wantRegisters, tt.wantBlocks)
			}
			if r.TheoreticalWarps != tt.wantBlocks*((tt.threads+31)/32) {
				t.Fatal("register partition arithmetic changed logical warp count")
			}
		})
	}
	k := KernelResource{Registers: 33}
	if got := k.CalculateDevice(SM80, 160, 0); got.RegLimit != 10 {
		t.Fatalf("unreviewed architecture model changed: %+v", got)
	}
	k.Registers = 257
	if got := k.CalculateDevice(SM90, 160, 0); got.Available {
		t.Fatalf("unsupported SM90 register count presented as available: %+v", got)
	}
}

// The oracle is actual CPU execution of the retained standalone vendor header
// on chosen fixture properties, not an occupancy/device query on hardware.
func TestSM90RegisterBoundVendorCPUOracle(t *testing.T) {
	p := os.Getenv("SM90_VENDOR_ORACLE")
	if p == "" {
		t.Skip("explicit retained CPU oracle required")
	}
	f, err := os.Open(p)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	s := bufio.NewScanner(f)
	if !s.Scan() {
		t.Fatal("missing oracle header")
	}
	rows := 0
	for s.Scan() {
		fields := strings.Fields(s.Text())
		if len(fields) != 6 {
			t.Fatalf("bad oracle row %q", s.Text())
		}
		v := make([]int, 6)
		for i := range fields {
			v[i], err = strconv.Atoi(fields[i])
			if err != nil {
				t.Fatal(err)
			}
		}
		if v[2] != 0 {
			t.Fatalf("oracle status %d", v[2])
		}
		k := KernelResource{Registers: v[1]}
		r := k.CalculateDevice(SM90, v[0], 0)
		if v[1] > 256 {
			if r.Available {
				t.Fatal("unsupported count not held")
			}
			continue
		}
		limit := v[3]
		if v[1] == 0 {
			limit = SM90.MaxBlocksPerSM
		}
		if !r.Available || r.RegLimit != limit || r.ActiveBlocks != v[4] {
			t.Fatalf("threads=%d regs=%d got %+v want register bound %d blocks %d", v[0], v[1], r, limit, v[4])
		}
		rows++
	}
	if err := s.Err(); err != nil {
		t.Fatal(err)
	}
	if rows != 308 {
		t.Fatalf("oracle row count %d, want 308", rows)
	}
}
