package kernelrank_test

import (
	"crypto/sha256"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"os"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/egraph/kernelrank"
)

// TestL2Fact checks the GB10's L2 capacity record: the size the driver
// reports, marked probed. It is not a measured capacity, and the record
// must not claim one until a sweep of working-set sizes finds the knee.
func TestL2Fact(t *testing.T) {
	dev := gb10Device(t)
	f := kernelrank.LookupDeviceFacts(dev).L2Bytes
	if f.Value != 24<<20 || f.Basis != kernelrank.Probed || len(f.SourceSHA256) != 64 || !strings.Contains(f.Note, "not measured") {
		t.Fatalf("L2 fact %+v; want 24 MiB, probed, citing its source and saying it is not measured", f)
	}

	// A probed capacity serves a strict model: work that touches its
	// bytes again is split by level, and a launch that runs after more
	// than the capacity of other traffic is counted cold.
	zero := 0
	cand := func(ws, reuse int64) kernelrank.Candidate {
		return kernelrank.Candidate{
			Name: "sweep",
			Launches: []kernelrank.Launch{{Kernel: "k", Count: 1, Grid: [3]uint32{48, 1, 1}, Block: [3]uint32{128, 1, 1},
				Registers: &zero, StaticShared: &zero, FrameBytes: &zero, ReuseBytes: &reuse}},
			Work: kernelrank.Work{ReadBytes: 4 * ws, WorkingSetBytes: ws, Access: kernelrank.Sweep, Derivation: "test"},
		}
	}
	facts := kernelrank.LookupDeviceFacts(dev)
	for _, tt := range []struct {
		ws, reuse int64
		dram, l2  float64
		cold      int
	}{
		{12 << 20, 0, 12 << 20, 36 << 20, 0},
		{24 << 20, 24<<20 - 1, 24 << 20, 72 << 20, 0},
		{24<<20 + 1, 24 << 20, 4 * (24<<20 + 1), 0, 1},
		{48 << 20, 48 << 20, 192 << 20, 0, 1},
	} {
		got, err := kernelrank.Extract(facts, cand(tt.ws, tt.reuse), false)
		if err != nil || got.DRAMBytes != tt.dram || got.L2Bytes != tt.l2 || got.ColdLaunches != tt.cold {
			t.Errorf("working set %d, reuse distance %d: DRAM %g L2 %g cold %d, %v; want %g, %g and %d",
				tt.ws, tt.reuse, got.DRAMBytes, got.L2Bytes, got.ColdLaunches, err, tt.dram, tt.l2, tt.cold)
		}
	}
	// Without the fact the same candidate is declined.
	bare := dev
	bare.Facts = map[string]kernelrank.Fact{}
	for k, f := range dev.Facts {
		if k != kernelrank.FactL2Bytes {
			bare.Facts[k] = f
		}
	}
	if _, err := kernelrank.Extract(kernelrank.LookupDeviceFacts(bare), cand(12<<20, 0), false); !errors.Is(err, kernelrank.ErrUnknown) || !strings.Contains(err.Error(), "L2 capacity") {
		t.Errorf("no L2 fact: %v; want ErrUnknown naming the L2 capacity", err)
	}
}

// l2Facts names the probe's facts file the L2 record cites. It has no
// default: the file is not in the repository.
var l2Facts = flag.String("kernelrank.l2facts", "", "the prefetch probe's facts file, to check the GB10 L2 fact against")

// TestL2FactFile checks the L2 record against the facts file it cites.
func TestL2FactFile(t *testing.T) {
	f := kernelrank.LookupDeviceFacts(gb10Device(t)).L2Bytes
	if *l2Facts == "" {
		t.Skip("NOT COMPUTED: -kernelrank.l2facts is not set; 0 of 1 L2 facts checked against its source")
	}
	b, err := os.ReadFile(*l2Facts)
	if err != nil {
		t.Fatal(err)
	}
	if got := fmt.Sprintf("%x", sha256.Sum256(b)); got != f.SourceSHA256 {
		t.Fatalf("facts file digest %s, record cites %s", got, f.SourceSHA256)
	}
	var file struct {
		Device  string  `json:"device"`
		L2Bytes float64 `json:"l2_bytes"`
	}
	if err := json.Unmarshal(b, &file); err != nil {
		t.Fatal(err)
	}
	if file.Device != "NVIDIA GB10" || file.L2Bytes != f.Value {
		t.Errorf("facts file reports %g bytes of L2 on %q; record says %g on NVIDIA GB10", file.L2Bytes, file.Device, f.Value)
	}
	t.Log("1 of 1 L2 facts checked against its source")
}
