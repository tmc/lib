package lower

import (
	"testing"

	"github.com/tmc/lib/nvidia/x/isa/devicetable"
)

func TestPlanLocalityPlacement(t *testing.T) {
	domains := []devicetable.LocalityProfile{
		{Domain: 1, SMs: 8, L2Bytes: 128},
		{Domain: 0, SMs: 8, L2Bytes: 128},
	}
	for _, tt := range []struct {
		name string
		work LocalityWorkload
		mode LocalityMode
	}{
		{"streaming", LocalityWorkload{WorkingSetBytes: 64}, Interleaved},
		{"reused", LocalityWorkload{WorkingSetBytes: 128, Reused: true}, DieLocal},
		{"large", LocalityWorkload{WorkingSetBytes: 129, Reused: true}, Interleaved},
		{"crossover", LocalityWorkload{WorkingSetBytes: 128, MaxLocalBytes: 64, Reused: true}, Interleaved},
		{"collective", LocalityWorkload{WorkingSetBytes: 1024, SMCollective: true}, SingleDieCompute},
	} {
		t.Run(tt.name, func(t *testing.T) {
			if got := PlanLocalityPlacement(domains, tt.work); got.Mode != tt.mode || got.ComputeDomain != 0 || got.MemoryDomain != 0 {
				t.Fatalf("placement = %+v, want %q domain 0", got, tt.mode)
			}
			if got := PlanLocalityPlacement(nil, tt.work); got.Mode != Interleaved {
				t.Fatalf("unmeasured placement = %+v", got)
			}
		})
	}
}

func TestLocalityCostOrdering(t *testing.T) {
	latency := devicetable.LocalityLatency{NearReadNs: 10, FarReadNs: 20, NearWriteNs: 10, FarWriteNs: 30}
	domains := []devicetable.LocalityProfile{
		{Domain: 0, SMs: 8, HBMReadGBps: 100, HBMWriteGBps: 50, L2: latency, HBM: latency},
		{Domain: 1, SMs: 8, HBMReadGBps: 100, HBMWriteGBps: 50, L2: latency, HBM: latency},
	}
	rate := func(mode LocalityMode, memory int, level string, write float64) float64 {
		p := LocalityPlacement{Mode: mode, ComputeDomain: 0, MemoryDomain: memory}
		bw, _ := localityRates(CostConfig{Locality: &p, LocalityDomains: domains, LocalityWriteFraction: write}, level, 200, 100)
		return bw
	}
	local, mixed, far := rate(DieLocal, 0, LevelL2, 0), rate(Interleaved, 0, LevelL2, 0), rate(CrossDie, 1, LevelL2, 0)
	if !(local > mixed && mixed > far && far > rate(CrossDie, 1, LevelL2, 1)) {
		t.Fatalf("L2 rates local=%g interleaved=%g far=%g", local, mixed, far)
	}
	if !(rate(Interleaved, 0, LevelDRAM, 0) > rate(DieLocal, 0, LevelDRAM, 0)) {
		t.Fatal("interleaved streaming did not use both domains")
	}
}
