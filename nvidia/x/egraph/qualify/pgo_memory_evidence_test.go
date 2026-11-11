package qualify

import (
	"slices"
	"testing"
)

func TestPGOMemoryCauseRequiresExplicitEvidence(t *testing.T) {
	tests := []struct {
		name string
		obs  KernelObservation
		want []BottleneckKind
	}{
		{"low occupancy one register", KernelObservation{AchievedOccupancy: .15, Registers: 1}, nil},
		{"low occupancy 64 registers", KernelObservation{AchievedOccupancy: .15, Registers: 64}, nil},
		{"low occupancy 128 registers", KernelObservation{AchievedOccupancy: .15, Registers: 128}, nil},
		{"unknown register count", KernelObservation{AchievedOccupancy: .15}, nil},
		{"explicit memory without occupancy", KernelObservation{MemoryBoundKV: true}, []BottleneckKind{BottleneckMemoryBoundKV}},
		{"explicit memory low registers", KernelObservation{MemoryBoundKV: true, AchievedOccupancy: .15, Registers: 64}, []BottleneckKind{BottleneckMemoryBoundKV}},
		{"existing high register category", KernelObservation{AchievedOccupancy: .15, Registers: 129}, []BottleneckKind{BottleneckLowOccupancy}},
		{"independent measured categories", KernelObservation{AchievedOccupancy: .15, Registers: 64, SharedBankConflict: .2, WGMMASerialized: true, SpillStoreBytes: 8}, []BottleneckKind{BottleneckBankConflict, BottleneckWGMMASerial, BottleneckRegisterSpill}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := ClassifyBottlenecks(tt.obs); !slices.Equal(got, tt.want) {
				t.Fatalf("ClassifyBottlenecks(%+v) = %v, want %v", tt.obs, got, tt.want)
			}
		})
	}
}
