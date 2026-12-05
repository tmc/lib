package tilesync_test

import (
	"errors"
	"testing"

	"github.com/tmc/lib/nvidia/x/cuda/graph"
	"github.com/tmc/lib/nvidia/x/tile/tilesync"
)

func gb10GreenPlan(t *testing.T, fracCompute, fracDecode float64) graph.Plan {
	t.Helper()
	g := graph.Granularity{
		Min:                8,
		Alignment:          8,
		Groups:             6,
		IgnoreCoscheduling: true,
	}
	plan, err := graph.ComputePlan("sm_121a", tilesync.DefaultGB10SMs, g, []graph.Spec{
		{Role: graph.RoleCompute, Fraction: fracCompute},
		{Role: graph.RoleDecode, Fraction: fracDecode},
	})
	if err != nil {
		t.Fatalf("ComputePlan: %v", err)
	}
	return plan
}

func TestCheckAdmission(t *testing.T) {
	map24, err := tilesync.NewOneToOne(24)
	if err != nil {
		t.Fatal(err)
	}
	map48, err := tilesync.NewOneToOne(48)
	if err != nil {
		t.Fatal(err)
	}
	streamK, err := tilesync.NewStreamK(32, 2)
	if err != nil {
		t.Fatal(err)
	}

	plan24x24 := gb10GreenPlan(t, 0.5, 0.5)
	plan32x16 := gb10GreenPlan(t, 2.0/3.0, 1.0/3.0)

	overlappingPlan := plan24x24
	overlappingPlan.Partitions = append([]graph.Partition(nil), plan24x24.Partitions...)
	overlappingPlan.Partitions[1].Mask = overlappingPlan.Partitions[0].Mask

	tests := []struct {
		name    string
		adm     tilesync.Admission
		m       tilesync.TileMap
		wantErr error
	}{
		{
			name: "rejects shared context cross-stream spin-wait",
			adm: tilesync.Admission{
				Mode:      tilesync.ProgressSharedContext,
				TotalSMs:  tilesync.DefaultGB10SMs,
				SpinLimit: tilesync.DefaultSpinLimit,
			},
			m:       map48,
			wantErr: tilesync.ErrAdmissionDenied,
		},
		{
			name: "rejects zero spin limit",
			adm: tilesync.Admission{
				Mode:      tilesync.ProgressCoResidentGrid,
				TotalSMs:  tilesync.DefaultGB10SMs,
				SpinLimit: 0,
			},
			m:       map24,
			wantErr: tilesync.ErrAdmissionDenied,
		},
		{
			name: "admits co-resident grid fitting 48 SMs at 1 CTA/SM",
			adm: tilesync.Admission{
				Mode:      tilesync.ProgressCoResidentGrid,
				TotalSMs:  tilesync.DefaultGB10SMs,
				SpinLimit: tilesync.DefaultSpinLimit,
			},
			m: map24, // 24 producers + 24 consumers = 48 CTAs
		},
		{
			name: "admits co-resident grid fitting 48 SMs at 2 CTAs/SM",
			adm: tilesync.Admission{
				Mode:               tilesync.ProgressCoResidentGrid,
				TotalSMs:           tilesync.DefaultGB10SMs,
				MaxActiveCTAsPerSM: 2,
				SpinLimit:          tilesync.DefaultSpinLimit,
			},
			m: map48, // 48 producers + 48 consumers = 96 CTAs
		},
		{
			name: "rejects co-resident grid exceeding SM capacity",
			adm: tilesync.Admission{
				Mode:               tilesync.ProgressCoResidentGrid,
				TotalSMs:           tilesync.DefaultGB10SMs,
				MaxActiveCTAsPerSM: 1,
				SpinLimit:          tilesync.DefaultSpinLimit,
			},
			m:       map48, // 96 CTAs > 48 slots
			wantErr: tilesync.ErrAdmissionDenied,
		},
		{
			name: "admits disjoint GB10 green plan 24+24 for Stream-K",
			adm: tilesync.Admission{
				Mode:         tilesync.ProgressDisjointGreenSMs,
				GreenPlan:    &plan24x24,
				ProducerRole: graph.RoleCompute,
				ConsumerRole: graph.RoleDecode,
				SpinLimit:    tilesync.DefaultSpinLimit,
			},
			m: streamK,
		},
		{
			name: "admits disjoint GB10 green plan 32+16 with explicit TotalSMs",
			adm: tilesync.Admission{
				Mode:         tilesync.ProgressDisjointGreenSMs,
				TotalSMs:     tilesync.DefaultGB10SMs,
				GreenPlan:    &plan32x16,
				ProducerRole: graph.RoleCompute,
				ConsumerRole: graph.RoleDecode,
				SpinLimit:    tilesync.DefaultSpinLimit,
			},
			m: streamK,
		},
		{
			name: "rejects disjoint mode without green plan",
			adm: tilesync.Admission{
				Mode:         tilesync.ProgressDisjointGreenSMs,
				ProducerRole: graph.RoleCompute,
				ConsumerRole: graph.RoleDecode,
				SpinLimit:    tilesync.DefaultSpinLimit,
			},
			m:       map48,
			wantErr: tilesync.ErrAdmissionDenied,
		},
		{
			name: "rejects disjoint mode with same role",
			adm: tilesync.Admission{
				Mode:         tilesync.ProgressDisjointGreenSMs,
				GreenPlan:    &plan24x24,
				ProducerRole: graph.RoleCompute,
				ConsumerRole: graph.RoleCompute,
				SpinLimit:    tilesync.DefaultSpinLimit,
			},
			m:       map48,
			wantErr: tilesync.ErrAdmissionDenied,
		},
		{
			name: "rejects disjoint mode with missing role",
			adm: tilesync.Admission{
				Mode:         tilesync.ProgressDisjointGreenSMs,
				GreenPlan:    &plan24x24,
				ProducerRole: graph.RoleCompute,
				ConsumerRole: graph.RoleFabric,
				SpinLimit:    tilesync.DefaultSpinLimit,
			},
			m:       map48,
			wantErr: tilesync.ErrAdmissionDenied,
		},
		{
			name: "rejects disjoint mode with overlapping partition masks",
			adm: tilesync.Admission{
				Mode:         tilesync.ProgressDisjointGreenSMs,
				GreenPlan:    &overlappingPlan,
				ProducerRole: graph.RoleCompute,
				ConsumerRole: graph.RoleDecode,
				SpinLimit:    tilesync.DefaultSpinLimit,
			},
			m:       map48,
			wantErr: tilesync.ErrAdmissionDenied,
		},
		{
			name: "rejects mismatched TotalSMs vs GreenPlan",
			adm: tilesync.Admission{
				Mode:         tilesync.ProgressDisjointGreenSMs,
				TotalSMs:     132,
				GreenPlan:    &plan24x24,
				ProducerRole: graph.RoleCompute,
				ConsumerRole: graph.RoleDecode,
				SpinLimit:    tilesync.DefaultSpinLimit,
			},
			m:       map48,
			wantErr: tilesync.ErrAdmissionDenied,
		},
		{
			name: "rejects invalid tile map",
			adm: tilesync.Admission{
				Mode:      tilesync.ProgressCoResidentGrid,
				TotalSMs:  tilesync.DefaultGB10SMs,
				SpinLimit: tilesync.DefaultSpinLimit,
			},
			m:       tilesync.TileMap{},
			wantErr: tilesync.ErrInvalidTileMap,
		},
		{
			name: "rejects unknown progress mode",
			adm: tilesync.Admission{
				Mode:      tilesync.ProgressMode(99),
				TotalSMs:  tilesync.DefaultGB10SMs,
				SpinLimit: tilesync.DefaultSpinLimit,
			},
			m:       map24,
			wantErr: tilesync.ErrAdmissionDenied,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			err := tilesync.CheckAdmission(tc.adm, tc.m)
			if tc.wantErr != nil {
				if !errors.Is(err, tc.wantErr) {
					t.Fatalf("CheckAdmission() = %v, want %v", err, tc.wantErr)
				}
				return
			}
			if err != nil {
				t.Fatalf("CheckAdmission() unexpected error: %v", err)
			}
		})
	}
}
