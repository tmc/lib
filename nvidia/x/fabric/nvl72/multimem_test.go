package nvl72

import (
	"errors"
	"math"
	"reflect"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cuda"
)

func TestNewPlanValidationAndTopology(t *testing.T) {
	tests := []struct {
		name            string
		cfg             MultimemPlanConfig
		wantErr         bool
		wantUnsupported bool
		wantHardwareMM  bool
		wantLDInst      string
		wantRedInst     string
		wantStInst      string
		wantVectors     int
	}{
		{
			name: "SM100aNVSwitchMulticastFP32Add",
			cfg: MultimemPlanConfig{
				WorldSize:  4,
				Rank:       0,
				Bytes:      4096,
				Op:         OpAdd,
				Prec:       PrecFP32,
				Topology:   TopoNVSwitchMulticast,
				TargetArch: "sm_100a",
			},
			wantHardwareMM: true,
			wantLDInst:     "multimem.ld_reduce.relaxed.sys.global.add.v4.f32",
			wantRedInst:    "multimem.red.relaxed.sys.global.add.v4.f32",
			wantStInst:     "multimem.st.relaxed.sys.global.v4.f32",
			wantVectors:    256,
		},
		{
			name: "SM90aNVSwitchMulticastBF16x2Add",
			cfg: MultimemPlanConfig{
				WorldSize:  8,
				Rank:       3,
				Bytes:      1024,
				Op:         OpAdd,
				Prec:       PrecBF16x2,
				Topology:   TopoNVSwitchMulticast,
				TargetArch: "sm_90a",
			},
			wantHardwareMM: true,
			wantLDInst:     "multimem.ld_reduce.relaxed.sys.global.add.v4.bf16x2",
			wantRedInst:    "multimem.red.relaxed.sys.global.add.v4.bf16x2",
			wantStInst:     "multimem.st.relaxed.sys.global.v4.f32",
			wantVectors:    64,
		},
		{
			name: "SM121aNVSwitchMulticastRefused",
			cfg: MultimemPlanConfig{
				WorldSize:        2,
				Rank:             0,
				Bytes:            4096,
				Op:               OpAdd,
				Prec:             PrecFP32,
				Topology:         TopoNVSwitchMulticast,
				TargetArch:       "sm_121a",
				AllowP2PFallback: true,
			},
			wantErr:         true,
			wantUnsupported: true,
		},
		{
			name: "SM121aSingleSocketRefused",
			cfg: MultimemPlanConfig{
				WorldSize:        2,
				Rank:             0,
				Bytes:            4096,
				Op:               OpAdd,
				Prec:             PrecFP32,
				Topology:         TopoSingleSocket,
				TargetArch:       "sm_121a",
				AllowP2PFallback: true,
			},
			wantErr:         true,
			wantUnsupported: true,
		},
		{
			name: "SM100aSingleSocketRefused",
			cfg: MultimemPlanConfig{
				WorldSize:  2,
				Rank:       0,
				Bytes:      4096,
				Op:         OpAdd,
				Prec:       PrecFP32,
				Topology:   TopoSingleSocket,
				TargetArch: "sm_100a",
			},
			wantErr:         true,
			wantUnsupported: true,
		},
		{
			name: "SM121aP2PDirectFallbackAdmitted",
			cfg: MultimemPlanConfig{
				WorldSize:        2,
				Rank:             1,
				Bytes:            2048,
				Op:               OpAdd,
				Prec:             PrecFP32,
				Topology:         TopoP2PDirect,
				TargetArch:       "sm_121a",
				AllowP2PFallback: true,
			},
			wantHardwareMM: false,
			wantVectors:    128,
		},
		{
			name: "SM121aP2PDirectWithoutFallbackRefused",
			cfg: MultimemPlanConfig{
				WorldSize:        2,
				Rank:             0,
				Bytes:            2048,
				Op:               OpAdd,
				Prec:             PrecFP32,
				Topology:         TopoP2PDirect,
				TargetArch:       "sm_121a",
				AllowP2PFallback: false,
			},
			wantErr:         true,
			wantUnsupported: true,
		},
		{
			name: "InvalidWorldSizeOne",
			cfg: MultimemPlanConfig{
				WorldSize:  1,
				Rank:       0,
				Bytes:      4096,
				Op:         OpAdd,
				Prec:       PrecFP32,
				Topology:   TopoNVSwitchMulticast,
				TargetArch: "sm_100a",
			},
			wantErr: true,
		},
		{
			name: "InvalidRankOutOfBounds",
			cfg: MultimemPlanConfig{
				WorldSize:  4,
				Rank:       4,
				Bytes:      4096,
				Op:         OpAdd,
				Prec:       PrecFP32,
				Topology:   TopoNVSwitchMulticast,
				TargetArch: "sm_100a",
			},
			wantErr: true,
		},
		{
			name: "UnalignedBytes",
			cfg: MultimemPlanConfig{
				WorldSize:  4,
				Rank:       0,
				Bytes:      4090,
				Op:         OpAdd,
				Prec:       PrecFP32,
				Topology:   TopoNVSwitchMulticast,
				TargetArch: "sm_100a",
			},
			wantErr: true,
		},
		{
			name: "ZeroBytes",
			cfg: MultimemPlanConfig{
				WorldSize:  4,
				Rank:       0,
				Bytes:      0,
				Op:         OpAdd,
				Prec:       PrecFP32,
				Topology:   TopoNVSwitchMulticast,
				TargetArch: "sm_100a",
			},
			wantErr: true,
		},
		{
			name: "UnsupportedTargetArchSM80",
			cfg: MultimemPlanConfig{
				WorldSize:  4,
				Rank:       0,
				Bytes:      4096,
				Op:         OpAdd,
				Prec:       PrecFP32,
				Topology:   TopoNVSwitchMulticast,
				TargetArch: "sm_80",
			},
			wantErr:         true,
			wantUnsupported: true,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			plan, err := NewMultimemPlan(tc.cfg)
			if (err != nil) != tc.wantErr {
				t.Fatalf("NewPlan() error = %v, wantErr %v", err, tc.wantErr)
			}
			if tc.wantErr {
				if tc.wantUnsupported && !errors.Is(err, cuda.ErrUnsupported) {
					t.Errorf("NewPlan() error = %v, want errors.Is(_, cudaerrors.ErrUnsupported)", err)
				}
				return
			}
			if got := plan.UsesHardwareMultimem(); got != tc.wantHardwareMM {
				t.Errorf("UsesHardwareMultimem() = %v, want %v", got, tc.wantHardwareMM)
			}
			if got := plan.LDReduceInstruction(); got != tc.wantLDInst {
				t.Errorf("LDReduceInstruction() = %q, want %q", got, tc.wantLDInst)
			}
			if got := plan.RedInstruction(); got != tc.wantRedInst {
				t.Errorf("RedInstruction() = %q, want %q", got, tc.wantRedInst)
			}
			if got := plan.StoreInstruction(); got != tc.wantStInst {
				t.Errorf("StoreInstruction() = %q, want %q", got, tc.wantStInst)
			}
			if got := plan.Vectors(); got != tc.wantVectors {
				t.Errorf("Vectors() = %d, want %d", got, tc.wantVectors)
			}
			if got := plan.ThroughputState(); got != StateUnmeasured {
				t.Errorf("ThroughputState() = %q, want %q", got, StateUnmeasured)
			}
			if err := plan.VerifyHardwareClique(); !errors.Is(err, cuda.ErrHardwarePending) {
				t.Errorf("VerifyHardwareClique() = %v, want errors.Is(_, cudaerrors.ErrHardwarePending)", err)
			}
		})
	}
}

func TestSimulateAllReduce(t *testing.T) {
	ranks := [][]float32{
		{1.5, -4.0, 10.0, 0.25, 8.0, -1.0, 3.0, 7.0},
		{2.5, 6.0, -3.0, 0.75, 2.0, -5.0, 9.0, 1.0},
		{-1.0, 2.0, 5.0, 1.00, 4.0, 0.0, 6.0, -2.0},
		{5.0, -1.0, 4.0, 2.00, -2.0, 3.0, 0.0, 4.0},
	}

	tests := []struct {
		name string
		op   ReduceOp
		want []float32
	}{
		{
			name: "OpAdd",
			op:   OpAdd,
			want: []float32{8.0, 3.0, 16.0, 4.0, 12.0, -3.0, 18.0, 10.0},
		},
		{
			name: "OpMin",
			op:   OpMin,
			want: []float32{-1.0, -4.0, -3.0, 0.25, -2.0, -5.0, 0.0, -2.0},
		},
		{
			name: "OpMax",
			op:   OpMax,
			want: []float32{5.0, 6.0, 10.0, 2.0, 8.0, 3.0, 9.0, 7.0},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			plan, err := NewMultimemPlan(MultimemPlanConfig{
				WorldSize:  4,
				Rank:       0,
				Bytes:      32,
				Op:         tc.op,
				Prec:       PrecFP32,
				Topology:   TopoNVSwitchMulticast,
				TargetArch: "sm_100a",
			})
			if err != nil {
				t.Fatalf("NewPlan: %v", err)
			}
			got, err := plan.SimulateAllReduce(ranks)
			if err != nil {
				t.Fatalf("SimulateAllReduce: %v", err)
			}
			if !reflect.DeepEqual(got, tc.want) {
				t.Errorf("SimulateAllReduce(%s) = %v, want %v", tc.op, got, tc.want)
			}
		})
	}

	plan, err := NewMultimemPlan(MultimemPlanConfig{
		WorldSize:        2,
		Rank:             0,
		Bytes:            16,
		Op:               OpAdd,
		Prec:             PrecFP32,
		Topology:         TopoP2PDirect,
		TargetArch:       "sm_121a",
		AllowP2PFallback: true,
	})
	if err != nil {
		t.Fatalf("NewPlan: %v", err)
	}
	if _, err := plan.SimulateAllReduce([][]float32{{1, 2, 3, 4}}); err == nil {
		t.Errorf("SimulateAllReduce with wrong rank count succeeded, want error")
	}
	if _, err := plan.SimulateAllReduce([][]float32{{1, 2, 3, 4}, {1, 2}}); err == nil {
		t.Errorf("SimulateAllReduce with mismatched vector length succeeded, want error")
	}
	if _, err := plan.SimulateAllReduce([][]float32{{float32(math.NaN()), 1, 2, 3}, {1, 2, 3, 4}}); err == nil {
		t.Errorf("SimulateAllReduce with NaN input succeeded, want error")
	}
}

func TestEmitCUDA(t *testing.T) {
	t.Run("SM100aHardwareMultimemFP32", func(t *testing.T) {
		plan, err := NewMultimemPlan(MultimemPlanConfig{
			WorldSize:  4,
			Rank:       0,
			Bytes:      4096,
			Op:         OpAdd,
			Prec:       PrecFP32,
			Topology:   TopoNVSwitchMulticast,
			TargetArch: "sm_100a",
		})
		if err != nil {
			t.Fatalf("NewPlan: %v", err)
		}
		src, err := plan.EmitCUDA("ofa_multimem_allreduce_fp32")
		if err != nil {
			t.Fatalf("EmitCUDA: %v", err)
		}
		for _, want := range []string{
			"__device__ __forceinline__ void ofa_multimem_allreduce_fp32(",
			"multimem.ld_reduce.relaxed.sys.global.add.v4.f32",
			"multimem.st.relaxed.sys.global.v4.f32",
		} {
			if !strings.Contains(src, want) {
				t.Errorf("EmitCUDA missing %q in:\n%s", want, src)
			}
		}
	})

	t.Run("SM90aHardwareMultimemBF16x2", func(t *testing.T) {
		plan, err := NewMultimemPlan(MultimemPlanConfig{
			WorldSize:  8,
			Rank:       0,
			Bytes:      2048,
			Op:         OpAdd,
			Prec:       PrecBF16x2,
			Topology:   TopoNVSwitchMulticast,
			TargetArch: "sm_90a",
		})
		if err != nil {
			t.Fatalf("NewPlan: %v", err)
		}
		src, err := plan.EmitCUDA("ofa_multimem_allreduce_bf16x2")
		if err != nil {
			t.Fatalf("EmitCUDA: %v", err)
		}
		for _, want := range []string{
			"__device__ __forceinline__ void ofa_multimem_allreduce_bf16x2(",
			"multimem.ld_reduce.relaxed.sys.global.add.v4.bf16x2",
			"multimem.st.relaxed.sys.global.v4.f32",
		} {
			if !strings.Contains(src, want) {
				t.Errorf("EmitCUDA missing %q in:\n%s", want, src)
			}
		}
	})

	t.Run("SM121aP2PFallback", func(t *testing.T) {
		plan, err := NewMultimemPlan(MultimemPlanConfig{
			WorldSize:        2,
			Rank:             0,
			Bytes:            4096,
			Op:               OpAdd,
			Prec:             PrecFP32,
			Topology:         TopoP2PDirect,
			TargetArch:       "sm_121a",
			AllowP2PFallback: true,
		})
		if err != nil {
			t.Fatalf("NewPlan: %v", err)
		}
		if _, err := plan.EmitCUDA(""); err == nil {
			t.Fatalf("EmitCUDA(\"\") succeeded, want error")
		}
		if _, err := plan.EmitCUDA("123invalid"); err == nil {
			t.Fatalf("EmitCUDA(\"123invalid\") succeeded, want error")
		}
		src, err := plan.EmitCUDA("ofa_p2p_allreduce_fp32")
		if err != nil {
			t.Fatalf("EmitCUDA: %v", err)
		}
		for _, want := range []string{
			"__device__ __forceinline__ void ofa_p2p_allreduce_fp32(",
			"const float4* const* __restrict__ peer_ptrs",
			"acc.x += val.x;",
			"dst_out[v] = acc;",
		} {
			if !strings.Contains(src, want) {
				t.Errorf("EmitCUDA missing %q in:\n%s", want, src)
			}
		}
		if strings.Contains(src, "multimem.ld_reduce") {
			t.Errorf("P2P fallback CUDA unexpectedly emitted hardware multimem.ld_reduce:\n%s", src)
		}
	})
}
