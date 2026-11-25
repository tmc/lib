package contract_test

import (
	"encoding/json"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/ir/contract"
)

func TestClauseAllValid(t *testing.T) {
	all := contract.AllClauses()
	if len(all) != 7 {
		t.Fatalf("AllClauses() returned %d clauses, want 7", len(all))
	}
	for _, cl := range all {
		if !cl.Valid() {
			t.Errorf("clause %q reported invalid", cl)
		}
	}
	if contract.Clause("unknown_clause").Valid() {
		t.Error("unknown clause reported valid")
	}
}

func TestCheckHostLaunch(t *testing.T) {
	baseContract := contract.LaunchContract{
		KernelName: "mxfp8_matmul",
		TargetArch: "sm_103a",
		Grid: contract.DimBounds{
			Min: contract.Dim3{X: 1, Y: 1, Z: 1},
			Max: contract.Dim3{X: 1024, Y: 1024, Z: 1},
		},
		Block: contract.DimBounds{
			Min: contract.Dim3{X: 128, Y: 1, Z: 1},
			Max: contract.Dim3{X: 256, Y: 1, Z: 1},
		},
		Cluster: contract.DimBounds{
			Min: contract.Dim3{X: 2, Y: 1, Z: 1},
			Max: contract.Dim3{X: 2, Y: 1, Z: 1},
		},
		TMEMCols:  256,
		CTA2Group: true,
		Tensors: []contract.TensorDesc{
			{
				Name:      "A",
				Role:      contract.RoleInput,
				Shape:     []int64{256, 128},
				Strides:   []int64{128, 1},
				TileShape: []int64{128, 128},
				ElemBytes: 1,
				TMA:       true,
			},
			{
				Name:      "SA",
				Role:      contract.RoleScale,
				Shape:     []int64{4, 256},
				Strides:   []int64{256, 1},
				TileShape: []int64{4, 128},
				ElemBytes: 1,
				TMA:       true,
			},
			{
				Name:      "C",
				Role:      contract.RoleOutput,
				Shape:     []int64{256, 256},
				Strides:   []int64{256, 1},
				TileShape: []int64{128, 128},
				ElemBytes: 2,
				TMA:       true,
			},
		},
		Clauses: []contract.Clause{
			contract.ClauseNoOOB,
			contract.ClauseTMA16BAligned,
			contract.ClauseWritesAllElems,
			contract.ClauseTMEMLifecycle,
		},
	}

	validLaunch := contract.HostLaunch{
		KernelName: "mxfp8_matmul",
		TargetArch: "sm_103a",
		Grid:       contract.Dim3{X: 2, Y: 2, Z: 1},
		Block:      contract.Dim3{X: 128, Y: 1, Z: 1},
		Cluster:    contract.Dim3{X: 2, Y: 1, Z: 1},
		Tensors: []contract.HostTensor{
			{Name: "A", BaseAddr: 0x1000, Shape: []int64{256, 128}, Strides: []int64{128, 1}, ElemBytes: 1},
			{Name: "SA", BaseAddr: 0x2000, Shape: []int64{4, 256}, Strides: []int64{256, 1}, ElemBytes: 1},
			{Name: "C", BaseAddr: 0x3000, Shape: []int64{256, 256}, Strides: []int64{256, 1}, ElemBytes: 2},
		},
	}

	tests := []struct {
		name    string
		mutate  func(c *contract.LaunchContract, l *contract.HostLaunch)
		wantErr string
	}{
		{
			name: "valid_mxfp8_launch",
		},
		{
			name: "unaligned_tma_base_addr",
			mutate: func(_ *contract.LaunchContract, l *contract.HostLaunch) {
				l.Tensors[0].BaseAddr = 0x1008
			},
			wantErr: "tma_16b_aligned",
		},
		{
			name: "unaligned_128x4_scale_tile",
			mutate: func(c *contract.LaunchContract, l *contract.HostLaunch) {
				c.Tensors[1].Shape = []int64{256, 4}
				c.Tensors[1].Strides = []int64{4, 1}
				c.Tensors[1].TileShape = []int64{128, 4}
				l.Tensors[1].Shape = []int64{256, 4}
				l.Tensors[1].Strides = []int64{4, 1}
			},
			wantErr: "tma_16b_aligned",
		},
		{
			name: "incomplete_grid_coverage",
			mutate: func(_ *contract.LaunchContract, l *contract.HostLaunch) {
				l.Grid = contract.Dim3{X: 1, Y: 2, Z: 1}
			},
			wantErr: "writes_all_elems",
		},
		{
			name: "invalid_tmem_cols",
			mutate: func(c *contract.LaunchContract, _ *contract.HostLaunch) {
				c.TMEMCols = 600
			},
			wantErr: "tmem_lifecycle",
		},
		{
			name: "cg2_odd_cluster",
			mutate: func(c *contract.LaunchContract, l *contract.HostLaunch) {
				c.Cluster.Min = contract.Dim3{X: 1, Y: 1, Z: 1}
				l.Cluster = contract.Dim3{X: 1, Y: 1, Z: 1}
			},
			wantErr: "tmem_lifecycle",
		},
		{
			name: "zero_grid_dim",
			mutate: func(_ *contract.LaunchContract, l *contract.HostLaunch) {
				l.Grid = contract.Dim3{X: 0, Y: 2, Z: 1}
			},
			wantErr: "strictly positive",
		},
		{
			name: "target_arch_mismatch",
			mutate: func(_ *contract.LaunchContract, l *contract.HostLaunch) {
				l.TargetArch = "sm_90a"
			},
			wantErr: "target arch",
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			c := baseContract
			c.Tensors = append([]contract.TensorDesc(nil), baseContract.Tensors...)
			c.Clauses = append([]contract.Clause(nil), baseContract.Clauses...)
			l := validLaunch
			l.Tensors = append([]contract.HostTensor(nil), validLaunch.Tensors...)
			if tc.mutate != nil {
				tc.mutate(&c, &l)
			}
			err := contract.CheckHostLaunch(c, l)
			if tc.wantErr == "" {
				if err != nil {
					t.Fatalf("CheckHostLaunch() unexpected error: %v", err)
				}
				return
			}
			if err == nil || !strings.Contains(err.Error(), tc.wantErr) {
				t.Fatalf("CheckHostLaunch() error = %v, want substring %q", err, tc.wantErr)
			}
		})
	}
}

func TestProofCertificateJSONAndDigest(t *testing.T) {
	irBytes := []byte("cuda_tile.module @matmul {}")
	cubinBytes := []byte{0x7f, 'E', 'L', 'F', 0x02, 0x01}

	cert := &contract.ProofCertificate{
		KernelName:       "bf16_matmul",
		IRSHA256:         contract.SHA256Hex(irBytes),
		CubinSHA256:      contract.SHA256Hex(cubinBytes),
		TargetArch:       "sm_103a",
		Clauses:          []contract.Clause{contract.ClauseNoOOB, contract.ClauseTMA16BAligned},
		Prover:           contract.ProverLean4,
		ToolchainVersion: "Lean 4.36.0",
		ZeroSorryAx:      true,
		VerifiedAt:       time.Date(2026, 11, 25, 8, 0, 0, 0, time.UTC),
	}

	raw, err := json.Marshal(cert)
	if err != nil {
		t.Fatalf("json.Marshal: %v", err)
	}
	var decoded contract.ProofCertificate
	if err := json.Unmarshal(raw, &decoded); err != nil {
		t.Fatalf("json.Unmarshal: %v", err)
	}

	if err := decoded.VerifyDigest(irBytes, cubinBytes); err != nil {
		t.Fatalf("VerifyDigest valid: %v", err)
	}
	if err := decoded.VerifyDigest([]byte("tampered"), cubinBytes); err == nil {
		t.Fatal("VerifyDigest accepted tampered IR")
	}
	if err := decoded.VerifyDigest(irBytes, []byte("tampered")); err == nil {
		t.Fatal("VerifyDigest accepted tampered cubin")
	}
	if err := decoded.VerifyDigest(irBytes, nil); err == nil {
		t.Fatal("VerifyDigest accepted missing cubin when certificate binds one")
	}

	badLean := decoded
	badLean.ZeroSorryAx = false
	if err := badLean.VerifyDigest(irBytes, cubinBytes); err == nil {
		t.Fatal("VerifyDigest accepted lean4 certificate with zero_sorry_ax=false")
	}
}
