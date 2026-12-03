package lean_test

import (
	"context"
	"os/exec"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/ir/contract"
	"github.com/tmc/lib/nvidia/x/ir/lean"
	"github.com/tmc/lib/nvidia/x/isa/tileir"
)

func buildBF16MatmulModule(t *testing.T) (*tileir.Module, contract.LaunchContract) {
	t.Helper()
	tvA := &tileir.TensorViewType{Shape: []int64{256, 128}, Strides: []int64{128, 1}, ElementType: tileir.BFloat16}
	tvB := &tileir.TensorViewType{Shape: []int64{128, 256}, Strides: []int64{256, 1}, ElementType: tileir.BFloat16}
	tvC := &tileir.TensorViewType{Shape: []int64{256, 256}, Strides: []int64{256, 1}, ElementType: tileir.BFloat16}

	pvA := &tileir.PartitionViewType{TileShape: []int64{128, 64}, View: tvA, Padding: tileir.PadZero}
	pvB := &tileir.PartitionViewType{TileShape: []int64{64, 128}, View: tvB, Padding: tileir.PadZero}
	pvC := &tileir.PartitionViewType{TileShape: []int64{128, 128}, View: tvC, Padding: tileir.PadZero}

	fn := &tileir.Function{
		Name:  "bf16_matmul",
		Entry: true,
		Params: []*tileir.Param{
			{Name: "%arg0", Type: "!cuda_tile.ptr<bf16>"},
			{Name: "%arg1", Type: "!cuda_tile.ptr<bf16>"},
			{Name: "%arg2", Type: "!cuda_tile.ptr<bf16>"},
		},
		Operations: []*tileir.Operation{
			{Results: []string{"%bid_x", "%bid_y", "%bid_z"}, OpCode: "cuda_tile.get_tile_block_id"},
			{Results: []string{"%t0"}, OpCode: "cuda_tile.make_token"},
			{Results: []string{"%tvA"}, OpCode: "cuda_tile.make_tensor_view", Operands: []string{"%arg0"}, TypeVal: tvA},
			{Results: []string{"%tvB"}, OpCode: "cuda_tile.make_tensor_view", Operands: []string{"%arg1"}, TypeVal: tvB},
			{Results: []string{"%tvC"}, OpCode: "cuda_tile.make_tensor_view", Operands: []string{"%arg2"}, TypeVal: tvC},
			{Results: []string{"%pvA"}, OpCode: "cuda_tile.make_partition_view", Operands: []string{"%tvA"}, TypeVal: pvA},
			{Results: []string{"%pvB"}, OpCode: "cuda_tile.make_partition_view", Operands: []string{"%tvB"}, TypeVal: pvB},
			{Results: []string{"%pvC"}, OpCode: "cuda_tile.make_partition_view", Operands: []string{"%tvC"}, TypeVal: pvC},
			{Results: []string{"%acc0"}, OpCode: "cuda_tile.constant", Attributes: "{value = 0.0}"},
			{
				Results:  []string{"%acc_final", "%t_loop"},
				OpCode:   "cuda_tile.for",
				Operands: []string{"%c0", "%c2", "%c1", "%acc0", "%t0"},
				Regions: []*tileir.Region{
					{
						Blocks: []*tileir.RegionBlock{
							{
								Operations: []*tileir.Operation{
									{Results: []string{"%a", "%t1"}, OpCode: "cuda_tile.load_view_tko", Operands: []string{"%pvA", "%bid_x", "%k", "%t_in"}},
									{Results: []string{"%b", "%t2"}, OpCode: "cuda_tile.load_view_tko", Operands: []string{"%pvB", "%k", "%bid_y", "%t1"}},
									{Results: []string{"%acc_next"}, OpCode: "cuda_tile.mmaf", Operands: []string{"%a", "%b", "%acc_in"}},
									{Results: []string{"%t3"}, OpCode: "cuda_tile.join_tokens", Operands: []string{"%t1", "%t2"}},
									{OpCode: "cuda_tile.continue", Operands: []string{"%acc_next", "%t3"}},
								},
							},
						},
					},
				},
			},
			{Results: []string{"%out"}, OpCode: "cuda_tile.ftof", Operands: []string{"%acc_final"}},
			{Results: []string{"%t_done"}, OpCode: "cuda_tile.store_view_tko", Operands: []string{"%out", "%pvC", "%bid_x", "%bid_y", "%t_loop"}},
			{OpCode: "cuda_tile.return"},
		},
	}

	mod := &tileir.Module{Name: "bf16_mod", Functions: []*tileir.Function{fn}}
	c := contract.LaunchContract{
		KernelName: "bf16_matmul",
		TargetArch: "sm_103a",
		Grid:       contract.DimBounds{Min: contract.Dim3{X: 2, Y: 2, Z: 1}, Max: contract.Dim3{X: 2, Y: 2, Z: 1}},
		Block:      contract.DimBounds{Min: contract.Dim3{X: 128, Y: 1, Z: 1}, Max: contract.Dim3{X: 128, Y: 1, Z: 1}},
		Cluster:    contract.DimBounds{Min: contract.Dim3{X: 2, Y: 1, Z: 1}, Max: contract.Dim3{X: 2, Y: 1, Z: 1}},
		TMEMCols:   256,
		CTA2Group:  true,
		Tensors: []contract.TensorDesc{
			{Name: "A", Role: contract.RoleInput, Shape: []int64{256, 128}, Strides: []int64{128, 1}, TileShape: []int64{128, 64}, ElemBytes: 2, TMA: true},
			{Name: "B", Role: contract.RoleInput, Shape: []int64{128, 256}, Strides: []int64{256, 1}, TileShape: []int64{64, 128}, ElemBytes: 2, TMA: true},
			{Name: "C", Role: contract.RoleOutput, Shape: []int64{256, 256}, Strides: []int64{256, 1}, TileShape: []int64{128, 128}, ElemBytes: 2, TMA: true},
		},
		Clauses: []contract.Clause{
			contract.ClauseNoOOB,
			contract.ClauseTMA16BAligned,
			contract.ClauseDisjointWrites,
			contract.ClauseWritesAllElems,
			contract.ClauseUniformBarriers,
			contract.ClauseTMEMLifecycle,
		},
	}
	return mod, c
}

func buildMXFP8PDLMatmulModule(t *testing.T, includeWait bool, alignedSA bool) (*tileir.Module, contract.LaunchContract) {
	t.Helper()
	saShape := []int64{4, 256}
	saStrides := []int64{256, 1}
	saTile := []int64{4, 128}
	if !alignedSA {
		// Unaligned 128x4 SA scale tile: 4 bytes inner dim violates 16B TMA alignment.
		saShape = []int64{256, 4}
		saStrides = []int64{4, 1}
		saTile = []int64{128, 4}
	}

	tvA := &tileir.TensorViewType{Shape: []int64{256, 128}, Strides: []int64{128, 1}, ElementType: tileir.Float8E4M3}
	tvB := &tileir.TensorViewType{Shape: []int64{128, 256}, Strides: []int64{256, 1}, ElementType: tileir.Float8E4M3}
	tvSA := &tileir.TensorViewType{Shape: saShape, Strides: saStrides, ElementType: tileir.Float8E8M0}
	tvSB := &tileir.TensorViewType{Shape: []int64{4, 256}, Strides: []int64{256, 1}, ElementType: tileir.Float8E8M0}
	tvC := &tileir.TensorViewType{Shape: []int64{256, 256}, Strides: []int64{256, 1}, ElementType: tileir.BFloat16}

	pvA := &tileir.PartitionViewType{TileShape: []int64{128, 128}, View: tvA, Padding: tileir.PadZero}
	pvB := &tileir.PartitionViewType{TileShape: []int64{128, 128}, View: tvB, Padding: tileir.PadZero}
	pvSA := &tileir.PartitionViewType{TileShape: saTile, View: tvSA, Padding: tileir.PadZero}
	pvSB := &tileir.PartitionViewType{TileShape: []int64{4, 128}, View: tvSB, Padding: tileir.PadZero}
	pvC := &tileir.PartitionViewType{TileShape: []int64{128, 128}, View: tvC, Padding: tileir.PadZero}

	ops := []*tileir.Operation{
		{Results: []string{"%bid_x", "%bid_y", "%bid_z"}, OpCode: "cuda_tile.get_tile_block_id"},
		{Results: []string{"%t0"}, OpCode: "cuda_tile.make_token"},
		{Results: []string{"%tvA"}, OpCode: "cuda_tile.make_tensor_view", Operands: []string{"%arg0"}, TypeVal: tvA},
		{Results: []string{"%tvB"}, OpCode: "cuda_tile.make_tensor_view", Operands: []string{"%arg1"}, TypeVal: tvB},
		{Results: []string{"%tvSA"}, OpCode: "cuda_tile.make_tensor_view", Operands: []string{"%arg2"}, TypeVal: tvSA},
		{Results: []string{"%tvSB"}, OpCode: "cuda_tile.make_tensor_view", Operands: []string{"%arg3"}, TypeVal: tvSB},
		{Results: []string{"%tvC"}, OpCode: "cuda_tile.make_tensor_view", Operands: []string{"%arg4"}, TypeVal: tvC},
		{Results: []string{"%pvA"}, OpCode: "cuda_tile.make_partition_view", Operands: []string{"%tvA"}, TypeVal: pvA},
		{Results: []string{"%pvB"}, OpCode: "cuda_tile.make_partition_view", Operands: []string{"%tvB"}, TypeVal: pvB},
		{Results: []string{"%pvSA"}, OpCode: "cuda_tile.make_partition_view", Operands: []string{"%tvSA"}, TypeVal: pvSA},
		{Results: []string{"%pvSB"}, OpCode: "cuda_tile.make_partition_view", Operands: []string{"%tvSB"}, TypeVal: pvSB},
		{Results: []string{"%pvC"}, OpCode: "cuda_tile.make_partition_view", Operands: []string{"%tvC"}, TypeVal: pvC},
	}
	if includeWait {
		ops = append(ops, &tileir.Operation{Results: []string{"%t_wait"}, OpCode: "cuda_tile.gdc_wait_tko", Operands: []string{"%t0"}})
	}
	ops = append(ops,
		&tileir.Operation{Results: []string{"%a", "%t1"}, OpCode: "cuda_tile.load_view_tko", Operands: []string{"%pvA", "%bid_x", "%c0", "%t_wait"}},
		&tileir.Operation{Results: []string{"%b", "%t2"}, OpCode: "cuda_tile.load_view_tko", Operands: []string{"%pvB", "%c0", "%bid_y", "%t1"}},
		&tileir.Operation{Results: []string{"%sa_t", "%t3"}, OpCode: "cuda_tile.load_view_tko", Operands: []string{"%pvSA", "%c0", "%bid_x", "%t2"}},
		&tileir.Operation{Results: []string{"%sa"}, OpCode: "cuda_tile.permute", Operands: []string{"%sa_t"}},
		&tileir.Operation{Results: []string{"%sb", "%t4"}, OpCode: "cuda_tile.load_view_tko", Operands: []string{"%pvSB", "%c0", "%bid_y", "%t3"}},
		&tileir.Operation{Results: []string{"%acc0"}, OpCode: "cuda_tile.constant", Attributes: "{value = 0.0}"},
		&tileir.Operation{Results: []string{"%acc"}, OpCode: "cuda_tile.mmaf_scaled", Operands: []string{"%a", "%b", "%acc0", "%sa", "%sb"}},
		&tileir.Operation{Results: []string{"%out"}, OpCode: "cuda_tile.ftof", Operands: []string{"%acc"}},
		&tileir.Operation{Results: []string{"%t_st"}, OpCode: "cuda_tile.store_view_tko", Operands: []string{"%out", "%pvC", "%bid_x", "%bid_y", "%t4"}},
		&tileir.Operation{Results: []string{"%t_pdl"}, OpCode: "cuda_tile.gdc_launch_dependents_tko", Operands: []string{"%t_st"}},
		&tileir.Operation{OpCode: "cuda_tile.return"},
	)

	fn := &tileir.Function{
		Name:       "mxfp8_pdl_matmul",
		Entry:      true,
		Operations: ops,
	}
	mod := &tileir.Module{Name: "mxfp8_mod", Functions: []*tileir.Function{fn}}
	c := contract.LaunchContract{
		KernelName: "mxfp8_pdl_matmul",
		TargetArch: "sm_103a",
		Grid:       contract.DimBounds{Min: contract.Dim3{X: 2, Y: 2, Z: 1}, Max: contract.Dim3{X: 2, Y: 2, Z: 1}},
		Block:      contract.DimBounds{Min: contract.Dim3{X: 128, Y: 1, Z: 1}, Max: contract.Dim3{X: 128, Y: 1, Z: 1}},
		Cluster:    contract.DimBounds{Min: contract.Dim3{X: 2, Y: 1, Z: 1}, Max: contract.Dim3{X: 2, Y: 1, Z: 1}},
		TMEMCols:   512,
		CTA2Group:  true,
		Tensors: []contract.TensorDesc{
			{Name: "A", Role: contract.RoleInput, Shape: []int64{256, 128}, Strides: []int64{128, 1}, TileShape: []int64{128, 128}, ElemBytes: 1, TMA: true},
			{Name: "B", Role: contract.RoleInput, Shape: []int64{128, 256}, Strides: []int64{256, 1}, TileShape: []int64{128, 128}, ElemBytes: 1, TMA: true},
			{Name: "SA", Role: contract.RoleScale, Shape: saShape, Strides: saStrides, TileShape: saTile, ElemBytes: 1, TMA: true},
			{Name: "SB", Role: contract.RoleScale, Shape: []int64{4, 256}, Strides: []int64{256, 1}, TileShape: []int64{4, 128}, ElemBytes: 1, TMA: true},
			{Name: "C", Role: contract.RoleOutput, Shape: []int64{256, 256}, Strides: []int64{256, 1}, TileShape: []int64{128, 128}, ElemBytes: 2, TMA: true},
		},
		Clauses: contract.AllClauses(),
	}
	return mod, c
}

func TestExportAndVerifyPositive(t *testing.T) {
	bf16Mod, bf16Contract := buildBF16MatmulModule(t)
	mxfp8Mod, mxfp8Contract := buildMXFP8PDLMatmulModule(t, true, true)
	fakeCubin := []byte{0x7f, 'E', 'L', 'F', 0x02, 0x01, 0x01, 0x00}

	tests := []struct {
		name     string
		mod      *tileir.Module
		contract contract.LaunchContract
	}{
		{name: "bf16_matmul", mod: bf16Mod, contract: bf16Contract},
		{name: "mxfp8_pdl_matmul_transposed_sa", mod: mxfp8Mod, contract: mxfp8Contract},
	}

	_, leanErr := exec.LookPath("lean")
	leanInstalled := leanErr == nil

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			exp1, err := lean.ExportTileIR(tc.mod, tc.contract)
			if err != nil {
				t.Fatalf("ExportTileIR(1): %v", err)
			}
			exp2, err := lean.ExportTileIR(tc.mod, tc.contract)
			if err != nil {
				t.Fatalf("ExportTileIR(2): %v", err)
			}
			if exp1.LeanSource != exp2.LeanSource {
				t.Fatal("ExportTileIR output is not deterministic")
			}
			if strings.Contains(exp1.LeanSource, "sorry") {
				t.Fatal("ExportTileIR output contains forbidden 'sorry'")
			}
			if len(exp1.Theorems) != len(tc.contract.Clauses) {
				t.Fatalf("emitted %d theorems, want %d", len(exp1.Theorems), len(tc.contract.Clauses))
			}

			// Verify structural fallback explicitly labels ProverStructural.
			structCert, err := lean.Verify(context.Background(), tc.mod, tc.contract, lean.VerifyOptions{
				DisableLean: true,
				Cubin:       fakeCubin,
			})
			if err != nil {
				t.Fatalf("Verify(structural): %v", err)
			}
			if structCert.Prover != contract.ProverStructural {
				t.Fatalf("structural Prover = %q, want %q", structCert.Prover, contract.ProverStructural)
			}
			if structCert.ZeroSorryAx {
				t.Fatal("structural certificate must not claim ZeroSorryAx=true")
			}
			if err := structCert.VerifyDigest([]byte(tc.mod.String()), fakeCubin); err != nil {
				t.Fatalf("VerifyDigest(structural): %v", err)
			}

			// If Lean 4 is installed, run full machine-checked verification!
			if leanInstalled {
				leanCert, err := lean.Verify(context.Background(), tc.mod, tc.contract, lean.VerifyOptions{
					RequireLean: true,
					Cubin:       fakeCubin,
				})
				if err != nil {
					t.Fatalf("Verify(lean4): %v", err)
				}
				if leanCert.Prover != contract.ProverLean4 || !leanCert.ZeroSorryAx {
					t.Fatalf("lean4 cert = %+v, want Prover=lean4 and ZeroSorryAx=true", leanCert)
				}
				if err := leanCert.VerifyDigest([]byte(tc.mod.String()), fakeCubin); err != nil {
					t.Fatalf("VerifyDigest(lean4): %v", err)
				}
			}
		})
	}
}

func TestVerifyFailClosedAndNegativeCases(t *testing.T) {
	tests := []struct {
		name    string
		build   func(t *testing.T) (*tileir.Module, contract.LaunchContract)
		wantErr string
	}{
		{
			name: "unaligned_128x4_sa_scale_tile",
			build: func(t *testing.T) (*tileir.Module, contract.LaunchContract) {
				return buildMXFP8PDLMatmulModule(t, true, false)
			},
			wantErr: "tma_16b_aligned",
		},
		{
			name: "missing_gdc_wait_tko_before_dependent_load",
			build: func(t *testing.T) (*tileir.Module, contract.LaunchContract) {
				return buildMXFP8PDLMatmulModule(t, false, true)
			},
			wantErr: "pdl_dep_safety",
		},
		{
			name: "incomplete_grid_fails_writes_all_elems",
			build: func(t *testing.T) (*tileir.Module, contract.LaunchContract) {
				mod, c := buildBF16MatmulModule(t)
				c.Grid = contract.DimBounds{Min: contract.Dim3{X: 1, Y: 2, Z: 1}, Max: contract.Dim3{X: 1, Y: 2, Z: 1}}
				return mod, c
			},
			wantErr: "writes_all_elems",
		},
		{
			name: "unsupported_op_fails_closed",
			build: func(t *testing.T) (*tileir.Module, contract.LaunchContract) {
				mod, c := buildBF16MatmulModule(t)
				mod.Functions[0].Operations = append(mod.Functions[0].Operations, &tileir.Operation{
					OpCode: "cuda_tile.inline_ptx_escape",
				})
				return mod, c
			},
			wantErr: "unsupported tileir operation",
		},
		{
			name: "divergent_pdl_in_if_fails_uniform_barriers",
			build: func(t *testing.T) (*tileir.Module, contract.LaunchContract) {
				mod, c := buildMXFP8PDLMatmulModule(t, true, true)
				mod.Functions[0].Operations = append(mod.Functions[0].Operations, &tileir.Operation{
					OpCode: "cuda_tile.if",
					Regions: []*tileir.Region{
						{
							Blocks: []*tileir.RegionBlock{
								{
									Operations: []*tileir.Operation{
										{Results: []string{"%t_div"}, OpCode: "cuda_tile.gdc_wait_tko"},
										{OpCode: "cuda_tile.yield"},
									},
								},
							},
						},
					},
				})
				return mod, c
			},
			wantErr: "uniform_barriers",
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			mod, c := tc.build(t)
			_, err := lean.Verify(context.Background(), mod, c, lean.VerifyOptions{DisableLean: true})
			if err == nil || !strings.Contains(err.Error(), tc.wantErr) {
				t.Fatalf("Verify() error = %v, want substring %q", err, tc.wantErr)
			}
		})
	}
}

func TestVerifyRequireLeanMissingBinary(t *testing.T) {
	mod, c := buildBF16MatmulModule(t)
	_, err := lean.Verify(context.Background(), mod, c, lean.VerifyOptions{
		RequireLean: true,
		LeanPath:    "/nonexistent/path/to/lean",
	})
	if err == nil {
		t.Fatal("Verify(RequireLean=true) succeeded with missing lean binary")
	}

	cert, err := lean.Verify(context.Background(), mod, c, lean.VerifyOptions{
		RequireLean: false,
		LeanPath:    "/nonexistent/path/to/lean",
	})
	if err != nil {
		t.Fatalf("Verify(RequireLean=false) unexpected error: %v", err)
	}
	if cert.Prover != contract.ProverStructural {
		t.Fatalf("Prover = %q, want %q", cert.Prover, contract.ProverStructural)
	}
}
