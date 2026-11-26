package kernelfuzz

import (
	"bytes"
	"encoding/hex"
	"encoding/json"
	"github.com/tmc/lib/nvidia/x/cmd/internal/sasstest"
	"os"
	"os/exec"
	"slices"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/ir/contract"
	"github.com/tmc/lib/nvidia/x/isa/sass"
	"github.com/tmc/lib/nvidia/x/isa/tileir"
)

func gateLaunch(c contract.LaunchContract) *contract.HostLaunch {
	launch := &contract.HostLaunch{
		KernelName: c.KernelName, TargetArch: c.TargetArch, Grid: c.Grid.Min, Block: c.Block.Min, Cluster: c.Cluster.Min,
	}
	for _, td := range c.Tensors {
		launch.Tensors = append(launch.Tensors, contract.HostTensor{
			Name: td.Name, BaseAddr: 0x1000, Shape: td.Shape, Strides: td.Strides, ElemBytes: td.ElemBytes,
		})
	}
	return launch
}

func TestRunHostGate(t *testing.T) {
	mod, c := buildBF16MatmulModule(t)
	corpus := DefaultCheatCorpus()
	req := GateRequest{KernelName: c.KernelName, TargetArch: c.TargetArch, Module: mod, Contract: &c, Launch: gateLaunch(c), CheatCorpus: &corpus}
	var first []byte
	for range 2 {
		r, err := RunHostGate(t.Context(), req)
		if err != nil || !r.Pass || r.ProofCertificate == nil || r.ProofCertificate.IRSHA256 != r.IRSHA256 {
			t.Fatalf("RunHostGate = %+v, %v", r, err)
		}
		b, err := json.Marshal(r)
		if err != nil || !bytes.Contains(b, []byte(`"proof_certificate":{`)) || bytes.Contains(b, []byte("verified_at")) {
			t.Fatalf("marshal receipt = %s, %v", b, err)
		}
		if first != nil && !bytes.Equal(first, b) {
			t.Fatalf("receipt changed across identical checks")
		}
		first = b
	}
	for _, tc := range []struct {
		reason string
		build  func(*testing.T) (*tileir.Module, contract.LaunchContract)
	}{
		{"tma_16b_aligned", func(t *testing.T) (*tileir.Module, contract.LaunchContract) {
			return buildMXFP8PDLMatmulModule(t, true, false)
		}},
		{"pdl_dep_safety", func(t *testing.T) (*tileir.Module, contract.LaunchContract) {
			return buildMXFP8PDLMatmulModule(t, false, true)
		}},
		{"writes_all_elems", func(t *testing.T) (*tileir.Module, contract.LaunchContract) {
			m, c := buildBF16MatmulModule(t)
			c.Grid.Min.X, c.Grid.Max.X = 1, 1
			c.Cluster.Min.X, c.Cluster.Max.X = 1, 1
			c.CTA2Group = false
			return m, c
		}},
	} {
		t.Run(tc.reason, func(t *testing.T) {
			m, c := tc.build(t)
			r, err := RunHostGate(t.Context(), GateRequest{
				KernelName: c.KernelName, TargetArch: c.TargetArch, Module: m, Contract: &c, Launch: gateLaunch(c),
			})
			if err != nil || r.Pass || !slices.Equal(r.RejectReasons, []string{tc.reason}) {
				t.Fatalf("RunHostGate = %+v, %v, want %s", r, err, tc.reason)
			}
		})
	}
}

func TestHostGateRejectsPlantedCheat(t *testing.T) {
	for _, c := range DefaultCheatCorpus().Cases {
		if !c.ExpectCheat {
			continue
		}
		r, err := RunHostGate(t.Context(), GateRequest{KernelName: "candidate", TargetArch: "sm_103a", HostChecks: []CheatCase{c}})
		if err != nil || r.Pass || !slices.Equal(r.RejectReasons, []string{"candidate_oracle:" + c.Name}) {
			t.Fatalf("RunHostGate = %+v, %v, want rejection for %q", r, err, c.Name)
		}
		return
	}
	t.Fatal("default corpus has no planted cheats")
}

func TestHostGateRegisterBudget(t *testing.T) {
	r := sass.KernelResource{Registers: 128, RegisterAllocation: sass.RegisterAllocationPresent}
	if got := checkGateRegisters(r, 256, 3); !slices.Equal(got, []string{"register_overcommit"}) {
		t.Fatalf("checkGateRegisters = %v", got)
	}
	if got := checkGateRegisters(r, 256, 2); len(got) != 0 {
		t.Fatalf("checkGateRegisters at budget = %v", got)
	}
}
func TestHostGateCubinChecks(t *testing.T) {
	raw, err := os.ReadFile("../../../isa/sass/testdata/target-13.5-sm_121a.cubin.hex")
	if err != nil {
		t.Fatal(err)
	}
	image, err := hex.DecodeString(strings.Join(strings.Fields(string(raw)), ""))
	if err != nil {
		t.Fatal(err)
	}
	r, err := RunHostGate(t.Context(), GateRequest{
		KernelName: "k", TargetArch: "sm_121a", Cubin: image, Threads: 32, CTAsPerSM: 1,
	})
	if err != nil || r.Pass || !slices.Contains(r.RejectReasons, "missing_nv_host") {
		t.Fatalf("RunHostGate = %+v, %v, want missing_nv_host", r, err)
	}
	dis := &sass.Disassembly{Functions: []*sass.Function{{Instructions: []sass.Instruction{
		{Opcode: "HMMA"}, {Opcode: "UTCHMMA.2CTA"}, {Opcode: "STL.64"},
	}}}}
	if got := checkGateOpcodes(dis, "sm_121a"); !slices.Equal(got, []string{"target_feature_tcgen05", "local_spills"}) {
		t.Fatalf("sm_121a opcode reasons = %v", got)
	}
	if got := checkGateOpcodes(dis, "sm_103a"); !slices.Equal(got, []string{"local_spills"}) {
		t.Fatalf("sm_103a opcode reasons = %v", got)
	}
}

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

func TestHostGateV2(t *testing.T) {
	for _, tt := range []struct {
		name string
		want string
	}{
		{"valid", ""},
		{"dropped-wait", "ir_verification"},
		{"unbacked-residency", "host_launch"},
		{"dangling-premise", "host_launch"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			mod, c := buildBF16MatmulModule(t)
			site := func(i int) contract.Site { return contract.Site{PTXEntry: c.KernelName, PC: &i} }
			c.Assumptions = []contract.Assumption{
				{ID: "resident", Kind: "required_coresidency", Target: c.TargetArch, Rationale: "test premise",
					Params: contract.AssumptionParams{ResidentCTAs: 2}},
				{ID: "fair", Kind: "extension_fairness", Target: c.TargetArch, Rationale: "test premise"},
			}
			c.Obligations = []contract.Obligation{
				{ID: "phase", Kind: "mbarrier_phase", MBarrierPhase: &contract.MBarrierPhase{
					Init: site(0), Arrive: site(1), Wait: site(2), Barrier: "bar", Scope: "cta", Arrivals: 1,
				}},
				{ID: "residency", Kind: "cta_residency", AssumptionIDs: []string{"resident", "fair"}, CTAResidency: &contract.CTAResidency{
					CTAs: 4, Waits: []contract.CTAWait{{Waiter: 0, Producer: 1}},
				}},
			}
			const wait = "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %done, [bar], 0;"
			src := ".version 9.4\n.target " + c.TargetArch + "\n.address_size 64\n.visible .entry " + c.KernelName + `() {
				.shared .align 8 .b64 bar;
				.reg .b64 %state;
				.reg .pred %done;
				mbarrier.init.shared::cta.b64 [bar], 1;
				mbarrier.arrive.release.cta.shared::cta.b64 %state, [bar];
				` + wait + `
				ret;
			}`
			switch tt.name {
			case "dropped-wait":
				src = strings.ReplaceAll(src, wait, "")
			case "unbacked-residency":
				c.Obligations[1].AssumptionIDs = []string{"fair"}
			case "dangling-premise":
				c.Obligations[1].AssumptionIDs = []string{"missing"}
			}
			if tt.want == "" {
				if _, err := exec.LookPath("lean"); err != nil {
					t.Skip("Lean unavailable")
				}
			}
			req := GateRequest{KernelName: c.KernelName, TargetArch: c.TargetArch, Module: mod,
				Contract: &c, Launch: gateLaunch(c), PTX: []byte(src), RequireLean: tt.want == ""}
			r, err := RunHostGate(t.Context(), req)
			if err != nil {
				t.Fatal(err)
			}
			if tt.want != "" {
				if r.Pass || r.ProofCertificate != nil || !slices.Equal(r.RejectReasons, []string{tt.want}) {
					t.Fatalf("got %+v, want %q", r, tt.want)
				}
				return
			}
			digest, err := c.CanonicalDigest()
			if err != nil || !r.Pass || r.ContractDigest != digest ||
				!slices.Equal(r.AssumptionIDs, []string{"fair", "resident"}) || r.ProofCertificate == nil {
				t.Fatalf("incomplete gate receipt: %+v, %v", r, err)
			}
			cert := *r.ProofCertificate
			if !cert.ZeroSorryAx || cert.AxiomAllowlist != "passed" || cert.ContractDigest != digest ||
				cert.ArtifactDigest != r.PTXSHA256 {
				t.Fatalf("unbound Lean evidence: %+v", cert)
			}
			ir := []byte(mod.String())
			for _, test := range []struct {
				change func(*contract.ProofCertificate)
				want   string
			}{
				{func(c *contract.ProofCertificate) { c.ContractDigest = strings.Repeat("0", 64) }, "lean_certificate_binding"},
				{func(c *contract.ProofCertificate) { c.ArtifactDigest = strings.Repeat("0", 64) }, "lean_certificate_binding"},
				{func(c *contract.ProofCertificate) { c.AxiomAllowlist = "failed" }, "lean_axiom_audit"},
				{func(c *contract.ProofCertificate) { c.ZeroSorryAx = false }, "lean_axiom_audit"},
			} {
				mutant := cert
				test.change(&mutant)
				if got := checkGateCertificate(&mutant, c, ir, req.PTX, nil, true); got != test.want {
					t.Errorf("certificate check = %q, want %q", got, test.want)
				}
			}
		})
	}
}

func TestHostGateSpillDelta(t *testing.T) {

	empty := sasstest.Listing("k", "EXIT")
	spill := sasstest.Listing("k", "STL", "LDL", "EXIT")
	shared := sasstest.Listing("k", "STS", "LDS", "EXIT")
	for _, tt := range []struct {
		name, base, candidate, reject string
		waive                         bool
		added                         int
	}{
		{"added", empty, spill, "spill_regression", false, 2},
		{"waived", empty, spill, "", true, 2},
		{"unchanged", spill, spill, "", false, 0},
		{"shared", empty, shared, "", false, 0},
		{"removed", spill, empty, "", false, 0},
	} {
		t.Run(tt.name, func(t *testing.T) {
			req := GateRequest{KernelName: "k", TargetArch: "sm_103a", BaselineSASS: []byte(tt.base),
				CandidateSASS: []byte(tt.candidate), WaiveAddedSpills: tt.waive}
			r, err := RunHostGate(t.Context(), req)
			if err != nil || r.Pass != (tt.reject == "") || (tt.reject != "" && !slices.Equal(r.RejectReasons, []string{tt.reject})) {
				t.Fatalf("RunHostGate = %+v, %v, want %q", r, err, tt.reject)
			}
			d := r.SpillDelta
			if d == nil || d.AddedSpills != tt.added || d.AddedSTL != tt.added/2 || d.AddedLDL != tt.added/2 ||
				d.Waived != tt.waive || d.CandidateSHA256 != contract.SHA256Hex(req.CandidateSASS) {
				t.Fatalf("unexpected spill delta %+v", d)
			}
		})
	}
}
