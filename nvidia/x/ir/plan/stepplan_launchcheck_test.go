package plan_test

import (
	"fmt"
	stepplan "github.com/tmc/lib/nvidia/x/ir/plan"
	"slices"
	"testing"
)

// decodeStep returns the ops of one decode step of the default plan.
func decodeStep(t testing.TB) []stepplan.LaunchOp {
	t.Helper()
	plan, err := stepplan.LowerPlan(stepplan.PlanConfig{
		Name:      "default-bf16",
		ConfigID:  "C01",
		Model:     stepplan.DefaultLlama1BModelDims(),
		Schedule:  stepplan.ScheduleSpec{Kind: stepplan.ScheduleMixed, PrefillChunk: 512, IdlePrefillRows: 2048, CUDAGraph: true},
		Partition: stepplan.PartitionSpec{TotalSMs: 58, DecodeSMs: 58},
		Placement: stepplan.PlacementSpec{Group: "gpu0", Ranks: 1, TP: 1, EP: 1, DP: 1},
		Buckets:   []stepplan.BucketKey{{DecodeRows: 1, PaddedRows: 1, OutputRows: 1, SingleRows: 1}},
	})
	if err != nil {
		t.Fatal(err)
	}
	_, ops, err := stepplan.LowerStep(plan, stepplan.StepInput{StepID: 1, DecodeRows: 1, PaddedRows: 1, OutputRows: 1, SingleRows: 1})
	if err != nil {
		t.Fatal(err)
	}
	return ops[0]
}

// stepplanRecord returns the launches a faithful run of plan would stepplanRecord: each
// kernel op once, under a mangled, demangled or plain name in turn, and
// each library op as zero, one or two vendor kernels in turn.
func stepplanRecord(plan []stepplan.LaunchOp) []stepplan.Launch {
	var ls []stepplan.Launch
	lib := 0
	for i, op := range plan {
		if stepplan.LibraryOp(op) {
			for k := range lib % 3 {
				ls = append(ls, stepplan.Launch{Name: fmt.Sprintf("sm90_xmma_gemm_%d_%d", i, k), Grid: [3]uint32{7, 1, 1}, Block: [3]uint32{128, 1, 1}})
			}
			lib++
			continue
		}
		name := op.Kernel
		switch i % 3 {
		case 1:
			name = fmt.Sprintf("_ZN5llama%d%sIfEEvPKT_", len(op.Kernel), op.Kernel)
		case 2:
			name = fmt.Sprintf("void llama::%s<float, 4>(float const*, int)", op.Kernel)
		}
		ls = append(ls, stepplan.Launch{Name: name, Grid: op.Grid, Block: op.Block})
	}
	return ls
}

func TestCheckLaunches(t *testing.T) {
	plan := decodeStep(t)
	good := stepplanRecord(plan)
	// first is the index of the first kernel launch whose op follows a
	// kernel op, so edits there are not absorbed by a library op.
	var first, firstOp int
	for i := 1; i < len(plan); i++ {
		if !stepplan.LibraryOp(plan[i]) && !stepplan.LibraryOp(plan[i-1]) && plan[i].Kernel != plan[i-1].Kernel {
			firstOp = i
			break
		}
	}
	for j, l := range good {
		if stepplan.KernelIdentifier(l.Name) == plan[firstOp].Kernel && l.Grid == plan[firstOp].Grid {
			first = j
			break
		}
	}
	tests := []struct {
		name   string
		edit   func([]stepplan.Launch) []stepplan.Launch
		field  string
		op, at int
	}{
		{"faithful", func(ls []stepplan.Launch) []stepplan.Launch { return ls }, "", 0, 0},
		{"grid", func(ls []stepplan.Launch) []stepplan.Launch { ls[first].Grid[0]++; return ls }, "grid", firstOp, first},
		{"block", func(ls []stepplan.Launch) []stepplan.Launch { ls[first].Block[0] *= 2; return ls }, "block", firstOp, first},
		{"rename", func(ls []stepplan.Launch) []stepplan.Launch { ls[first].Name = "ServeOther"; return ls }, "kernel", firstOp, first},
		{"swap", func(ls []stepplan.Launch) []stepplan.Launch {
			ls[first-1], ls[first] = ls[first], ls[first-1]
			return ls
		}, "kernel", firstOp - 1, first - 1},
		{"drop", func(ls []stepplan.Launch) []stepplan.Launch { return slices.Delete(ls, first, first+1) }, "kernel", firstOp, first},
		{"truncate", func(ls []stepplan.Launch) []stepplan.Launch { return ls[:len(ls)-1] }, "missing", len(plan) - 1, len(good) - 1},
		{"extra", func(ls []stepplan.Launch) []stepplan.Launch {
			return append(ls, stepplan.Launch{Name: "ServeArgmax", Grid: [3]uint32{1, 1, 1}, Block: [3]uint32{1, 1, 1}})
		}, "extra", len(plan), len(good)},
		{"insert", func(ls []stepplan.Launch) []stepplan.Launch {
			return slices.Insert(ls, first, stepplan.Launch{Name: "rogue", Grid: [3]uint32{1, 1, 1}, Block: [3]uint32{1, 1, 1}})
		}, "kernel", firstOp, first},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := stepplan.CheckLaunches(plan, tt.edit(slices.Clone(good)))
			if tt.field == "" {
				if got != nil {
					t.Fatalf("CheckLaunches = %v, want nil", got)
				}
				return
			}
			if got == nil {
				t.Fatalf("CheckLaunches = nil, want %s divergence", tt.field)
			}
			if got.Field != tt.field || got.Op != tt.op || got.Launch != tt.at {
				t.Fatalf("CheckLaunches = %s at op %d launch %d (%v), want %s at op %d launch %d",
					got.Field, got.Op, got.Launch, got, tt.field, tt.op, tt.at)
			}
		})
	}
}

func TestKernelIdentifier(t *testing.T) {
	tests := []struct{ in, want string }{
		{"ServeEmbed", "ServeEmbed"},
		{"_Z10ServeEmbedPKfi", "ServeEmbed"},
		{"_ZN5llama9ServeNormIfEEvPKT_", "ServeNorm"},
		{"_ZN5llama6detail9ServeNormEv", "ServeNorm"},
		{"_ZNK3Foo3barEv", "bar"},
		{"void llama::ServeNorm<float, (int)4>(float const*, int)", "ServeNorm"},
		{"void ServeNorm<cute::tuple<int, int> >(int)", "ServeNorm"},
		{"llama::ServeNorm", "ServeNorm"},
		{"_Z", "_Z"},
		{"_Z99short", "_Z99short"},
		{"", ""},
	}
	for _, tt := range tests {
		if got := stepplan.KernelIdentifier(tt.in); got != tt.want {
			t.Errorf("KernelIdentifier(%q) = %q, want %q", tt.in, got, tt.want)
		}
	}
}

func ExampleCheckLaunches() {
	plan := []stepplan.LaunchOp{
		{Stage: "embed", Kernel: "ServeEmbed", Grid: [3]uint32{1, 1, 1}, Block: [3]uint32{256, 1, 1}},
		{Stage: "qkv", Kernel: "cublaslt:qkv"},
		{Stage: "rope-store", Kernel: "ServeRoPEStore", Grid: [3]uint32{1, 1, 1}, Block: [3]uint32{1024, 1, 1}},
	}
	launches := []stepplan.Launch{
		{Name: "ServeEmbed", Grid: [3]uint32{1, 1, 1}, Block: [3]uint32{256, 1, 1}},
		{Name: "sm90_xmma_gemm_bf16", Grid: [3]uint32{8, 1, 1}, Block: [3]uint32{128, 1, 1}},
		{Name: "_Z14ServeRoPEStorePKfi", Grid: [3]uint32{1, 1, 1}, Block: [3]uint32{512, 1, 1}},
	}
	fmt.Println(stepplan.CheckLaunches(plan, launches))
	// Output:
	// op 2 (rope-store ServeRoPEStore), launch 2: block [512 1 1], plan says [1024 1 1]
}
