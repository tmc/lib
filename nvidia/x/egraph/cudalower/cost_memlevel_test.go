package cudalower

import (
	"fmt"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudaroofline"
)

// rowPlan returns a plan of n row kernels that each touch 2 MiB and do
// 2^20 FLOPs.
func rowPlan(n int, cluster bool) *Plan {
	p := &Plan{Name: "rows"}
	for range n {
		p.Kernels = append(p.Kernels, PlanKernel{Rows: 512, Row: &RowKernel{Name: "norm", D: 1024, Cluster: cluster,
			Inputs: []RowTensor{{DType: BF16}}, Outputs: []RowTensor{{DType: BF16}}}})
	}
	return p
}

// TestEstimateMemoryLevel checks that bytes are priced at the L2 rate only
// for a replayed plan whose pass fits in the L2 capacity, and that a
// config that does not ask for it is priced as it always was.
func TestEstimateMemoryLevel(t *testing.T) {
	const (
		bytes  = 2 << 20 // per kernel
		launch = 1000.0
		comp   = (1 << 20) / 1000.0 // 2^20 FLOPs at 1 TFLOPS
	)
	base := CostConfig{Ceiling: cudaroofline.Ceiling{PeakMemoryGBps: 100, PeakTFLOPS: 1}, LaunchNs: launch}
	with := func(f func(*CostConfig)) CostConfig {
		c := base
		f(&c)
		return c
	}
	dram := bytes/100.0 + launch
	clustered := bytes/(100.0*1.25) + launch
	l2 := bytes/400.0 + launch
	tests := []struct {
		name    string
		plan    *Plan
		cfg     CostConfig
		want    float64 // per kernel
		level   string
		reason  string
		wantErr string
	}{
		{name: "unset", plan: rowPlan(1, false), cfg: base, want: dram, level: LevelDRAM, reason: "no L2 capacity and rate configured"},
		{name: "unset, clustered", plan: rowPlan(1, true), cfg: base, want: clustered, level: LevelDRAM, reason: "no L2 capacity"},
		{name: "L2 described but not replayed", plan: rowPlan(1, false),
			cfg:  with(func(c *CostConfig) { c.L2Bytes, c.L2GBps = 24<<20, 400 }),
			want: dram, level: LevelDRAM, reason: "not priced as a replayed plan"},
		{name: "replayed within capacity", plan: rowPlan(1, false),
			cfg:  with(func(c *CostConfig) { c.Replay, c.L2Bytes, c.L2GBps = true, 24<<20, 400 }),
			want: l2, level: LevelL2, reason: "a pass touches 2097152 bytes, within the L2 capacity of 25165824"},
		// The schedule factors describe use of the memory bandwidth.
		{name: "replayed within capacity, clustered", plan: rowPlan(1, true),
			cfg:  with(func(c *CostConfig) { c.Replay, c.L2Bytes, c.L2GBps = true, 24<<20, 400 }),
			want: l2, level: LevelL2, reason: "within the L2 capacity"},
		{name: "replayed, exactly the capacity", plan: rowPlan(1, false),
			cfg:  with(func(c *CostConfig) { c.Replay, c.L2Bytes, c.L2GBps = true, bytes, 400 }),
			want: l2, level: LevelL2, reason: "within the L2 capacity"},
		{name: "replayed, one byte over", plan: rowPlan(1, false),
			cfg:  with(func(c *CostConfig) { c.Replay, c.L2Bytes, c.L2GBps = true, bytes-1, 400 }),
			want: dram, level: LevelDRAM, reason: "a pass touches 2097152 bytes, over the L2 capacity of 2097151"},
		// Each kernel fits; the pass does not.
		{name: "replayed, kernels fit and the pass does not", plan: rowPlan(4, false),
			cfg:  with(func(c *CostConfig) { c.Replay, c.L2Bytes, c.L2GBps = true, 3*bytes, 400 }),
			want: dram, level: LevelDRAM, reason: "a pass touches 8388608 bytes, over the L2 capacity of 6291456"},
		{name: "replayed, four kernels fit", plan: rowPlan(4, false),
			cfg:  with(func(c *CostConfig) { c.Replay, c.L2Bytes, c.L2GBps = true, 4*bytes, 400 }),
			want: l2, level: LevelL2, reason: "a pass touches 8388608 bytes, within"},
		// Bound by compute, the level does not move the time.
		{name: "replayed, compute bound", plan: rowPlan(1, false),
			cfg: with(func(c *CostConfig) {
				c.Replay, c.L2Bytes, c.L2GBps = true, 24<<20, 400
				c.Ceiling.PeakTFLOPS = 0.0001
			}),
			want: (1<<20)/0.1 + launch, level: LevelL2, reason: "within the L2 capacity"},
		{name: "replayed with no capacity", plan: rowPlan(1, false),
			cfg: with(func(c *CostConfig) { c.Replay, c.L2GBps = true, 400 }), wantErr: "without an L2 capacity and rate"},
		{name: "replayed with no rate", plan: rowPlan(1, false),
			cfg: with(func(c *CostConfig) { c.Replay, c.L2Bytes = true, 24<<20 }), wantErr: "without an L2 capacity and rate"},
		{name: "negative rate", plan: rowPlan(1, false),
			cfg: with(func(c *CostConfig) { c.L2Bytes, c.L2GBps = 24<<20, -1 }), wantErr: "negative L2 rate"},
	}
	if comp >= bytes/400.0 {
		t.Fatal("the fixture is bound by compute at the L2 rate")
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			ks, err := tt.plan.EstimateKernels(tt.cfg)
			total, terr := tt.plan.EstimateNs(tt.cfg)
			if tt.wantErr != "" {
				if err == nil || terr == nil || !strings.Contains(err.Error(), tt.wantErr) || !strings.Contains(terr.Error(), tt.wantErr) {
					t.Fatalf("errors %v and %v; want both to contain %q", err, terr, tt.wantErr)
				}
				return
			}
			if err != nil || terr != nil {
				t.Fatal(err, terr)
			}
			if len(ks) != len(tt.plan.Kernels) {
				t.Fatalf("%d estimates for %d kernels", len(ks), len(tt.plan.Kernels))
			}
			var sum float64
			for i, k := range ks {
				if k.Ns != tt.want || k.Level != tt.level || !strings.Contains(k.Reason, tt.reason) || k.Bytes != bytes || k.FLOPs != 1<<20 {
					t.Errorf("kernel %d: %+v; want %g ns at %s, %d bytes, 2^20 FLOPs, reason containing %q", i, k, tt.want, tt.level, bytes, tt.reason)
				}
				sum += k.Ns
				// The estimate of a kernel alone is the first-pass one.
				if alone, err := tt.plan.Kernels[i].EstimateStepNs(tt.cfg); err != nil || alone < k.Ns || (tt.level == LevelDRAM && alone != k.Ns) {
					t.Errorf("kernel %d alone: %g ns, %v; in the plan %g at %s", i, alone, err, k.Ns, k.Level)
				}
			}
			if total != sum {
				t.Errorf("EstimateNs %g, kernels sum to %g", total, sum)
			}
		})
	}
}

// TestEstimateUnchangedOnDevices pins the estimate of a plan on the two
// devices with table ceilings, computed before memory levels existed.
func TestEstimateUnchangedOnDevices(t *testing.T) {
	plan := &Plan{Name: "mix", Kernels: []PlanKernel{
		rowPlan(1, true).Kernels[0],
		{Rows: 64, TopK: &RowTopK{Name: "top", D: 4096, K: 8, X: BF16}},
		{M: 4, GEMM: &SkinnyGEMM{Name: "proj", N: 1024, K: 1024, Weight: WeightBF16, Out: BF16}},
	}}
	for dev, want := range pinned {
		got, err := plan.EstimateNs(CostConfig{Device: dev})
		if err != nil || fmt.Sprintf("%.17g", got) != want {
			t.Errorf("%s: %.17g, %v; want %s", dev, got, err, want)
		}
	}
}

// pinned holds EstimateNs of the plan in TestEstimateUnchangedOnDevices as
// the commit before memory levels printed it with %.17g.
var pinned = map[string]string{
	"NVIDIA GB10": "24028.554257095158",
	"NVIDIA H200": "7576.2354040168148",
	"NVIDIA L4":   "22512.391437308866",
	"sm_121":      "24028.554257095158",
}

func ExamplePlan_EstimateKernels() {
	plan := rowPlan(2, false)
	cfg := CostConfig{
		Ceiling:  cudaroofline.Ceiling{PeakMemoryGBps: 100, PeakTFLOPS: 1},
		LaunchNs: 1000,
		Replay:   true,
		L2Bytes:  24 << 20,
		L2GBps:   400,
	}
	ks, err := plan.EstimateKernels(cfg)
	if err != nil {
		fmt.Println(err)
		return
	}
	for _, k := range ks {
		fmt.Printf("%.0f ns at %s: %s\n", k.Ns, k.Level, k.Reason)
	}
	// Output:
	// 6243 ns at l2: a pass touches 4194304 bytes, within the L2 capacity of 25165824
	// 6243 ns at l2: a pass touches 4194304 bytes, within the L2 capacity of 25165824
}
