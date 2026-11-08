package cudacmp_test

import (
	"fmt"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudacmp"
	"github.com/tmc/lib/nvidia/x/cudaprofile"
	"github.com/tmc/lib/nvidia/x/cudaprofile/iket"
)

func buildTestIKETTrace(t *testing.T, kernel string, events []cudaprofile.Event, names map[uint16]string) *iket.Trace {
	t.Helper()
	tr := &cudaprofile.Trace{
		Config: cudaprofile.Config{Rings: 1, Capacity: len(events)},
		Events: events,
	}
	it, err := iket.FromSpanTrace(tr, kernel, [3]int{1, 1, 1}, [3]int{128, 1, 1}, names)
	if err != nil {
		t.Fatalf("FromSpanTrace: %v", err)
	}
	return it
}

func TestCompareIKET(t *testing.T) {
	names := map[uint16]string{
		1: "load_gmem",
		2: "mma_main",
		3: "epilogue",
	}

	baseTrace := buildTestIKETTrace(t, "sm100_gemm", []cudaprofile.Event{
		{Start: 1000, End: 1600, SM: 0, Block: 0, Warp: 0, ID: 1}, // 600ns
		{Start: 1650, End: 2650, SM: 0, Block: 0, Warp: 0, ID: 2}, // 1000ns, gap +50ns
		{Start: 2700, End: 3100, SM: 0, Block: 0, Warp: 0, ID: 3}, // 400ns, gap +50ns
	}, names)

	fasterCand := buildTestIKETTrace(t, "sm100_gemm", []cudaprofile.Event{
		{Start: 1000, End: 1300, SM: 0, Block: 0, Warp: 0, ID: 1}, // 300ns (2x faster)
		{Start: 1350, End: 1850, SM: 0, Block: 0, Warp: 0, ID: 2}, // 500ns (2x faster), gap +50ns
		{Start: 1900, End: 2100, SM: 0, Block: 0, Warp: 0, ID: 3}, // 200ns (2x faster), gap +50ns
	}, names)

	regressedCand := buildTestIKETTrace(t, "sm100_gemm", []cudaprofile.Event{
		{Start: 1000, End: 1600, SM: 0, Block: 0, Warp: 0, ID: 1}, // 600ns (same)
		{Start: 1500, End: 3500, SM: 0, Block: 0, Warp: 0, ID: 2}, // 2000ns (regressed, and gap -100ns violation)
		{Start: 3600, End: 4000, SM: 0, Block: 0, Warp: 0, ID: 3}, // 400ns (same), gap +100ns
	}, names)

	dag, err := iket.NewDAG("gemm_pipeline")
	if err != nil {
		t.Fatal(err)
	}
	if err := dag.AddEdge("load_gmem", "mma_main", "smem_a", "mbarrier"); err != nil {
		t.Fatal(err)
	}
	if err := dag.AddEdge("mma_main", "epilogue", "tmem_d", "tcgen05_fence"); err != nil {
		t.Fatal(err)
	}

	invalidTrace := &iket.Trace{
		StringTable: []string{""},
	}
	invalidDAG := &iket.DAG{
		Name:    "broken",
		Regions: []string{"a", "a"},
	}

	tests := []struct {
		name            string
		base            *iket.Trace
		cand            *iket.Trace
		dag             *iket.DAG
		wantErr         bool
		wantBaseTotalNs uint64
		wantCandTotalNs uint64
		wantDeltaNs     int64
		wantSpeedup     float64
		wantRegressed   map[string]bool
		wantCandViols   int
		wantNewViols    int
	}{
		{
			name:            "faster_candidate",
			base:            baseTrace,
			cand:            fasterCand,
			dag:             dag,
			wantBaseTotalNs: 2000,
			wantCandTotalNs: 1000,
			wantDeltaNs:     -1000,
			wantSpeedup:     2.0,
			wantRegressed: map[string]bool{
				"epilogue":  false,
				"load_gmem": false,
				"mma_main":  false,
			},
			wantCandViols: 0,
			wantNewViols:  0,
		},
		{
			name:            "regressed_candidate_with_new_dag_violation",
			base:            baseTrace,
			cand:            regressedCand,
			dag:             dag,
			wantBaseTotalNs: 2000,
			wantCandTotalNs: 3000,
			wantDeltaNs:     1000,
			wantSpeedup:     2000.0 / 3000.0,
			wantRegressed: map[string]bool{
				"epilogue":  false,
				"load_gmem": false,
				"mma_main":  true,
			},
			wantCandViols: 1,
			wantNewViols:  1,
		},
		{
			name:    "nil_baseline",
			base:    nil,
			cand:    fasterCand,
			wantErr: true,
		},
		{
			name:    "nil_candidate",
			base:    baseTrace,
			cand:    nil,
			wantErr: true,
		},
		{
			name:    "invalid_baseline",
			base:    invalidTrace,
			cand:    fasterCand,
			wantErr: true,
		},
		{
			name:    "invalid_candidate",
			base:    baseTrace,
			cand:    invalidTrace,
			wantErr: true,
		},
		{
			name:    "invalid_dag",
			base:    baseTrace,
			cand:    fasterCand,
			dag:     invalidDAG,
			wantErr: true,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			comp, err := cudacmp.CompareIKET(tc.base, tc.cand, tc.dag)
			if (err != nil) != tc.wantErr {
				t.Fatalf("CompareIKET error = %v, wantErr %v", err, tc.wantErr)
			}
			if tc.wantErr {
				return
			}
			if comp.Kernel != "sm100_gemm" {
				t.Errorf("Kernel = %q, want sm100_gemm", comp.Kernel)
			}
			if comp.BaselineTotalNs != tc.wantBaseTotalNs {
				t.Errorf("BaselineTotalNs = %d, want %d", comp.BaselineTotalNs, tc.wantBaseTotalNs)
			}
			if comp.CandidateTotalNs != tc.wantCandTotalNs {
				t.Errorf("CandidateTotalNs = %d, want %d", comp.CandidateTotalNs, tc.wantCandTotalNs)
			}
			if comp.DeltaTotalNs != tc.wantDeltaNs {
				t.Errorf("DeltaTotalNs = %d, want %d", comp.DeltaTotalNs, tc.wantDeltaNs)
			}
			if comp.OverallSpeedup != tc.wantSpeedup {
				t.Errorf("OverallSpeedup = %v, want %v", comp.OverallSpeedup, tc.wantSpeedup)
			}
			for _, r := range comp.Regions {
				if got, want := r.Regressed, tc.wantRegressed[r.Name]; got != want {
					t.Errorf("region %q Regressed = %v, want %v", r.Name, got, want)
				}
			}
			if comp.CandidateViolations != tc.wantCandViols {
				t.Errorf("CandidateViolations = %d, want %d", comp.CandidateViolations, tc.wantCandViols)
			}
			newViols := 0
			for _, e := range comp.Edges {
				if e.NewViolations {
					newViols++
				}
			}
			if newViols != tc.wantNewViols {
				t.Errorf("edges with NewViolations = %d, want %d", newViols, tc.wantNewViols)
			}
		})
	}
}

func ExampleCompareIKET() {
	names := map[uint16]string{1: "load_gmem", 2: "mma_main"}
	baseTr := &cudaprofile.Trace{
		Config: cudaprofile.Config{Rings: 1, Capacity: 4},
		Events: []cudaprofile.Event{
			{Start: 1000, End: 1400, Block: 0, Warp: 0, ID: 1},
			{Start: 1450, End: 2050, Block: 0, Warp: 0, ID: 2},
		},
	}
	candTr := &cudaprofile.Trace{
		Config: cudaprofile.Config{Rings: 1, Capacity: 4},
		Events: []cudaprofile.Event{
			{Start: 1000, End: 1200, Block: 0, Warp: 0, ID: 1},
			{Start: 1250, End: 1550, Block: 0, Warp: 0, ID: 2},
		},
	}
	baseIKET, _ := iket.FromSpanTrace(baseTr, "sm100_gemm", [3]int{1, 1, 1}, [3]int{128, 1, 1}, names)
	candIKET, _ := iket.FromSpanTrace(candTr, "sm100_gemm", [3]int{1, 1, 1}, [3]int{128, 1, 1}, names)

	dag, _ := iket.NewDAG("gemm_pipeline")
	_ = dag.AddEdge("load_gmem", "mma_main", "smem_a", "mbarrier")

	comp, err := cudacmp.CompareIKET(baseIKET, candIKET, dag)
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	fmt.Printf("kernel=%s speedup=%.2fx violations=%d->%d\n",
		comp.Kernel, comp.OverallSpeedup, comp.BaselineViolations, comp.CandidateViolations)
	for _, r := range comp.Regions {
		fmt.Printf("%s: %dns -> %dns (%.2fx, regressed=%v)\n",
			r.Name, r.BaselineTotalNs, r.CandidateTotalNs, r.Speedup, r.Regressed)
	}
	// Output:
	// kernel=sm100_gemm speedup=2.00x violations=0->0
	// load_gmem: 400ns -> 200ns (2.00x, regressed=false)
	// mma_main: 600ns -> 300ns (2.00x, regressed=false)
}
