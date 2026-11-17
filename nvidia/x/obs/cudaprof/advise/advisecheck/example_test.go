package advisecheck_test

import (
	"fmt"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/advise"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/advise/advisecheck"
)

func Example() {
	rules, err := advisecheck.Rules()
	if err != nil {
		panic(err)
	}
	labels := &advisecheck.Labels{Schema: advisecheck.LabelsSchema, Cases: []advisecheck.Label{
		{Case: "a", Cause: "register-spill", Knob: "maxrregcount", Setting: 1, Kernel: "k03", Expect: []string{"spill"}, Confirm: "l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum"},
		{Case: "b", Cause: "register-spill", Knob: "maxrregcount", Setting: 0, Kernel: "k03", Expect: []string{"spill"}, Confirm: "l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum"},
	}}
	spill := advise.Item{Rule: "spill", Severity: advise.SeverityCost, Location: advise.Location{Kernel: "k03"}}
	reports := map[string]*advise.Report{
		"a": {Items: []advise.Item{spill}},
		"b": {Items: []advise.Item{spill}}, // fires with the cause absent
	}
	sc, err := advisecheck.Score(rules, labels, reports, 1)
	if err != nil {
		panic(err)
	}
	for _, r := range sc.Rules {
		fmt.Printf("%s: precision %.2f (%d/%d), recall %.2f (%d/%d), knob 0 fired %d of %d\n",
			r.Rule, r.Precision(), r.TP, r.TP+r.FP, r.Recall(), r.TP, r.TP+r.FN, r.KnobZeroFired, r.KnobZero)
	}
	// Output:
	// spill: precision 0.50 (1/2), recall 1.00 (1/1), knob 0 fired 1 of 1
}

func ExampleCheckBlind() {
	labels := &advisecheck.Labels{Cases: []advisecheck.Label{{Case: "a", Cause: "bank-conflict", Knob: "smem-stride"}}}
	leaks := advisecheck.CheckBlind(labels, map[string][]byte{
		"neutral.pprof": []byte("kernel k05"),
		"leaky.pprof":   []byte("kernel bank_conflict_k05"),
	})
	fmt.Println(leaks)
	// Output:
	// [{leaky.pprof bank_conflict}]
}

func ExampleCheckTokens() {
	toks := advisecheck.Tokens("l2-neighbour", "abc")
	fmt.Println(toks)
	leaks := advisecheck.CheckTokens(toks, map[string][]byte{
		"steps.jsonl": []byte(`{"step":7,"tag":"L2 neighbour"}`),
	})
	fmt.Println(leaks)
	// Output:
	// [l2-neighbour l2_neighbour l2 neighbour]
	// [{steps.jsonl l2 neighbour}]
}

func ExampleScorecard_RecallAllCauses() {
	rules, err := advisecheck.Rules()
	if err != nil {
		panic(err)
	}
	labels := &advisecheck.Labels{Schema: advisecheck.LabelsSchema, Cases: []advisecheck.Label{
		{Case: "c1", Cause: "register-spill", Knob: "maxrregcount", Setting: 1, Kernel: "k07", Expect: []string{"spill"}, Confirm: "l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum"},
		{Case: "c2", Cause: "l2-thrash", Knob: "ws-over-l2", Setting: 2, Kernel: "k10", Expect: nil, Confirm: "lts__t_sector_hit_rate.pct"},
		{Case: "n1", Cause: advisecheck.CauseNull, Knob: "null-gemm", Setting: 0, Kernel: "", Expect: nil, Confirm: "sm__pipe_tensor_op_hmma_cycles_active.avg"},
	}}
	reports := map[string]*advise.Report{
		"c1": {Items: []advise.Item{{Rule: "spill", Severity: advise.SeverityReadFirst, Location: advise.Location{Kernel: "k07"}}}},
		"c2": {},
		"n1": {Items: []advise.Item{{Rule: "tensor-path", Severity: advise.SeverityContext, NoRuntimeAttribution: true, Location: advise.Location{Kernel: "gemm"}}}},
	}
	sc, err := advisecheck.Score(rules, labels, reports, 1)
	if err != nil {
		panic(err)
	}
	fmt.Printf("modeled recall %.2f, all-cause recall %.2f (unmodeled %d)\n", sc.Recall(), sc.RecallAllCauses(), sc.UnmodeledFN)
	for _, c := range sc.Causes {
		fmt.Printf("cause %s: recall %.2f (%d/%d) no-rule=%v\n", c.Cause, c.Recall(), c.Recalled, c.Positives, c.NoRule)
	}
	for _, r := range sc.Rules {
		fmt.Printf("rule %s: null-fp %.2f (%d/%d) null-context %d\n", r.Rule, r.NullFPRate(), r.NullCostFired, r.NullCases, r.NullContextFired)
	}
	// Output:
	// modeled recall 1.00, all-cause recall 0.50 (unmodeled 1)
	// cause l2-thrash: recall 0.00 (0/1) no-rule=true
	// cause register-spill: recall 1.00 (1/1) no-rule=false
	// rule spill: null-fp 0.00 (0/1) null-context 0
	// rule tensor-path: null-fp 0.00 (0/1) null-context 1
}
