package advisecheck_test

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/cudaprof/advise"
	"github.com/tmc/lib/nvidia/x/cudaprof/advise/advisecheck"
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
