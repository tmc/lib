package advise

import (
	"testing"

	"github.com/tmc/lib/nvidia/x/isa/ptx"
	"github.com/tmc/lib/nvidia/x/isa/sass"
)

func TestNondeterministicAtomicsRequiresHotNonCollectiveKernel(t *testing.T) {
	var d sass.Disassembly
	for _, name := range []string{"hot", "cold", "unexecuted", "ncclKernel_AllReduce"} {
		d.Functions = append(d.Functions, &sass.Function{Name: name, Instructions: []sass.Instruction{
			{Opcode: "ATOM.E.ADD.F32"},
		}})
	}
	p := &ptx.Module{Kernels: []*ptx.Kernel{
		{Name: "fallback", Entry: true, Instructions: []ptx.Instruction{{Opcode: "red.global.add.bf16"}}},
	}}
	r := new(Report)
	auditNondeterministicAtomics(r, &d, nil, p, map[string]int64{
		"hot": 10, "cold": 1, "ncclKernel_AllReduce": 500, "fallback": 500,
	}, 1011)
	if len(r.Items) != 1 || r.Items[0].Location.Kernel != "fallback" {
		t.Fatalf("findings = %+v, want only PTX fallback", r.Items)
	}
	r.Items = nil
	auditNondeterministicAtomics(r, &d, nil, nil, map[string]int64{"hot": 100}, 100)
	if len(r.Items) != 1 || r.Items[0].Location.Kernel != "hot" {
		t.Fatalf("findings = %+v, want executed SASS atomic", r.Items)
	}
}

func TestAppendCalibrationVerdictUnique(t *testing.T) {
	path := t.TempDir() + "/ledger.jsonl"
	in := VerdictCalibrationInput{VerdictID: "v1", RuleIDs: []string{"spill", "no-tma-utmaldg"}, PredictedGainPct: 20, MeasuredGainPct: 10}
	const n = 12
	type result struct {
		entry    CalibrationEntry
		appended bool
		err      error
	}
	done := make(chan result, n)
	for range n {
		go func() {
			e, appended, err := AppendCalibrationVerdictUnique(path, in)
			done <- result{e, appended, err}
		}()
	}
	count := 0
	for range n {
		r := <-done
		if r.err != nil || !r.entry.IsJoint() {
			t.Fatalf("append = %+v, %v", r.entry, r.err)
		}
		if r.appended {
			count++
		}
	}
	if count != 1 {
		t.Fatalf("%d appends for one ID, want 1", count)
	}
}
