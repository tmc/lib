package eval_test

import (
	"context"
	"fmt"
	"os"

	"github.com/tmc/lib/nvidia/x/host/eval"
)

func Example_changeadmission() {
	dir, _ := os.MkdirTemp("", "admit")
	defer os.RemoveAll(dir)

	// Every runner here reports a passing host gate; the mutant gate's
	// runner cannot run, so the candidate is withheld, not retained.
	host := eval.RunnerFunc(func(context.Context, *eval.Candidate) (eval.AdmissionResult, error) {
		out := `{"Action":"pass","Test":"TestA"}
{"Action":"pass","Test":"TestB"}
{"Action":"skip","Test":"TestGPU"}
`
		// The counts are derived from the record, not reported.
		return eval.AdmissionResult{
			Records: []*eval.Record{{Name: "go test", Format: eval.FormatTest2JSON, Output: []byte(out)}},
		}, nil
	})
	notYet := eval.RunnerFunc(func(context.Context, *eval.Candidate) (eval.AdmissionResult, error) {
		return eval.AdmissionResult{}, fmt.Errorf("no mutant runner")
	})
	s := &eval.Sequence{
		Gates: []eval.AdmissionGate{
			{Kind: eval.Host, Runner: host},
			{Kind: eval.Mutant, Runner: notYet},
			{Kind: eval.Parity, Runner: notYet},
			{Kind: eval.Paired, Runner: notYet},
			{Kind: eval.HeldOut, Runner: notYet},
		},
		Store: &eval.DirStore{Dir: dir},
	}
	r, err := s.Run(context.Background(), eval.Candidate{
		Kind: "patch", Base: "ae512c8e1", Patch: "9f2c", Incumbent: "ae512c8e1",
	})
	if err != nil {
		fmt.Println(err)
		return
	}
	for _, g := range r.Gates {
		fmt.Printf("%-8s %-8s %s\n", g.Gate, g.Status, g.Reason)
	}
	fmt.Println(r.Verdict)
	fmt.Println("verify:", eval.Verify(os.DirFS(dir), r))
	// Output:
	// host     PASS     2 of 3 passed, 1 skipped
	// mutant   NOT_RUN  runner: no mutant runner
	// parity   NOT_RUN  stopped at mutant
	// paired   NOT_RUN  stopped at mutant
	// heldout  NOT_RUN  stopped at mutant
	// WITHHELD
	// verify: <nil>
}
