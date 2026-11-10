package changeadmission_test

import (
	"context"
	"fmt"
	"os"

	"github.com/tmc/lib/nvidia/x/changeadmission"
)

func Example() {
	dir, _ := os.MkdirTemp("", "admit")
	defer os.RemoveAll(dir)

	// Every runner here reports a passing host gate; the mutant gate's
	// runner cannot run, so the candidate is withheld, not retained.
	host := changeadmission.RunnerFunc(func(context.Context, *changeadmission.Candidate) (changeadmission.Result, error) {
		out := `{"Action":"pass","Test":"TestA"}
{"Action":"pass","Test":"TestB"}
{"Action":"skip","Test":"TestGPU"}
`
		// The counts are derived from the record, not reported.
		return changeadmission.Result{
			Records: []*changeadmission.Record{{Name: "go test", Format: changeadmission.FormatTest2JSON, Output: []byte(out)}},
		}, nil
	})
	notYet := changeadmission.RunnerFunc(func(context.Context, *changeadmission.Candidate) (changeadmission.Result, error) {
		return changeadmission.Result{}, fmt.Errorf("no mutant runner")
	})
	s := &changeadmission.Sequence{
		Gates: []changeadmission.Gate{
			{Kind: changeadmission.Host, Runner: host},
			{Kind: changeadmission.Mutant, Runner: notYet},
			{Kind: changeadmission.Parity, Runner: notYet},
			{Kind: changeadmission.Paired, Runner: notYet},
			{Kind: changeadmission.HeldOut, Runner: notYet},
		},
		Store: &changeadmission.DirStore{Dir: dir},
	}
	r, err := s.Run(context.Background(), changeadmission.Candidate{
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
	fmt.Println("verify:", changeadmission.Verify(os.DirFS(dir), r))
	// Output:
	// host     PASS     2 of 3 passed, 1 skipped
	// mutant   NOT_RUN  runner: no mutant runner
	// parity   NOT_RUN  stopped at mutant
	// paired   NOT_RUN  stopped at mutant
	// heldout  NOT_RUN  stopped at mutant
	// WITHHELD
	// verify: <nil>
}
