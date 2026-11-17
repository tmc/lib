package rank_test

import (
	"bytes"
	"context"
	"fmt"
	cudasearch "github.com/tmc/lib/nvidia/x/ir/rank"
	"github.com/tmc/lib/nvidia/x/obs/iket"
	"strings"
)

func ExampleNewCandidateQuarantine() {
	store, err := cudasearch.NewCandidateQuarantine(16, 16384)
	if err != nil {
		panic(err)
	}
	entries, bytes := store.Retained()
	fmt.Println(entries, bytes > 0)
	// Output: 0 true
}

func ExampleCandidateQuarantine_Import() {
	// This example supplies local policy assertions, not a GPU-fault proof.
	association := iket.CandidateAssociation{Version: 1, Kind: iket.CandidateReferenceMismatch, IdentityProvenance: iket.CallerAssertedCandidateIdentity, ExecutableID: "compiler artifact and launch", Generation: 1, WorkloadKey: strings.Repeat("a", 64), InputKey: strings.Repeat("b", 64), VerificationKey: strings.Repeat("c", 64)}
	r, err := iket.New(iket.FlightConfig{Capacity: 1})
	if err != nil {
		panic(err)
	}
	defer r.Close()
	var archive bytes.Buffer
	_, err = r.FaultSnapshot(context.Background(), &archive, iket.FaultInfo{ErrorName: iket.CandidateReferenceMismatch, Candidate: &association})
	if err != nil {
		panic(err)
	}
	store, err := cudasearch.NewCandidateQuarantine(16, 16384)
	if err != nil {
		panic(err)
	}
	if err := store.Import(&archive); err != nil {
		panic(err)
	}
	entries, _ := store.Retained()
	fmt.Println(entries)
	// Install &cudasearch.FailureEvidence{Quarantine: store} on the concrete
	// ExecutableEvaluator. Matching compiled owners close before evaluation.
	// Output: 1
}
