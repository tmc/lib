package diag

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/isa/ptx"
)

// Identity identifies an exact uint64 mismatch at a logical output element.
// Other numerical policies and access-violation identities are unsupported.
// Its zero value is invalid.
type ReproIdentity struct {
	Index  uint64
	Policy string
}

// Identify validates the campaign's execution evidence and returns the
// runner-produced comparison identity. It never derives identity from prose.
func IdentifyRepro(run ptx.RunRecord) (ReproIdentity, error) {
	if verdict := ptx.Classify(run); verdict != ptx.VerdictMismatch {
		return ReproIdentity{}, fmt.Errorf("identify failure: unsupported verdict %s", verdict)
	}
	if run.Mismatch == nil {
		return ReproIdentity{}, fmt.Errorf("identify failure: missing comparison identity")
	}
	if run.Mismatch.Policy != "exact-uint64" {
		return ReproIdentity{}, fmt.Errorf("identify failure: unsupported comparison policy %q", run.Mismatch.Policy)
	}
	return ReproIdentity{Index: run.Mismatch.Index, Policy: run.Mismatch.Policy}, nil
}

// Matches reports whether a classified run reproduces i. A different verdict
// or output element does not reproduce it. Missing or invalid execution or
// comparison evidence is an error, not an accepted or healthy candidate.
func (i ReproIdentity) Matches(run ptx.RunRecord) (bool, error) {
	if i.Policy != "exact-uint64" {
		return false, fmt.Errorf("compare failure: invalid identity policy %q", i.Policy)
	}
	verdict := ptx.Classify(run)
	if verdict == ptx.VerdictHarnessError {
		return false, fmt.Errorf("compare failure: invalid execution evidence")
	}
	if verdict != ptx.VerdictMismatch {
		return false, nil
	}
	got, err := IdentifyRepro(run)
	if err != nil {
		return false, err
	}
	return got == i, nil
}
