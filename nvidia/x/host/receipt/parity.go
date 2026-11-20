package receipt

import "context"

// A ParityRunner re-executes the subjects and oracles of a parity section.
// Runners that do not implement it leave the parity claim at recomputed or
// unverified.
//
// RunParity returns [ErrSkipCheck] when it does not re-run in this mode (for
// example, static verification). A crash, timeout, missing output or runtime
// mismatch is returned as an error and makes Verify fail with ERROR, never a
// FAIL.
type ParityRunner interface {
	RunParity(ctx context.Context, r *Receipt, b *Bundle) (*ParityRun, error)
}

// ParityRun holds fresh outputs: per oracle id, per subject id ("candidate",
// control ids), per case id, per call (1-based), the output tensors as bytes.
// The runner returns them; Verify grades them, never the runner.
type ParityRun struct {
	Device   ParityDevice
	Oracles  map[string]map[string][]Tensor         // oracle -> case -> outputs
	Subjects map[string]map[string]map[int][]Tensor // subject -> case -> call -> outputs
	Ports    map[string]bool                        // subject -> port re-applied and digest matched
	Driver   string                                 // digest of the driver that ran
}

// ParityDevice identifies the device a parity section was measured on.
type ParityDevice struct {
	Name          string `json:"name"`
	DriverVersion string `json:"driver_version,omitempty"`
}
