package checkpoint

import "fmt"

// State represents the CUDA checkpoint lifecycle state of a process,
// corresponding to CUprocessState in the CUDA Driver API.
type State int32

const (
	StateRunning       State = 0 // normal execution; CUDA API calls proceed
	StateLocked        State = 1 // CUDA API calls are blocked
	StateCheckpointed  State = 2 // GPU memory copied out and device handles released
	StateFailed        State = 3 // unrecoverable checkpoint/restore failure
	StateCheckpointing State = 4 // asynchronous custom-storage checkpoint in flight
	StateRestoring     State = 5 // asynchronous custom-storage restore in flight
)

// String returns the canonical lowercase name of s, or "state(N)" if unknown.
func (s State) String() string {
	switch s {
	case StateRunning:
		return "running"
	case StateLocked:
		return "locked"
	case StateCheckpointed:
		return "checkpointed"
	case StateFailed:
		return "failed"
	case StateCheckpointing:
		return "checkpointing"
	case StateRestoring:
		return "restoring"
	default:
		return fmt.Sprintf("state(%d)", int32(s))
	}
}

// ParseState parses a lowercase process state name such as "running" or
// "checkpointed".
func ParseState(s string) (State, error) {
	switch s {
	case "running":
		return StateRunning, nil
	case "locked":
		return StateLocked, nil
	case "checkpointed":
		return StateCheckpointed, nil
	case "failed":
		return StateFailed, nil
	case "checkpointing":
		return StateCheckpointing, nil
	case "restoring":
		return StateRestoring, nil
	default:
		return 0, fmt.Errorf("parse state %q: unknown state", s)
	}
}
