package ncclx

import "time"

// SubmissionTransport identifies the API that accepted a host submission.
type SubmissionTransport string

const (
	TransportCUDAKernel SubmissionTransport = "cuda_kernel"
	TransportCUDAPeer   SubmissionTransport = "cuda_peer_kernel"
	TransportLibNCCL    SubmissionTransport = "libnccl"
)

// AllReduceResidual identifies a fused reduction and residual update.
const AllReduceResidual Operation = "all_reduce_residual"

// Submission is a host launch API interval, including argument preparation and
// context selection. End means submission returned, not device completion or
// data readiness. Start and End retain Go's monotonic time component.
type Submission struct {
	Rank, Device int
	Transport    SubmissionTransport
	Operation    Operation
	Start, End   time.Time
	Err          error
}

// SetObserver installs an optional synchronous launch observer, or disables it
// with nil. The observer must not reenter g. For a valid rank it runs on success and failure and
// adds no synchronization. Install or remove it while submissions are quiescent.
// Callers retain a host-to-timeline clock mapping before exporting timestamps.
func (g *Group) SetObserver(fn func(Submission)) { g.observer = fn }

func (g *Group) beginSubmission(rank int, transport SubmissionTransport, operation Operation) func(error) {
	observe := g.observer
	if observe == nil || rank < 0 || rank >= g.Size() {
		return nil
	}
	start := time.Now()
	return func(err error) {
		observe(Submission{Rank: rank, Device: g.Device(rank).Ordinal(), Transport: transport, Operation: operation,
			Start: start, End: time.Now(), Err: err})
	}
}
