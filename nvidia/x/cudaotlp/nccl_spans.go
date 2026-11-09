package cudaotlp

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/nccljoin"
)

// NCCLCollectiveSpans bridges a joined Inspector operation using separately
// observed calibrated phase timestamps keyed by rank. Inspector dump timestamps,
// durations and kernel start timestamps cannot establish arrival or data ready.
// Exactly one joined observation per observed rank is required; repeated dumps
// must be selected explicitly by the caller. Missing peers stay incomplete.
// Scope identifies the capture/job/communicator epoch, not a clock mapping.
func NCCLCollectiveSpans(traceID, parentID string, scope nccljoin.Scope, group nccljoin.Collective, phases map[int]CollectiveRank) ([]Span, error) {
	if scope.Capture == "" || scope.Job == "" || scope.Epoch == "" {
		return nil, fmt.Errorf("cudaotlp: nccl scope required")
	}
	rec := CollectiveTrace{Capture: scope.Capture, Communicator: group.Communicator, Operation: group.Name, Sequence: group.Sequence, Expected: group.Expected}
	seen := map[int]bool{}
	observations := map[int]nccljoin.Observation{}
	for _, o := range group.Observations {
		rank := o.Header.Rank
		phase, ok := phases[rank]
		if seen[rank] || !ok || phase.Clock.Rank != rank || o.Header.ID != group.Communicator || o.Collective.Sequence != group.Sequence || o.Collective.Name != group.Name {
			return nil, fmt.Errorf("cudaotlp: nccl observation needs unique matching phase provenance")
		}
		seen[rank] = true
		observations[rank] = o
		rec.Ranks = append(rec.Ranks, phase)
	}
	if len(phases) != len(seen) {
		return nil, fmt.Errorf("cudaotlp: nccl phases include unobserved ranks")
	}
	spans, err := CollectiveSpans(traceID, parentID, rec)
	if err != nil {
		return nil, err
	}
	for i := range spans {
		spans[i].SpanID = DeterministicSpanID(spans[i].SpanID, scope.Job, scope.Epoch)
		spans[i].Attrs["collective.job"] = scope.Job
		spans[i].Attrs["collective.epoch"] = scope.Epoch
		o := observations[spans[i].Attrs["rank"].(int)]
		spans[i].Attrs["collective.observation_capture"] = o.Capture
		spans[i].Attrs["collective.hostname"] = o.Metadata.Hostname
		spans[i].Attrs["collective.pid"] = o.Metadata.PID
		spans[i].Attrs["collective.mechanism"] = o.Metadata.Mechanism
		spans[i].Attrs["collective.timing_source"] = o.Collective.TimingSource
		spans[i].Attrs["bytes"] = o.Collective.Bytes
	}
	return spans, nil
}
