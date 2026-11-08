package cudaflightrecorder

import (
	"context"
	"errors"
	"fmt"
	"io"
	"slices"

	"github.com/tmc/lib/nvidia/x/cudaprofile/iket"
)

// IKETTriggerPolicy defines sub-kernel phase latency ceilings and optional
// compile-time [iket.DAG] ordering checks for flight-recorder escalation.
type IKETTriggerPolicy struct {
	DAG            *iket.DAG
	MaxRegionP99Ns map[string]uint64
}

// IKETIncident reports the sub-kernel region summaries, DAG edge checks, and
// escalation trigger status of an evaluated [iket.Trace].
type IKETIncident struct {
	Triggered  bool
	Reason     string
	Regions    []iket.RegionSummary
	Edges      []iket.DAGEdgeSummary
	Violations []iket.DAGViolation
}

// EvaluateIKETIncident summarizes the sub-kernel regions of trace and checks
// them against policy's optional compile-time [iket.DAG] and per-region
// P99 latency ceilings.
func EvaluateIKETIncident(trace *iket.Trace, policy IKETTriggerPolicy) (*IKETIncident, error) {
	if trace == nil {
		return nil, errors.New("cudaflightrecorder: nil IKET trace")
	}
	if err := trace.Validate(); err != nil {
		return nil, fmt.Errorf("cudaflightrecorder: validate IKET trace: %w", err)
	}
	regions, err := trace.SummarizeRegions()
	if err != nil {
		return nil, fmt.Errorf("cudaflightrecorder: summarize IKET regions: %w", err)
	}

	inc := &IKETIncident{
		Regions: regions,
	}

	if policy.DAG != nil {
		edges, violations, err := policy.DAG.CheckTrace(trace)
		if err != nil {
			return nil, fmt.Errorf("cudaflightrecorder: check IKET DAG: %w", err)
		}
		inc.Edges = edges
		inc.Violations = violations
		if len(violations) > 0 {
			inc.Triggered = true
			inc.Reason = fmt.Sprintf("iket_dag_violation:%s->%s", violations[0].Source, violations[0].Target)
		}
	}

	if !inc.Triggered && len(policy.MaxRegionP99Ns) > 0 {
		p99ByName := iketRegionP99ByName(trace)
		for _, reg := range regions {
			limit, ok := policy.MaxRegionP99Ns[reg.Name]
			if !ok || limit == 0 {
				continue
			}
			p99 := p99ByName[reg.Name]
			if p99 == 0 && reg.MaxDurNs > 0 {
				p99 = reg.MaxDurNs
			}
			if p99 > limit {
				inc.Triggered = true
				inc.Reason = fmt.Sprintf("iket_p99_exceeded:%s", reg.Name)
				break
			}
		}
	}

	return inc, nil
}

// SnapshotOnIKETIncident evaluates trace against policy and, when an incident
// is triggered, captures a flight-recorder snapshot bundle to w labeled with
// the incident's reason. When no incident is triggered, it returns a nil
// [Manifest] and the evaluated [IKETIncident] without taking a snapshot.
func (r *Recorder) SnapshotOnIKETIncident(
	ctx context.Context,
	w io.Writer,
	trace *iket.Trace,
	policy IKETTriggerPolicy,
) (*Manifest, *IKETIncident, error) {
	if r == nil {
		return nil, nil, errors.New("cudaflightrecorder: nil recorder")
	}
	if w == nil {
		return nil, nil, errors.New("cudaflightrecorder: nil snapshot writer")
	}
	inc, err := EvaluateIKETIncident(trace, policy)
	if err != nil {
		return nil, nil, err
	}
	if !inc.Triggered {
		return nil, inc, nil
	}
	manifest, err := r.Snapshot(ctx, w, inc.Reason)
	return manifest, inc, err
}

func iketRegionP99ByName(trace *iket.Trace) map[string]uint64 {
	byName := make(map[string][]uint64)
	collect := func(l iket.Launch) {
		for _, r := range l.Ranges {
			if r.RangeNameIdx >= 0 && r.RangeNameIdx < len(trace.StringTable) && r.EndTs >= r.StartTs {
				name := trace.StringTable[r.RangeNameIdx]
				byName[name] = append(byName[name], r.EndTs-r.StartTs)
			}
		}
	}
	for _, l := range trace.Launches {
		collect(l)
	}
	for _, gls := range trace.GraphLaunches {
		for _, l := range gls {
			collect(l)
		}
	}
	out := make(map[string]uint64, len(byName))
	for name, durs := range byName {
		if len(durs) == 0 {
			continue
		}
		slices.Sort(durs)
		idx := (len(durs) * 99) / 100
		if idx >= len(durs) {
			idx = len(durs) - 1
		}
		out[name] = durs[idx]
	}
	return out
}
