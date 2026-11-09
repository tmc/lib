package cudaotlp

import (
	"cmp"
	"encoding/json"
	"errors"
	"fmt"
	"slices"
)

// A SessionCoverage says how much of a session span its direct children
// account for. Host children (span_kind or cuda.hierarchy_level "host")
// count their measured host.wall_duration_ns; the others count the union
// of their intervals, clamped to the session, so overlapping children do
// not count twice.
type SessionCoverage struct {
	SessionNs   uint64  // the session span's duration
	DeviceNs    uint64  // the union of its non-host children
	HostNs      uint64  // its host children's host.wall_duration_ns, summed
	UncoveredNs uint64  // SessionNs less what the children cover
	Ratio       float64 // (DeviceNs + HostNs) / SessionNs, at most 1
}

// CheckSessionCoverage measures the coverage of the session span in spans,
// the first span without a parent, and stamps it on that span's attributes
// (session.child_coverage, session.child_coverage_pct, session.gpu_step_ns,
// session.host_wall_ns and session.uncovered_ns). It returns an error if
// the ratio is below minRatio, or if a host child lacks a positive
// host.wall_duration_ns or lasts longer than it: a host span stretched to
// tile a gap it did not measure.
func CheckSessionCoverage(spans []Span, minRatio float64) (SessionCoverage, error) {
	var c SessionCoverage
	i := slices.IndexFunc(spans, func(s Span) bool { return s.ParentID == "" })
	if i < 0 {
		return c, errors.New("cudaotlp: no session span")
	}
	session := &spans[i]
	if session.End <= session.Start {
		return c, fmt.Errorf("cudaotlp: session span %q bounds [%d, %d]", session.Name, session.Start, session.End)
	}
	c.SessionNs = session.End - session.Start
	var device [][2]uint64
	for _, s := range spans {
		if s.ParentID != session.SpanID {
			continue
		}
		if s.End <= s.Start {
			return c, fmt.Errorf("cudaotlp: session child %q bounds [%d, %d]", s.Name, s.Start, s.End)
		}
		if s.Attrs["span_kind"] != "host" && s.Attrs["cuda.hierarchy_level"] != "host" {
			start, end := max(s.Start, session.Start), min(s.End, session.End)
			if end > start {
				device = append(device, [2]uint64{start, end})
			}
			continue
		}
		wall, ok := hostWallNs(s.Attrs["host.wall_duration_ns"])
		if !ok {
			return c, fmt.Errorf("cudaotlp: host span %q has no positive host.wall_duration_ns", s.Name)
		}
		if d := s.End - s.Start; d > wall {
			return c, fmt.Errorf("cudaotlp: host span %q lasts %d ns, more than its measured %d ns", s.Name, d, wall)
		}
		c.HostNs += wall
	}
	c.DeviceNs = unionNs(device)
	covered := min(c.DeviceNs+c.HostNs, c.SessionNs)
	c.UncoveredNs = c.SessionNs - covered
	c.Ratio = float64(covered) / float64(c.SessionNs)
	if session.Attrs != nil {
		session.Attrs["session.child_coverage"] = c.Ratio
		session.Attrs["session.child_coverage_pct"] = 100 * c.Ratio
		session.Attrs["session.gpu_step_ns"] = int64(c.DeviceNs)
		session.Attrs["session.host_wall_ns"] = int64(c.HostNs)
		session.Attrs["session.uncovered_ns"] = int64(c.UncoveredNs)
	}
	if c.Ratio < minRatio {
		return c, fmt.Errorf("cudaotlp: session child coverage %.4f ((device %d ns + host %d ns) / session %d ns) below %.4f",
			c.Ratio, c.DeviceNs, c.HostNs, c.SessionNs, minRatio)
	}
	return c, nil
}

// hostWallNs returns v, a host.wall_duration_ns attribute, as a positive
// count of nanoseconds.
func hostWallNs(v any) (uint64, bool) {
	var n float64
	switch v := v.(type) {
	case int:
		n = float64(v)
	case int64:
		n = float64(v)
	case uint64:
		return v, v > 0
	case float64:
		n = v
	case json.Number:
		if i, err := v.Int64(); err == nil {
			n = float64(i)
		} else if f, err := v.Float64(); err == nil {
			n = f
		}
	}
	if n <= 0 {
		return 0, false
	}
	return uint64(n), true
}

// unionNs returns the length of the union of intervals.
func unionNs(intervals [][2]uint64) uint64 {
	slices.SortFunc(intervals, func(a, b [2]uint64) int { return cmp.Compare(a[0], b[0]) })
	var total uint64
	var cur [2]uint64
	for i, iv := range intervals {
		if i > 0 && iv[0] <= cur[1] {
			cur[1] = max(cur[1], iv[1])
			continue
		}
		total += cur[1] - cur[0]
		cur = iv
	}
	return total + cur[1] - cur[0]
}
