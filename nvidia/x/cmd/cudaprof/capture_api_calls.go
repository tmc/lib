package main

import (
	"encoding/json"
	"fmt"
	"strconv"
)

// captureAPICalls is the agent's account of the runtime and driver API calls
// whose records it did not keep. By default (CUDAPROF_API_RECORDS=referenced)
// the agent keeps only the API records an activity record names by
// correlation id -- launches, copies, memsets and synchronization calls -- and
// replaces every other one with a count for its cbid, so the journal still
// says how often each call was made.
//
// Runtime and Driver are the finalized totals; RuntimeCalls and DriverCalls
// the final per-cbid counts, which sum to them. Incomplete says they do not:
// the final counts were lost or never written, so the totals stand and the
// per-cbid split is partial.
type captureAPICalls struct {
	Mode         string            `json:"mode"`
	Runtime      uint64            `json:"runtime"`
	Driver       uint64            `json:"driver"`
	RuntimeCalls map[uint32]uint64 `json:"runtime_calls,omitempty"`
	DriverCalls  map[uint32]uint64 `json:"driver_calls,omitempty"`
	Incomplete   bool              `json:"incomplete,omitempty"`
}

// captureAPICallsPayload is one api_calls record. The agent writes one set
// per domain with each window and a final set once callbacks have closed;
// a set too large for one record is split into parts.
type captureAPICallsPayload struct {
	Kind   string            `json:"kind"`
	Window uint64            `json:"window"`
	Final  bool              `json:"final"`
	Domain string            `json:"domain"`
	Part   uint64            `json:"part"`
	Last   bool              `json:"last"`
	Calls  map[string]uint64 `json:"calls"`
}

// apiCallSets accumulates the newest api_calls set per domain while a
// journal is read. The counts are cumulative, so only the newest set
// matters; a reader that summed every set would count each call once per
// window.
type apiCallSets struct {
	domains map[string]*apiCallSet
}

type apiCallSet struct {
	window uint64
	final  bool
	last   bool
	calls  map[uint32]uint64
}

// add folds one api_calls record into the sets.
func (s *apiCallSets) add(raw []byte) error {
	var p captureAPICallsPayload
	if err := json.Unmarshal(raw, &p); err != nil {
		return fmt.Errorf("decode api_calls record: %w", err)
	}
	if p.Kind != "api_calls" || (p.Domain != "runtime" && p.Domain != "driver") {
		return fmt.Errorf("untyped api_calls record")
	}
	if s.domains == nil {
		s.domains = map[string]*apiCallSet{}
	}
	cur := s.domains[p.Domain]
	if cur == nil || p.Window > cur.window || (p.Window == cur.window && p.Final && !cur.final) {
		cur = &apiCallSet{window: p.Window, final: p.Final, calls: map[uint32]uint64{}}
		s.domains[p.Domain] = cur
	} else if p.Window != cur.window || p.Final != cur.final {
		return fmt.Errorf("api_calls set %d for %s arrived after set %d", p.Window, p.Domain, cur.window)
	}
	for k, n := range p.Calls {
		cbid, err := strconv.ParseUint(k, 10, 32)
		if err != nil {
			return fmt.Errorf("api_calls cbid %q: %w", k, err)
		}
		cur.calls[uint32(cbid)] += n
	}
	cur.last = cur.last || p.Last
	return nil
}

// result pairs the final sets with the finalized totals.
func (s *apiCallSets) result(totals *captureAPICalls) *captureAPICalls {
	if totals == nil {
		return nil
	}
	out := *totals
	complete := func(domain string, total uint64) map[uint32]uint64 {
		set := s.domains[domain]
		if set == nil || !set.final || !set.last {
			out.Incomplete = out.Incomplete || total > 0
			return nil
		}
		var sum uint64
		for _, n := range set.calls {
			sum += n
		}
		if sum != total {
			out.Incomplete = true
		}
		if len(set.calls) == 0 {
			return nil
		}
		return set.calls
	}
	out.RuntimeCalls = complete("runtime", out.Runtime)
	out.DriverCalls = complete("driver", out.Driver)
	return &out
}

// add accumulates o into a, for a capture merged from several processes.
func (a *captureAPICalls) add(o *captureAPICalls) {
	if o == nil {
		return
	}
	switch a.Mode {
	case "":
		a.Mode = o.Mode
	case o.Mode:
	default:
		a.Mode = "mixed"
	}
	a.Runtime += o.Runtime
	a.Driver += o.Driver
	a.RuntimeCalls = addCalls(a.RuntimeCalls, o.RuntimeCalls)
	a.DriverCalls = addCalls(a.DriverCalls, o.DriverCalls)
	a.Incomplete = a.Incomplete || o.Incomplete
}

func addCalls(dst, src map[uint32]uint64) map[uint32]uint64 {
	if len(src) == 0 {
		return dst
	}
	if dst == nil {
		dst = map[uint32]uint64{}
	}
	for cbid, n := range src {
		dst[cbid] += n
	}
	return dst
}
