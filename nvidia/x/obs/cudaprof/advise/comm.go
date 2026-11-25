package advise

import (
	"fmt"
	"sort"
	"strings"

	"github.com/tmc/lib/nvidia/cupti"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/timeline"
	"github.com/tmc/lib/nvidia/x/obs/internal/obsprofcore"
	// CategoryCommunication holds findings about collective and peer-to-peer
	// communication between devices.
)

const CategoryCommunication Category = "Communication"

// commKind names the communication mechanism of a device activity, or
// returns "" for one that is not communication.
//
// A collective kernel is not a compute hotspot. Its duration is the slowest
// peer's arrival plus the transfer, and on a single rank's timeline the two
// are indistinguishable: an NCCL all-reduce that "takes" 2 ms may have moved
// its bytes in 100 us and spun for the rest. Ranking it beside GEMMs, or
// telling its author to batch it, misreads both halves.
func commKind(ev timeline.Event) string {
	if strings.EqualFold(ev.Subtype, "memcpy") {
		if cupti.ActivityMemcpyKind(ev.CopyKind) == cupti.ActivityMemcpyKindPtop {
			return "peer copy"
		}
		return ""
	}
	return commKindName(ev.Name)
}

const (
	commKindEPDispatch = "EP dispatch"
	commKindEPCombine  = "EP combine"
)

func isEPCommKind(kind string) bool {
	return kind == commKindEPDispatch || kind == commKindEPCombine
}

// hasDelimitedPrefix reports whether sub appears in s not immediately preceded
// by an ASCII letter. This accepts start-of-string, '_', ':', spaces, and
// Itanium C++ mangling length digits (e.g. "12a2a_dispatch") while rejecting
// accidental suffix hits such as "sleep_dispatch" for "ep_dispatch".
func hasDelimitedPrefix(s, sub string) bool {
	for off := 0; off < len(s); {
		idx := strings.Index(s[off:], sub)
		if idx < 0 {
			return false
		}
		pos := off + idx
		if pos == 0 || s[pos-1] < 'a' || s[pos-1] > 'z' {
			return true
		}
		off = pos + 1
	}
	return false
}

// epCommKind classifies expert-parallel inter-rank dispatch and combine
// kernels (DeepEP intranode/internode/internode_ll, FlashInfer/TRT-LLM
// moe_a2a / moe_alltoall, SGLang all-to-all MoE).
// Local token-permutation kernels such as ds4_moe_expert_dispatch and metadata
// preparation kernels such as moeA2APrepareDispatchKernel return "".
func epCommKind(n string) string {
	if isEPPrepKernel(n) {
		return ""
	}
	hasDispatch := strings.Contains(n, "dispatch") ||
		strings.Contains(n, "sanitize_expert_ids") ||
		strings.Contains(n, "sanitizeexpertids")
	hasCombine := strings.Contains(n, "combine")
	if !hasDispatch && !hasCombine {
		return ""
	}
	isEP := strings.Contains(n, "deep_ep") ||
		strings.Contains(n, "low_latency_dispatch") ||
		strings.Contains(n, "low_latency_combine") ||
		strings.Contains(n, "cached_notify_dispatch") ||
		strings.Contains(n, "cached_notify_combine") ||
		strings.Contains(n, "internode_ll") ||
		strings.Contains(n, "alltoall") ||
		strings.Contains(n, "all_to_all") ||
		strings.Contains(n, "all2all") ||
		strings.Contains(n, "moe_a2a") ||
		strings.Contains(n, "moea2a") ||
		hasDelimitedPrefix(n, "a2a") ||
		hasDelimitedPrefix(n, "ep_dispatch") ||
		hasDelimitedPrefix(n, "ep_combine") ||
		hasDelimitedPrefix(n, "epdispatch") ||
		hasDelimitedPrefix(n, "epcombine")
	if !isEP {
		return ""
	}
	if hasDispatch {
		return commKindEPDispatch
	}
	return commKindEPCombine
}

// isEPPrepKernel reports whether n is a metadata preparation kernel
// (PrepareDispatch / PrepareCombine) rather than an inter-rank collective.
func isEPPrepKernel(n string) bool {
	return strings.Contains(n, "prepare_dispatch") ||
		strings.Contains(n, "prepare_combine") ||
		strings.Contains(n, "preparedispatch") ||
		strings.Contains(n, "preparecombine")
}

// CommKindName classifies a kernel by its name, returning the communication
// mechanism ("NCCL", "NVSHMEM", "NVLink multicast", "EP dispatch",
// "EP combine", or "collective") or "" when the kernel is not communication.
//
// The NCCL and NVSHMEM prefixes are the libraries' own. multimem and NVLS
// name the NVLink SHARP multicast path, which is how cudacollective and the
// e-graph collective emitters spell it. Expert-parallel dispatch and combine
// kernels (DeepEP, FlashInfer/TRT-LLM moe_a2a, SGLang all-to-all MoE) are
// classified before generic collective verbs so dispatch and combine stay
// distinguishable, and metadata prep kernels (PrepareDispatch/PrepareCombine)
// are excluded so collectives are not double-counted. The collective verbs
// catch kernels that fuse a collective into compute --
// allreduce_residual_rmsnorm, gemm_allreduce -- which communicate whatever
// else they do.
func CommKindName(name string) string {
	n := strings.ToLower(name)
	if n == "" || isEPPrepKernel(n) {
		return ""
	}
	switch {
	case strings.Contains(n, "nccl"):
		return "NCCL"
	case strings.Contains(n, "nvshmem"):
		return "NVSHMEM"
	case strings.Contains(n, "multimem"), strings.Contains(n, "nvls"):
		return "NVLink multicast"
	}
	if ep := epCommKind(n); ep != "" {
		return ep
	}
	for _, verb := range []string{"allreduce", "all_reduce", "allgather", "all_gather", "reduce_scatter", "reducescatter", "alltoall", "all_to_all", "2shot_pull", "two_shot", "cross_device_reduce", "custom_ar_"} {
		if strings.Contains(n, verb) {
			return "collective"
		}
	}
	return ""
}

func commKindName(name string) string { return CommKindName(name) }

// commSummary is how one device's timeline divides between communication
// and compute.
type commSummary struct {
	span    uint64
	comm    uint64 // union of communication activity
	compute uint64 // union of every other device activity

	// exposed is communication time during which no compute ran on any
	// stream: the part of the collective the step waits for.
	exposed uint64

	// idleBeforeComm is idle time that ended at a communication activity.
	// On a single rank it is the rank waiting to enter a collective -- a
	// late host, or NCCL's proxy, or a peer -- and no launch record on this
	// rank says which.
	idleBeforeComm uint64

	kernels []commKernel // by time, largest first
}

type commKernel struct {
	name    string
	kind    string
	count   int
	nanos   uint64
	exposed uint64
}

type interval struct{ start, end uint64 }

// union merges intervals, which it sorts in place.
func union(ivs []interval) []interval {
	if len(ivs) == 0 {
		return nil
	}
	sort.Slice(ivs, func(i, j int) bool { return ivs[i].start < ivs[j].start })
	out := []interval{ivs[0]}
	for _, x := range ivs[1:] {
		last := &out[len(out)-1]
		if x.start > last.end {
			out = append(out, x)
			continue
		}
		last.end = max(last.end, x.end)
	}
	return out
}

func total(ivs []interval) uint64 {
	var n uint64
	for _, iv := range ivs {
		n += iv.end - iv.start
	}
	return n
}

// uncovered returns how much of x no interval of cover (a union) overlaps.
func uncovered(x interval, cover []interval) uint64 {
	n := x.end - x.start
	i := sort.Search(len(cover), func(i int) bool { return cover[i].end > x.start })
	for ; i < len(cover) && cover[i].start < x.end; i++ {
		lo, hi := max(x.start, cover[i].start), min(x.end, cover[i].end)
		if hi > lo {
			n -= hi - lo
		}
	}
	return n
}

// resolvedGraphIDs returns the set of graph IDs that have at least one
// resolved per-node activity record in streams.
func resolvedGraphIDs(streams map[uint32][]timeline.Event) map[uint32]bool {
	var resolved map[uint32]bool
	for _, evs := range streams {
		for _, ev := range evs {
			if ev.GraphID != 0 && !strings.EqualFold(ev.Subtype, "graph_trace") {
				if resolved == nil {
					resolved = make(map[uint32]bool)
				}
				resolved[ev.GraphID] = true
			}
		}
	}
	return resolved
}

// summarizeRankActivity computes the total device span and busy union across
// streams, counting graph_trace replay envelopes when per-node records for
// that graph are absent (matching profileDutyCycle in duty.go).
func summarizeRankActivity(streams map[uint32][]timeline.Event) (span, busy uint64) {
	resolved := resolvedGraphIDs(streams)
	var all []interval
	var first, last uint64
	haveFirst := false
	for _, evs := range streams {
		for _, ev := range evs {
			graphTraceIsWork := ev.GraphID == 0 || !resolved[ev.GraphID]
			if !deviceWorkSubtype(ev.Subtype, graphTraceIsWork) || ev.End <= ev.Start {
				continue
			}
			all = append(all, interval{ev.Start, ev.End})
			if !haveFirst || ev.Start < first {
				first, haveFirst = ev.Start, true
			}
			last = max(last, ev.End)
		}
	}
	if !haveFirst || last <= first {
		return 0, 0
	}
	return last - first, total(union(all))
}

// summarizeCommunication divides a timeline between communication and
// compute. It returns ok=false when the timeline holds no timed
// communication.
func summarizeCommunication(streams map[uint32][]timeline.Event) (commSummary, bool) {
	resolved := resolvedGraphIDs(streams)
	var comm, compute, all []interval
	byName := map[string]*commKernel{}
	type commEvent struct {
		iv interval
		k  *commKernel
	}
	var commEvents []commEvent
	var first, last uint64
	haveFirst := false
	for _, evs := range streams {
		for _, ev := range evs {
			graphTraceIsWork := ev.GraphID == 0 || !resolved[ev.GraphID]
			if !deviceWorkSubtype(ev.Subtype, graphTraceIsWork) || ev.End <= ev.Start {
				continue
			}
			iv := interval{ev.Start, ev.End}
			all = append(all, iv)
			if !haveFirst || ev.Start < first {
				first, haveFirst = ev.Start, true
			}
			last = max(last, ev.End)
			kind := commKind(ev)
			if kind == "" {
				compute = append(compute, iv)
				continue
			}
			comm = append(comm, iv)
			k := byName[ev.Name]
			if k == nil {
				k = &commKernel{name: ev.Name, kind: kind}
				byName[ev.Name] = k
			}
			k.count++
			k.nanos += ev.End - ev.Start
			commEvents = append(commEvents, commEvent{iv, k})
		}
	}
	if len(comm) == 0 {
		return commSummary{}, false
	}
	starts := map[uint64]bool{}
	for _, iv := range comm {
		starts[iv.start] = true
	}
	compute = union(compute)
	s := commSummary{span: last - first, compute: total(compute)}
	for _, ce := range commEvents {
		ce.k.exposed += uncovered(ce.iv, compute)
	}
	commUnion := union(comm)
	s.comm = total(commUnion)
	for _, iv := range commUnion {
		s.exposed += uncovered(iv, compute)
	}
	// A gap ends where the next busy interval starts; that gap preceded a
	// collective when a communication activity starts there.
	merged := union(all)
	for i := 1; i < len(merged); i++ {
		if starts[merged[i].start] {
			s.idleBeforeComm += merged[i].start - merged[i-1].end
		}
	}
	for _, k := range byName {
		s.kernels = append(s.kernels, *k)
	}
	sort.Slice(s.kernels, func(i, j int) bool {
		if s.kernels[i].nanos != s.kernels[j].nanos {
			return s.kernels[i].nanos > s.kernels[j].nanos
		}
		return s.kernels[i].name < s.kernels[j].name
	})
	return s, true
}

// describeKernels names the largest communication activities.
func (s commSummary) describeKernels() string {
	const named = 4
	var parts []string
	for i, k := range s.kernels {
		if i == named {
			parts = append(parts, fmt.Sprintf("and %d more", len(s.kernels)-named))
			break
		}
		parts = append(parts, fmt.Sprintf("%s (%s, %d launches, %.3f ms, %.3f ms exposed)", cleanKernelName(k.name), k.kind, k.count, float64(k.nanos)/1e6, float64(k.exposed)/1e6))
	}
	return strings.Join(parts, ", ")
}

// peerWaitNote says, for a finding about device busy or idle time, how much
// of either belongs to communication. It is empty for a capture without
// communication.
func (s commSummary) peerWaitNote() string {
	if s.comm == 0 {
		return ""
	}
	note := fmt.Sprintf(" Of the device work, %.3f ms was communication, whose duration includes waiting for the slowest peer; compute ran %.3f ms.", float64(s.comm)/1e6, float64(s.compute)/1e6)
	if s.idleBeforeComm > 0 {
		note += fmt.Sprintf(" %.3f ms of the idle ended at a communication op: this rank waiting to enter a collective, which a single rank's capture cannot attribute to the host, the proxy or a peer. It is peer wait, not an unexplained stall; analyze all ranks together to name the straggler.", float64(s.idleBeforeComm)/1e6)
	}
	return note
}

// auditCommunication reports the communication a capture ran and how much
// of it compute did not hide.
//
// The finding is about overlap, not about the collective's speed. A
// collective that overlaps compute on another stream costs the step nothing
// however long it runs; one that runs alone costs all of it. Which part of an
// exposed collective was transfer and which was waiting for a peer cannot be
// read off one rank, and the finding says so rather than guessing.
func auditCommunication(cap *obsprofcore.Capture, report *Report) {
	streams, _ := timeline.Events(cap)
	s, ok := summarizeCommunication(streams)
	if !ok || s.span == 0 {
		return
	}
	exposedPct := float64(s.exposed) / float64(s.span) * 100
	hiddenPct := 0.0
	if s.comm > 0 {
		hiddenPct = float64(s.comm-s.exposed) / float64(s.comm) * 100
	}
	severity := SeverityCost
	if exposedPct < 1 {
		severity = SeverityContext
	}
	report.Items = append(report.Items, Item{
		Rule:            "exposed-comm",
		Severity:        severity,
		Category:        CategoryCommunication,
		EvidenceLevel:   EvidenceObserved,
		DeviceTimeNanos: int64(s.exposed),
		ShareOfProfile:  exposedPct,
		magnitude:       fmt.Sprintf("%.1f%% of the span exposed, %.3f ms", exposedPct, float64(s.exposed)/1e6),
		Finding: fmt.Sprintf("Exposed communication: %.3f ms of %.3f ms communication ran with no compute on any stream (%.1f%% of the %.3f ms span; %.1f%% of communication was overlapped). Communication: %s.",
			float64(s.exposed)/1e6, float64(s.comm)/1e6, exposedPct, float64(s.span)/1e6, hiddenPct, s.describeKernels()),
		ActionableRecommendation: "Overlap the exposed collectives with independent compute: issue them on their own stream and split the producer so the next layer's work runs during the transfer, or fuse the collective into the producing kernel's epilogue (multimem/NVLS reductions on NVLink). A collective's duration on one rank includes waiting for the slowest peer, so before shortening the transfer, analyze every rank's capture together to see whether this rank is waiting on a straggler.",
		NextMeasurement:          "cudaprof advise on every rank's capture together: per-rank skew, the straggler, and exposed communication per rank",
	})
}
