package cudaprof

import (
	"encoding/json"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/timeline"
	"github.com/tmc/lib/nvidia/x/obs/internal/obsprofcore"
	"sort"
	// Identity is an explicitly observed operation and launch configuration.
	// Layer remains optional, but an absent layer does not match a supplied layer.
	// SharedMemory remains optional with the same rule. Raw symbols are retained
	// on Launch and are never normalized to discard template parameters.
)

type ShapeIdentity struct {
	RequestPair     *int    `json:"request_pair,omitempty"`
	Role            string  `json:"role,omitempty"`
	Boundary        string  `json:"boundary,omitempty"`
	Phase           string  `json:"phase"`
	Token           int     `json:"token"`
	Layer           *int    `json:"layer,omitempty"`
	Operation       string  `json:"operation"`
	DType           string  `json:"dtype"`
	CacheLength     int     `json:"cache_length"`
	Grid            [3]int  `json:"grid"`
	Block           [3]int  `json:"block"`
	SharedMemory    *uint32 `json:"shared_memory,omitempty"`
	Lookahead       *bool   `json:"lookahead,omitempty"`
	Materialization *bool   `json:"materialization,omitempty"`
}

// Launch retains one kernel's capture-local identity and qualification evidence.
// Missing lists unavailable required fields. No inferred field qualifies work.
type ShapeLaunch struct {
	Activity       int                   `json:"activity"`
	Journal        string                `json:"journal"`
	RawSymbol      string                `json:"raw_symbol"`
	Start          int64                 `json:"start_ns"`
	Duration       int64                 `json:"duration_ns"`
	Identity       *ShapeIdentity        `json:"identity,omitempty"`
	Metadata       *obsprofcore.Metadata `json:"metadata,omitempty"`
	APIStatus      string                `json:"api_status"`
	MetadataStatus string                `json:"metadata_status"`
	Missing        []string              `json:"unavailable,omitempty"`
	Reason         string                `json:"reason,omitempty"`
	Grid           [3]int                `json:"grid"`
	Block          [3]int                `json:"block"`
}

// Distribution summarizes retained launch durations, not independent run samples.
type ShapeDistribution struct {
	Count  int   `json:"count"`
	Min    int64 `json:"min_ns"`
	Median int64 `json:"median_ns"`
	Max    int64 `json:"max_ns"`
	Sum    int64 `json:"sum_ns"`
}

// Group contains matched work and its launch-duration distributions.
//
// An identity seen once in each capture matches one to one, whatever the
// two raw symbols. An identity repeated within one annotated range, as
// when one library call launches the same kernel several times, matches
// as a multiset: Multiset is set, and both captures must launch it equally
// often and with the same raw symbols equally often. Launches are never
// paired by occurrence order; a group compares duration distributions.
// Repeats whose raw symbols differ between the captures stay unmatched as
// an ambiguous repeated identity, since nothing then says which launches
// correspond.
type Group struct {
	Identity        ShapeIdentity     `json:"identity"`
	Multiset        bool              `json:"multiset,omitempty"`
	Base            []ShapeLaunch     `json:"base"`
	Target          []ShapeLaunch     `json:"target"`
	BaseDurations   ShapeDistribution `json:"base_durations"`
	TargetDurations ShapeDistribution `json:"target_durations"`
}

// Report is a shape qualification receipt, separate from capture completeness
// and iteration stationarity. Pass requires nonempty matched work, no unsupported graph replay, and no
// unmatched kernels. Even a pass does not establish causal speedup.
//
// An unmatched kernel is a shape difference, when its identity has no
// equivalent or a different count in the other capture, or is unmatched
// for want of evidence: required evidence unavailable, or an ambiguous
// repeated identity. Unevaluable reports a comparison that failed only for
// want of evidence, and identically in both captures: every unmatched
// kernel is unmatched for want of evidence, both captures leave the same
// such kernels (by reason, raw symbol, geometry, identity and missing
// fields), and nothing else failed but the absence of matched work. Such a
// comparison neither passes nor finds a difference. Unmatched counts each
// capture's unmatched kernels by reason.
type ShapeReport struct {
	RequestPairs    []RequestPair     `json:"request_pairs,omitempty"`
	WorkScope       string            `json:"work_scope"`
	Diagnostics     []string          `json:"diagnostics,omitempty"`
	Version         int               `json:"version"`
	Pass            bool              `json:"pass"`
	Failures        []string          `json:"failures,omitempty"`
	Sources         map[string]string `json:"field_sources"`
	Groups          []Group           `json:"matched"`
	BaseUnmatched   []ShapeLaunch     `json:"base_unmatched"`
	TargetUnmatched []ShapeLaunch     `json:"target_unmatched"`
	Unmatched       map[string][2]int `json:"unmatched_by_reason,omitempty"`
	Unevaluable     bool              `json:"unevaluable,omitempty"`
}

// Reasons a kernel stays unmatched. The first two are for want of
// evidence; the last two are shape differences.
const (
	ReasonUnavailable = "required evidence unavailable"
	ReasonAmbiguous   = "ambiguous repeated identity"
	ReasonNoIdentity  = "no equivalent observed identity"
	ReasonCounts      = "launch counts differ"
)

// Failures that can accompany an unevaluable comparison.
const (
	failureNoMatch   = "no matched identities"
	failureUnmatched = "unmatched kernels remain"
)

// Compare joins two decoded captures by observed application and launch fields.
// domain selects the submission correlation, driver, runtime or launch (see
// timeline.Correlations). Missing metadata,
// ambiguous correlation, invalid durations, and unread geometry never match.
// The caller must retain independent completeness and stationarity receipts.
func CompareShapes(base, target timeline.Records, domain string) ShapeReport {
	return CompareScoped(base, target, domain, nil)
}

// RequestPair explicitly declares equivalent requests across two captures.
// Journals and processes bind each capture-local ID; Role must agree in both.
// This declaration does not prove equal work, outputs or capture completeness.
type RequestPair struct {
	BaseJournal   string `json:"base_journal"`
	BaseProcess   uint32 `json:"base_process"`
	BaseID        string `json:"base_id"`
	TargetJournal string `json:"target_journal"`
	TargetProcess uint32 `json:"target_process"`
	TargetID      string `json:"target_id"`
	Role          string `json:"role"`
}

type requestKey struct {
	journal  string
	process  uint32
	id, role string
}

// CompareScoped compares shapes with explicitly paired v2 request identities.
// Cumulative execution counts are retained as separate work-scope diagnostics,
// not shape identity. A shape pass never qualifies an equal-work comparison.
func CompareScoped(base, target timeline.Records, domain string, pairs []RequestPair) ShapeReport {
	r := ShapeReport{Version: 1, RequestPairs: append([]RequestPair(nil), pairs...), WorkScope: "unavailable: legacy metadata or successful execution counters missing", Sources: map[string]string{
		"phase": "observed NVTX application marker", "token": "observed NVTX application marker", "layer": "observed when supplied; otherwise unavailable", "operation": "observed NVTX application marker", "dtype": "observed NVTX application marker", "cache_length": "observed NVTX application marker", "grid": "observed CUPTI activity", "block": "observed CUPTI activity", "raw_symbol": "observed CUPTI activity; templates preserved", "shared_memory": "observed when supplied; otherwise unavailable", "lookahead": "observed when supplied; otherwise unavailable", "materialization": "observed when supplied; otherwise unavailable",
	}, Groups: []Group{}, BaseUnmatched: []ShapeLaunch{}, TargetUnmatched: []ShapeLaunch{}}
	bm, tm := map[requestKey]int{}, map[requestKey]int{}
	for i, p := range pairs {
		bk, tk := requestKey{p.BaseJournal, p.BaseProcess, p.BaseID, p.Role}, requestKey{p.TargetJournal, p.TargetProcess, p.TargetID, p.Role}
		_, bd := bm[bk]
		_, td := tm[tk]
		if p.BaseJournal == "" || p.TargetJournal == "" || p.BaseProcess == 0 || p.TargetProcess == 0 || p.BaseID == "" || p.TargetID == "" || (p.Role != "warmup" && p.Role != "measured" && p.Role != "control") || bd || td {
			r.Failures = append(r.Failures, "invalid or duplicate request mapping")
			return r
		}
		bm[bk], tm[tk] = i, i
	}
	b, bu, bscope := collect(base, domain, bm)
	t, tu, tscope := collect(target, domain, tm)
	workKnown, workMismatch := len(pairs) > 0, false
	for i := range pairs {
		if !bscope[i] || !tscope[i] {
			r.Failures = append(r.Failures, "declared request mapping lacks observed qualifying work in both arms")
			workKnown = false
		}
	}
	r.BaseUnmatched, r.TargetUnmatched = bu, tu
	keys := make(map[string]bool)
	for k := range b {
		keys[k] = true
	}
	for k := range t {
		keys[k] = true
	}
	var sorted []string
	for k := range keys {
		sorted = append(sorted, k)
	}
	sort.Strings(sorted)
	for _, k := range sorted {
		bs, ts := b[k], t[k]
		reason := ""
		switch {
		case len(bs) == 0 || len(ts) == 0:
			reason = ReasonNoIdentity
		case len(bs) != len(ts):
			reason = ReasonCounts
		case len(bs) != 1 && !sameSymbols(bs, ts):
			reason = ReasonAmbiguous
		}
		if reason != "" {
			for _, l := range bs {
				l.Reason = reason
				r.BaseUnmatched = append(r.BaseUnmatched, l)
			}
			for _, l := range ts {
				l.Reason = reason
				r.TargetUnmatched = append(r.TargetUnmatched, l)
			}
			continue
		}
		mb, mt := bs[0].Metadata, ts[0].Metadata
		if mb == nil || mt == nil || mb.Executions == nil || mt.Executions == nil || mb.ExecutionUnit != "logical_forward" || mt.ExecutionUnit != "logical_forward" {
			workKnown = false
		} else if *mb.Executions != *mt.Executions {
			workMismatch = true
			r.Diagnostics = append(r.Diagnostics, "successful logical-forward counts differ for otherwise matched shape; prefill and delivery scheduling may differ")
		}
		r.Groups = append(r.Groups, Group{Identity: *bs[0].Identity, Multiset: len(bs) != 1, Base: bs, Target: ts, BaseDurations: distribution(bs), TargetDurations: distribution(ts)})
	}
	sort.Slice(r.BaseUnmatched, func(i, j int) bool { return r.BaseUnmatched[i].Activity < r.BaseUnmatched[j].Activity })
	sort.Slice(r.TargetUnmatched, func(i, j int) bool { return r.TargetUnmatched[i].Activity < r.TargetUnmatched[j].Activity })
	if len(r.Groups) == 0 {
		r.Failures = append(r.Failures, failureNoMatch)
	}
	if len(r.BaseUnmatched) != 0 || len(r.TargetUnmatched) != 0 {
		r.Failures = append(r.Failures, failureUnmatched)
	}
	if base.UnpairedMarkers != 0 || target.UnpairedMarkers != 0 {
		r.Failures = append(r.Failures, "unpaired NVTX marker halves")
	}
	if unsupportedGraphs(base) || unsupportedGraphs(target) {
		r.Failures = append(r.Failures, "graph replay has no qualified kernel identity")
	}
	if workKnown && len(r.Groups) > 0 && len(r.BaseUnmatched) == 0 && len(r.TargetUnmatched) == 0 {
		r.WorkScope = "observed cumulative successful logical-forward counts agree at matched scopes; execution-delta and completeness gates remain independent"
	}
	if workMismatch {
		r.WorkScope = "mismatch: cumulative successful logical-forward counts differ; shapes alone do not establish equal work"
	}
	r.Pass = len(r.Failures) == 0 && !unsupportedGraphs(base) && !unsupportedGraphs(target) && len(r.Groups) > 0 && len(r.BaseUnmatched) == 0 && len(r.TargetUnmatched) == 0 && base.UnpairedMarkers == 0 && target.UnpairedMarkers == 0
	r.Unmatched = unmatchedByReason(r.BaseUnmatched, r.TargetUnmatched)
	r.Unevaluable = !r.Pass && unevaluable(r)
	return r
}

// sameSymbols reports whether two captures launched each raw symbol
// equally often.
func sameSymbols(a, b []ShapeLaunch) bool {
	n := make(map[string]int)
	for _, l := range a {
		n[l.RawSymbol]++
	}
	for _, l := range b {
		n[l.RawSymbol]--
	}
	for _, v := range n {
		if v != 0 {
			return false
		}
	}
	return true
}

func unmatchedByReason(base, target []ShapeLaunch) map[string][2]int {
	if len(base)+len(target) == 0 {
		return nil
	}
	m := make(map[string][2]int)
	for i, side := range [][]ShapeLaunch{base, target} {
		for _, l := range side {
			v := m[l.Reason]
			v[i]++
			m[l.Reason] = v
		}
	}
	return m
}

// unevaluable reports whether r failed only for want of evidence, the same
// in both captures; see Report. Equal sets are enough: a kernel unmatched as
// a shape difference has an identity whose count differs between the
// captures, so the sets cannot be equal while one remains.
func unevaluable(r ShapeReport) bool {
	for _, f := range r.Failures {
		if f != failureNoMatch && f != failureUnmatched {
			return false
		}
	}
	if len(r.BaseUnmatched)+len(r.TargetUnmatched) == 0 {
		return false
	}
	n := make(map[string]int)
	for i, side := range [][]ShapeLaunch{r.BaseUnmatched, r.TargetUnmatched} {
		for _, l := range side {
			k := unmatchedKey(l)
			if i == 0 {
				n[k]++
			} else {
				n[k]--
			}
		}
	}
	for _, v := range n {
		if v != 0 {
			return false
		}
	}
	return true
}

// unmatchedKey is what an unmatched kernel is compared by across captures:
// its reason, raw symbol, geometry, missing fields, link states and
// identity where it has one. An ambiguous repeated identity is unmatched
// because its raw symbols differ between the captures, so for it the
// symbol is left out: the identity, and its count, agree.
func unmatchedKey(l ShapeLaunch) string {
	missing := append([]string(nil), l.Missing...)
	sort.Strings(missing)
	if l.Reason == ReasonAmbiguous {
		l.RawSymbol = ""
	}
	k := struct {
		Reason   string         `json:"r"`
		Symbol   string         `json:"s"`
		Grid     [3]int         `json:"g"`
		Block    [3]int         `json:"b"`
		Missing  []string       `json:"m"`
		Identity *ShapeIdentity `json:"i"`
		Links    [2]string      `json:"l"`
	}{l.Reason, l.RawSymbol, l.Grid, l.Block, missing, l.Identity, [2]string{l.APIStatus, l.MetadataStatus}}
	data, _ := json.Marshal(k) // no unsupported JSON types
	return string(data)
}

// Annotated returns the number of kernels in records whose submission
// carries NVTX application metadata, the evidence Compare matches on. A
// workload with none, in either capture, gives Compare nothing to match:
// its failure then says the comparison does not apply to the workload,
// not that two shapes differ.
func Annotated(records timeline.Records, domain string) int {
	n := 0
	links := timeline.Correlations(records, domain)
	for i, a := range records.Activities {
		if a.Subtype != "" && a.Subtype != "kernel" {
			continue
		}
		if links[i].MetadataStatus == "matched" && links[i].Metadata != nil {
			n++
		}
	}
	return n
}

func collect(records timeline.Records, domain string, mappings map[requestKey]int) (map[string][]ShapeLaunch, []ShapeLaunch, map[int]bool) {
	groups := make(map[string][]ShapeLaunch)
	seen := map[int]bool{}
	unmatched := []ShapeLaunch{}
	links := timeline.Correlations(records, domain)
	for i, a := range records.Activities {
		if a.Subtype != "" && a.Subtype != "kernel" {
			continue
		}
		link := links[i]
		l := ShapeLaunch{Activity: i, Journal: a.Journal, RawSymbol: a.Name, Start: a.Start, Duration: a.End - a.Start, APIStatus: link.APIStatus, MetadataStatus: link.MetadataStatus, Metadata: link.Metadata, Grid: a.Grid, Block: a.Block}
		m := link.Metadata
		var process uint32
		if link.Call >= 0 && link.Call < len(records.Calls) {
			process = records.Calls[link.Call].Process
		}
		if link.APIStatus != "matched" {
			l.Missing = append(l.Missing, "submission correlation")
		}
		if link.MetadataStatus != "matched" || m == nil {
			l.Missing = append(l.Missing, "application metadata")
		}
		if m == nil {
			l.Missing = append(l.Missing, "phase", "token", "operation", "dtype", "cache_length")
		}
		if m != nil {
			if m.Version == 2 {
				if _, ok := mappings[requestKey{a.Journal, process, m.RequestID, m.Role}]; !ok {
					l.Missing = append(l.Missing, "explicit request equivalence mapping")
				}
			}
			if m.Version == 2 && m.Boundary == "" {
				l.Missing = append(l.Missing, "explicit endpoint boundary")
			}
			if m.Token == nil {
				l.Missing = append(l.Missing, "token")
			}
			if m.Operation == "" {
				l.Missing = append(l.Missing, "operation")
			}
			if m.DType == nil {
				l.Missing = append(l.Missing, "dtype")
			}
			if m.CacheLength == nil {
				l.Missing = append(l.Missing, "cache_length")
			}
		}
		for _, n := range a.Grid {
			if n <= 0 {
				l.Missing = append(l.Missing, "grid")
				break
			}
		}
		for _, n := range a.Block {
			if n <= 0 {
				l.Missing = append(l.Missing, "block")
				break
			}
		}
		if a.End <= a.Start || l.Duration <= 0 {
			l.Missing = append(l.Missing, "valid duration")
		}
		if len(l.Missing) != 0 {
			l.Reason = ReasonUnavailable
			unmatched = append(unmatched, l)
			continue
		}
		var pair *int
		if m.Version == 2 {
			v := mappings[requestKey{a.Journal, process, m.RequestID, m.Role}]
			pair = &v
			seen[v] = true
		}
		id := ShapeIdentity{RequestPair: pair, Role: m.Role, Boundary: m.Boundary, Phase: m.Phase, Token: *m.Token, Layer: m.Layer, Operation: m.Operation, DType: *m.DType, CacheLength: *m.CacheLength, Grid: a.Grid, Block: a.Block, SharedMemory: a.SharedMemory, Lookahead: m.Lookahead, Materialization: m.Materialization}
		l.Identity = &id
		data, _ := json.Marshal(id) // Identity contains no unsupported JSON types.
		k := string(data)
		groups[k] = append(groups[k], l)
	}
	return groups, unmatched, seen
}

func distribution(launches []ShapeLaunch) ShapeDistribution {
	d := ShapeDistribution{Count: len(launches)}
	if len(launches) == 0 {
		return d
	}
	values := make([]int64, len(launches))
	for i, l := range launches {
		values[i] = l.Duration
		d.Sum += l.Duration
	}
	sort.Slice(values, func(i, j int) bool { return values[i] < values[j] })
	d.Min, d.Max = values[0], values[len(values)-1]
	d.Median = values[len(values)/2]
	return d
}

func unsupportedGraphs(records timeline.Records) bool {
	// A global graph-node count does not prove every envelope is resolved.
	return len(records.Graphs) != 0
}
