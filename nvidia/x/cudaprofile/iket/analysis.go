package iket

import (
	"bufio"
	"cmp"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"slices"
	"strconv"
	"strings"
)

// DAGScope controls how [DAG.CheckTraceScoped] groups and pairs source and
// target region occurrences across warps and thread blocks.
type DAGScope string

const (
	ScopeWarp  DAGScope = "warp"  // same (CTAID, WarpID)
	ScopeBlock DAGScope = "block" // same CTAID across any warp
	ScopeGrid  DAGScope = "grid"  // across all blocks and warps in the launch
)

// PayloadType classifies the scalar payload attached to a [Range] or
// [Marker], matching the CUTLASS PayloadType enum (values 0, 1..7, 9..15;
// value 8 is unused in CUTLASS).
type PayloadType int

const (
	PayloadNone   PayloadType = 0
	PayloadI8     PayloadType = 1
	PayloadUI8    PayloadType = 2
	PayloadI16    PayloadType = 3
	PayloadUI16   PayloadType = 4
	PayloadI32    PayloadType = 5
	PayloadUI32   PayloadType = 6
	PayloadI64    PayloadType = 7
	PayloadCycles PayloadType = 8
	PayloadFP4    PayloadType = 9
	PayloadFP8    PayloadType = 10
	PayloadFP16   PayloadType = 11
	PayloadBF16   PayloadType = 12
	PayloadFP32   PayloadType = 13
	PayloadFP64   PayloadType = 14
	PayloadPTR    PayloadType = 15

	// Aliases for pointer, integer, and floating-point payload types.
	PayloadPointer       PayloadType = PayloadPTR
	PayloadInt64         PayloadType = PayloadI64
	PayloadUint64        PayloadType = PayloadUI32
	PayloadFloat64       PayloadType = PayloadFP64
	IKET_PAYLOAD_CYCLES  PayloadType = PayloadCycles
)

// Payload is a JSON-number-backed payload value carried on a [Range]
// or [Marker]. Its zero value ("") indicates no payload and is omitted by
// encoding/json under ",omitempty", whereas "0" is emitted as the JSON number 0.
type Payload string

// Int64Payload formats a signed 64-bit integer as a [Payload].
func Int64Payload(v int64) Payload {
	return Payload(strconv.FormatInt(v, 10))
}

// Uint64Payload formats an unsigned 64-bit integer as a [Payload].
func Uint64Payload(v uint64) Payload {
	return Payload(strconv.FormatUint(v, 10))
}

// Float64Payload formats a finite 64-bit floating-point number as a
// [Payload]. Non-finite values (NaN or Inf) return the empty payload.
func Float64Payload(v float64) Payload {
	if math.IsNaN(v) || math.IsInf(v, 0) {
		return ""
	}
	return Payload(strconv.FormatFloat(v, 'g', -1, 64))
}

// Int parses p as a signed 64-bit integer.
func (p Payload) Int() (int64, error) {
	s := strings.TrimSpace(string(p))
	if s == "" {
		return 0, errors.New("iket: empty payload")
	}
	return strconv.ParseInt(s, 0, 64)
}

// Uint parses p as an unsigned 64-bit integer (including "0x..." hex strings).
func (p Payload) Uint() (uint64, error) {
	s := strings.TrimSpace(string(p))
	if s == "" {
		return 0, errors.New("iket: empty payload")
	}
	if i, err := strconv.ParseInt(s, 0, 64); err == nil && i >= 0 {
		return uint64(i), nil
	}
	return strconv.ParseUint(s, 0, 64)
}

// Float parses p as a 64-bit floating-point number. If p is an integer literal
// encoding a raw IEEE-754 binary32 or binary64 bit pattern (as emitted by
// CUTLASS run-iket in JSON trace files), Float decodes the IEEE-754 bits.
func (p Payload) Float() (float64, error) {
	s := strings.TrimSpace(string(p))
	if s == "" {
		return 0, errors.New("iket: empty payload")
	}
	if !strings.ContainsAny(s, ".eE") {
		if u, err := strconv.ParseUint(s, 10, 64); err == nil {
			if u >= 0x0010000000000000 {
				f := math.Float64frombits(u)
				if math.IsNaN(f) || math.IsInf(f, 0) {
					return 0, fmt.Errorf("iket: non-finite float payload %q", s)
				}
				return f, nil
			}
			if u >= 0x00800000 && u <= math.MaxUint32 {
				f := float64(math.Float32frombits(uint32(u)))
				if math.IsNaN(f) || math.IsInf(f, 0) {
					return 0, fmt.Errorf("iket: non-finite float payload %q", s)
				}
				return f, nil
			}
		}
	}
	f, err := strconv.ParseFloat(s, 64)
	if err != nil {
		return 0, err
	}
	if math.IsNaN(f) || math.IsInf(f, 0) {
		return 0, fmt.Errorf("iket: non-finite float payload %q", s)
	}
	return f, nil
}

// FloatForType parses p as a 64-bit floating-point number according to typ,
// supporting both JSON float literals (e.g. 3.5) and CUTLASS run-iket's raw
// IEEE-754 integer bit patterns for FP32 (e.g. 1080033280 -> 3.5) and FP64
// (e.g. 4618722892845154304 -> 6.25).
func (p Payload) FloatForType(typ PayloadType) (float64, error) {
	s := strings.TrimSpace(string(p))
	if s == "" {
		return 0, errors.New("iket: empty payload")
	}
	if !strings.ContainsAny(s, ".eE") {
		if u, err := strconv.ParseUint(s, 10, 64); err == nil {
			switch typ {
			case PayloadFP32:
				if u == 0 {
					return 0, nil
				}
				if u >= 0x00800000 && u <= math.MaxUint32 {
					f := float64(math.Float32frombits(uint32(u)))
					if math.IsNaN(f) || math.IsInf(f, 0) {
						return 0, fmt.Errorf("iket: non-finite float32 payload %q", s)
					}
					return f, nil
				}
			case PayloadFP64:
				if u == 0 {
					return 0, nil
				}
				if u >= 0x0010000000000000 {
					f := math.Float64frombits(u)
					if math.IsNaN(f) || math.IsInf(f, 0) {
						return 0, fmt.Errorf("iket: non-finite float64 payload %q", s)
					}
					return f, nil
				}
			}
		}
	}
	return p.Float()
}

// String returns the raw textual representation of p.
func (p Payload) String() string {
	return string(p)
}

// IsZero reports whether p is empty (unset).
func (p Payload) IsZero() bool {
	return strings.TrimSpace(string(p)) == ""
}

// MarshalJSON encodes p as a raw JSON number literal (or a JSON string if p
// begins with "0x"/"0X").
func (p Payload) MarshalJSON() ([]byte, error) {
	s := strings.TrimSpace(string(p))
	if s == "" {
		return []byte("null"), nil
	}
	if strings.HasPrefix(s, "0x") || strings.HasPrefix(s, "0X") {
		return json.Marshal(s)
	}
	if f, err := strconv.ParseFloat(s, 64); err == nil && !math.IsNaN(f) && !math.IsInf(f, 0) {
		return []byte(s), nil
	}
	if _, err := strconv.ParseInt(s, 10, 64); err == nil {
		return []byte(s), nil
	}
	if _, err := strconv.ParseUint(s, 10, 64); err == nil {
		return []byte(s), nil
	}
	return nil, fmt.Errorf("iket: invalid payload %q", string(p))
}

// UnmarshalJSON decodes a JSON number or hex string literal into p.
func (p *Payload) UnmarshalJSON(data []byte) error {
	s := strings.TrimSpace(string(data))
	if s == "" || s == "null" {
		*p = ""
		return nil
	}
	if len(s) >= 2 && s[0] == '"' && s[len(s)-1] == '"' {
		var str string
		if err := json.Unmarshal(data, &str); err != nil {
			return err
		}
		str = strings.TrimSpace(str)
		if str == "" {
			return errors.New("iket: empty string payload")
		}
		*p = Payload(str)
		return nil
	}
	if f, err := strconv.ParseFloat(s, 64); err == nil && !math.IsNaN(f) && !math.IsInf(f, 0) {
		*p = Payload(s)
		return nil
	}
	if _, err := strconv.ParseInt(s, 10, 64); err == nil {
		*p = Payload(s)
		return nil
	}
	if _, err := strconv.ParseUint(s, 10, 64); err == nil {
		*p = Payload(s)
		return nil
	}
	return fmt.Errorf("iket: invalid payload %s", s)
}

// Internal tracer event IDs stored in [InternalEvent.EventID].
const (
	InternalFlushStart = 1
	InternalFlushEnd   = 2
)

// DefaultGlobalTimerToleranceNs is the default ordering tolerance in
// nanoseconds for %globaltimer dependency checks, matching the 1,024 ns
// (2^10 ns) PTX %globaltimer tick resolution measured on NVIDIA L4 (sm_89,
// driver 580.178.04).
const DefaultGlobalTimerToleranceNs uint64 = 1024

// SummarizeGlobalTimerDeltas computes non-zero positive step deltas
// (samples[i] - samples[i-1] for samples[i] > samples[i-1]) from consecutive
// %globaltimer readings and returns their minimum, p50, p99, maximum, and
// delta histogram in nanoseconds.
func SummarizeGlobalTimerDeltas(samples []uint64) (minDelta, p50Delta, p99Delta, maxDelta uint64, hist map[uint64]int) {
	hist = make(map[uint64]int)
	if len(samples) < 2 {
		return 0, 0, 0, 0, hist
	}
	deltas := make([]uint64, 0, len(samples)-1)
	for i := 1; i < len(samples); i++ {
		if samples[i] > samples[i-1] {
			d := samples[i] - samples[i-1]
			deltas = append(deltas, d)
			hist[d]++
		}
	}
	if len(deltas) == 0 {
		return 0, 0, 0, 0, hist
	}
	slices.Sort(deltas)
	n := len(deltas)
	return deltas[0], deltas[n/2], deltas[(99*n)/100], deltas[n-1], hist
}

// RegionDiff summarizes the timing delta for one named region between a
// baseline and a candidate [Trace].
type RegionDiff struct {
	Name             string
	BaselineRanges   int
	CandidateRanges  int
	BaselineTotalNs  uint64
	CandidateTotalNs uint64
	DeltaTotalNs     int64
	BaselineP50Ns    uint64
	CandidateP50Ns   uint64
	DeltaP50Ns       int64
}

// DiffTraces computes per-region timing deltas between base and cand, sorted
// lexicographically by region name.
func DiffTraces(base, cand *Trace) ([]RegionDiff, error) {
	baseSums, err := base.SummarizeRegions()
	if err != nil {
		return nil, fmt.Errorf("iket: baseline trace: %w", err)
	}
	candSums, err := cand.SummarizeRegions()
	if err != nil {
		return nil, fmt.Errorf("iket: candidate trace: %w", err)
	}
	byBase := make(map[string]RegionSummary, len(baseSums))
	var names []string
	seen := make(map[string]bool, len(baseSums)+len(candSums))
	for _, s := range baseSums {
		byBase[s.Name] = s
		seen[s.Name] = true
		names = append(names, s.Name)
	}
	byCand := make(map[string]RegionSummary, len(candSums))
	for _, s := range candSums {
		byCand[s.Name] = s
		if !seen[s.Name] {
			seen[s.Name] = true
			names = append(names, s.Name)
		}
	}
	slices.Sort(names)
	diffs := make([]RegionDiff, 0, len(names))
	for _, name := range names {
		b := byBase[name]
		c := byCand[name]
		diffs = append(diffs, RegionDiff{
			Name:             name,
			BaselineRanges:   b.Ranges,
			CandidateRanges:  c.Ranges,
			BaselineTotalNs:  b.TotalDurNs,
			CandidateTotalNs: c.TotalDurNs,
			DeltaTotalNs:     int64(c.TotalDurNs) - int64(b.TotalDurNs),
			BaselineP50Ns:    b.P50DurNs,
			CandidateP50Ns:   c.P50DurNs,
			DeltaP50Ns:       int64(c.P50DurNs) - int64(b.P50DurNs),
		})
	}
	return diffs, nil
}

// DAGCheckOptions configures [DAG.CheckTraceWithOptions].
type DAGCheckOptions struct {
	// Scope selects warp, block (CTA), or grid grouping; empty defaults to ScopeWarp.
	Scope DAGScope
	// PairByPayload joins Source and Target ranges by matching non-zero
	// (PayloadType, PayloadVal) instead of k-th positional index when both
	// sides carry payloads.
	PairByPayload bool
	// ToleranceNs allows Target.StartTs + ToleranceNs >= Source.EndTs without
	// reporting an ordering violation (for example, to account for %globaltimer
	// update granularity). When 0, d.ToleranceNs is used.
	ToleranceNs uint64
}

// DefaultDAGCheckOptions returns [DAGCheckOptions] at [ScopeWarp] with
// ToleranceNs set to [DefaultGlobalTimerToleranceNs].
func DefaultDAGCheckOptions() DAGCheckOptions {
	return DAGCheckOptions{
		Scope:       ScopeWarp,
		ToleranceNs: DefaultGlobalTimerToleranceNs,
	}
}

// CheckTraceWithDefaultTolerance checks trace against the dependency edges of d
// at [ScopeWarp] using d.ToleranceNs when non-zero, otherwise
// trace.TimerResolutionNs when non-zero, falling back to
// [DefaultGlobalTimerToleranceNs].
func (d *DAG) CheckTraceWithDefaultTolerance(trace *Trace) ([]DAGEdgeSummary, []DAGViolation, error) {
	opts := DefaultDAGCheckOptions()
	if trace != nil && trace.TimerResolutionNs > 0 {
		opts.ToleranceNs = trace.TimerResolutionNs
	}
	if d != nil && d.ToleranceNs > 0 {
		opts.ToleranceNs = d.ToleranceNs
	}
	return d.CheckTraceWithOptions(trace, opts)
}

// CheckTraceScoped checks trace against the dependency edges of d at the
// requested scope ([ScopeWarp], [ScopeBlock], or [ScopeGrid]).
func (d *DAG) CheckTraceScoped(trace *Trace, scope DAGScope) ([]DAGEdgeSummary, []DAGViolation, error) {
	return d.CheckTraceWithOptions(trace, DAGCheckOptions{
		Scope:       scope,
		ToleranceNs: d.ToleranceNs,
	})
}

// CheckTraceWithOptions checks trace against the dependency edges of d using opts.
// It fails closed on ordering inversions ([ViolationOrdering]), source/target
// count mismatches under positional pairing ([ViolationCountMismatch]), and
// edges with zero matched pairs across the entire trace ([ViolationUnpairedEdge]).
func (d *DAG) CheckTraceWithOptions(trace *Trace, opts DAGCheckOptions) ([]DAGEdgeSummary, []DAGViolation, error) {
	scope := opts.Scope
	if scope == "" {
		scope = ScopeWarp
	}
	switch scope {
	case ScopeWarp, ScopeBlock, ScopeGrid:
	default:
		return nil, nil, fmt.Errorf("iket: unsupported DAG scope %q", scope)
	}
	if err := d.Validate(); err != nil {
		return nil, nil, err
	}
	if err := trace.Validate(); err != nil {
		return nil, nil, err
	}
	tolNs := opts.ToleranceNs
	if tolNs == 0 {
		tolNs = d.ToleranceNs
	}

	summaries := make([]DAGEdgeSummary, len(d.Edges))
	for i, e := range d.Edges {
		summaries[i] = DAGEdgeSummary{
			Source: e.Source,
			Target: e.Target,
			Label:  e.Label,
			Via:    e.Via,
		}
	}

	allLaunches := trace.orderedAllLaunches()

	type scopeKey struct {
		rank    int
		x, y, z int
		warp    int
	}
	compareKey := func(a, b scopeKey) int {
		if a.rank != b.rank {
			return cmp.Compare(a.rank, b.rank)
		}
		if a.z != b.z {
			return cmp.Compare(a.z, b.z)
		}
		if a.y != b.y {
			return cmp.Compare(a.y, b.y)
		}
		if a.x != b.x {
			return cmp.Compare(a.x, b.x)
		}
		return cmp.Compare(a.warp, b.warp)
	}
	sortRanges := func(rs []Range) {
		slices.SortFunc(rs, func(a, b Range) int {
			if a.StartTs != b.StartTs {
				return cmp.Compare(a.StartTs, b.StartTs)
			}
			if a.EndTs != b.EndTs {
				return cmp.Compare(a.EndTs, b.EndTs)
			}
			return cmp.Compare(a.PrimaryLocIdx(), b.PrimaryLocIdx())
		})
	}

	type payloadKey struct {
		typ PayloadType
		val Payload
	}

	var violations []DAGViolation
	for launchIdx, l := range allLaunches {
		byKeyAndName := make(map[scopeKey]map[string][]Range)
		var keys []scopeKey
		byCTAAndName := make(map[scopeKey]map[string][]Range)
		var ctaKeys []scopeKey
		byGridAndName := make(map[scopeKey]map[string][]Range)
		var gridKeys []scopeKey

		for _, r := range l.Ranges {
			loc := trace.LocationTable[r.PrimaryLocIdx()]
			bx, by, bz := loc.CTAID[0], loc.CTAID[1], loc.CTAID[2]
			var k scopeKey
			switch scope {
			case ScopeWarp:
				k = scopeKey{rank: loc.Rank, x: bx, y: by, z: bz, warp: loc.WarpID}
			case ScopeBlock:
				k = scopeKey{rank: loc.Rank, x: bx, y: by, z: bz}
			case ScopeGrid:
				k = scopeKey{rank: loc.Rank}
			}
			byName, ok := byKeyAndName[k]
			if !ok {
				byName = make(map[string][]Range)
				byKeyAndName[k] = byName
				keys = append(keys, k)
			}
			name := trace.StringTable[r.RangeNameIdx]
			byName[name] = append(byName[name], r)

			ck := scopeKey{rank: loc.Rank, x: bx, y: by, z: bz}
			cByName, ok := byCTAAndName[ck]
			if !ok {
				cByName = make(map[string][]Range)
				byCTAAndName[ck] = cByName
				ctaKeys = append(ctaKeys, ck)
			}
			cByName[name] = append(cByName[name], r)

			gk := scopeKey{rank: loc.Rank}
			gByName, ok := byGridAndName[gk]
			if !ok {
				gByName = make(map[string][]Range)
				byGridAndName[gk] = gByName
				gridKeys = append(gridKeys, gk)
			}
			gByName[name] = append(gByName[name], r)
		}
		slices.SortFunc(keys, compareKey)
		for _, k := range keys {
			byName := byKeyAndName[k]
			for name := range byName {
				sortRanges(byName[name])
			}
		}
		slices.SortFunc(ctaKeys, compareKey)
		for _, ck := range ctaKeys {
			cByName := byCTAAndName[ck]
			for name := range cByName {
				sortRanges(cByName[name])
			}
		}
		slices.SortFunc(gridKeys, compareKey)
		for _, gk := range gridKeys {
			gByName := byGridAndName[gk]
			for name := range gByName {
				sortRanges(gByName[name])
			}
		}

		for ei, edge := range d.Edges {
			sum := &summaries[ei]

			recordPair := func(src, dst Range) {
				gap := int64(dst.StartTs) - int64(src.EndTs)
				if sum.Count == 0 {
					sum.MinGapNs = gap
					sum.MaxGapNs = gap
				} else {
					sum.MinGapNs = min(sum.MinGapNs, gap)
					sum.MaxGapNs = max(sum.MaxGapNs, gap)
				}
				sum.Count++
				sum.TotalGapNs += gap
				if dst.StartTs+tolNs < src.EndTs {
					sum.Violations++
					_, dstVal := dst.EffectivePayload()
					violations = append(violations, DAGViolation{
						Kind:        ViolationOrdering,
						LaunchIndex: launchIdx,
						Location:    trace.LocationTable[dst.PrimaryLocIdx()],
						Source:      edge.Source,
						Target:      edge.Target,
						SourceEnd:   src.EndTs,
						TargetStart: dst.StartTs,
						PayloadVal:  dstVal,
					})
				}
			}

			pairByPayloadSlices := func(srcs, dsts []Range) {
				srcByPayload := make(map[payloadKey][]Range, len(srcs))
				var pkeys []payloadKey
				for _, s := range srcs {
					sType, sVal := s.EffectivePayload()
					if sType == PayloadNone || sVal.IsZero() {
						continue
					}
					pk := payloadKey{typ: sType, val: sVal}
					if _, exists := srcByPayload[pk]; !exists {
						pkeys = append(pkeys, pk)
					}
					srcByPayload[pk] = append(srcByPayload[pk], s)
				}
				dstByPayload := make(map[payloadKey][]Range, len(dsts))
				for _, dst := range dsts {
					dType, dVal := dst.EffectivePayload()
					if dType == PayloadNone || dVal.IsZero() {
						continue
					}
					pk := payloadKey{typ: dType, val: dVal}
					dstByPayload[pk] = append(dstByPayload[pk], dst)
				}
				for _, pk := range pkeys {
					psrcs := srcByPayload[pk]
					pdsts := dstByPayload[pk]
					n := min(len(psrcs), len(pdsts))
					for idx := 0; idx < n; idx++ {
						recordPair(psrcs[idx], pdsts[idx])
					}
				}
			}

			srcCTAs := 0
			dstCTAs := 0
			bothCTAs := 0
			hasSrcPayload := false
			hasDstPayload := false
			for _, ck := range ctaKeys {
				cByName := byCTAAndName[ck]
				cSrcs := cByName[edge.Source]
				cDsts := cByName[edge.Target]
				if len(cSrcs) > 0 {
					srcCTAs++
					for _, s := range cSrcs {
						if sType, sVal := s.EffectivePayload(); sType != PayloadNone && !sVal.IsZero() {
							hasSrcPayload = true
							break
						}
					}
				}
				if len(cDsts) > 0 {
					dstCTAs++
					for _, dst := range cDsts {
						if dType, dVal := dst.EffectivePayload(); dType != PayloadNone && !dVal.IsZero() {
							hasDstPayload = true
							break
						}
					}
				}
				if len(cSrcs) > 0 && len(cDsts) > 0 {
					bothCTAs++
				}
			}

			// When an edge's source and target live on disjoint CTAs across the
			// launch and carry payloads, evaluate the cross-CTA edge at ScopeGrid
			// paired by payload.
			if srcCTAs > 0 && dstCTAs > 0 && bothCTAs == 0 && hasSrcPayload && hasDstPayload {
				for _, gk := range gridKeys {
					gByName := byGridAndName[gk]
					pairByPayloadSlices(gByName[edge.Source], gByName[edge.Target])
				}
				continue
			}

			for _, k := range keys {
				byName := byKeyAndName[k]
				srcs := byName[edge.Source]
				dsts := byName[edge.Target]
				if len(srcs) == 0 && len(dsts) == 0 {
					continue
				}
				if len(srcs) == 0 || len(dsts) == 0 {
					if scope == ScopeBlock || scope == ScopeGrid {
						loc := Location{Rank: k.rank, CTAID: [3]int{k.x, k.y, k.z}, WarpID: k.warp}
						if len(dsts) > 0 {
							loc = trace.LocationTable[dsts[0].PrimaryLocIdx()]
						} else if len(srcs) > 0 {
							loc = trace.LocationTable[srcs[0].PrimaryLocIdx()]
						}
						sum.Violations++
						violations = append(violations, DAGViolation{
							Kind:        ViolationCountMismatch,
							LaunchIndex: launchIdx,
							Location:    loc,
							Source:      edge.Source,
							Target:      edge.Target,
							SourceCount: len(srcs),
							TargetCount: len(dsts),
						})
					}
					continue
				}

				usePayload := opts.PairByPayload
				if usePayload {
					hasPayload := false
					for _, s := range srcs {
						if sType, sVal := s.EffectivePayload(); sType != PayloadNone && !sVal.IsZero() {
							hasPayload = true
							break
						}
					}
					if !hasPayload {
						usePayload = false
					}
				}

				if usePayload {
					pairByPayloadSlices(srcs, dsts)
					continue
				}

				if len(srcs) != len(dsts) {
					sum.Violations++
					violations = append(violations, DAGViolation{
						Kind:        ViolationCountMismatch,
						LaunchIndex: launchIdx,
						Location:    trace.LocationTable[dsts[0].PrimaryLocIdx()],
						Source:      edge.Source,
						Target:      edge.Target,
						SourceCount: len(srcs),
						TargetCount: len(dsts),
					})
				}
				n := min(len(srcs), len(dsts))
				for idx := 0; idx < n; idx++ {
					recordPair(srcs[idx], dsts[idx])
				}
			}

			// At ScopeWarp, detect CTA-level partial dropout when at least one CTA
			// in the launch has both srcs and dsts for edge, and another CTA has
			// only a root source (in-degree 0) with no target or only a leaf target
			// (out-degree 0) with no source.
			if scope == ScopeWarp && bothCTAs > 0 {
				srcHasIncoming := false
				dstHasOutgoing := false
				for _, other := range d.Edges {
					if other.Target == edge.Source {
						srcHasIncoming = true
					}
					if other.Source == edge.Target {
						dstHasOutgoing = true
					}
				}
				for _, ck := range ctaKeys {
					cByName := byCTAAndName[ck]
					cSrcs := cByName[edge.Source]
					cDsts := cByName[edge.Target]
					if (len(cSrcs) > 0 && len(cDsts) == 0 && !srcHasIncoming) ||
						(len(cSrcs) == 0 && len(cDsts) > 0 && !dstHasOutgoing) {
						loc := Location{Rank: ck.rank, CTAID: [3]int{ck.x, ck.y, ck.z}}
						if len(cDsts) > 0 {
							loc = trace.LocationTable[cDsts[0].PrimaryLocIdx()]
						} else if len(cSrcs) > 0 {
							loc = trace.LocationTable[cSrcs[0].PrimaryLocIdx()]
						}
						sum.Violations++
						violations = append(violations, DAGViolation{
							Kind:        ViolationCountMismatch,
							LaunchIndex: launchIdx,
							Location:    loc,
							Source:      edge.Source,
							Target:      edge.Target,
							SourceCount: len(cSrcs),
							TargetCount: len(cDsts),
						})
					}
				}
			}
		}
	}

	for ei, edge := range d.Edges {
		if summaries[ei].Count == 0 {
			summaries[ei].Violations++
			violations = append(violations, DAGViolation{
				Kind:   ViolationUnpairedEdge,
				Source: edge.Source,
				Target: edge.Target,
			})
		}
	}
	return summaries, violations, nil
}

// A CriticalPathNode holds Critical Path Method (CPM) schedule bounds and
// slack for one region in a [DAG].
type CriticalPathNode struct {
	Region           string
	Count            int
	MeanDurNs        uint64
	TotalDurNs       uint64
	EarliestStartNs  uint64
	EarliestFinishNs uint64
	LatestStartNs    uint64
	LatestFinishNs   uint64
	SlackNs          uint64
	OnCriticalPath   bool
}

// A CriticalPathReport summarizes the critical path, makespan, and per-region
// slack of a [DAG] evaluated against a [Trace].
type CriticalPathReport struct {
	DAGName          string
	MakespanNs       uint64
	BottleneckRegion string
	CriticalChain    []string
	Nodes            []CriticalPathNode
}

// CriticalPath performs a Critical Path Method (CPM) forward and backward
// schedule pass over d using region durations from trace.
func (d *DAG) CriticalPath(trace *Trace) (*CriticalPathReport, error) {
	if err := d.Validate(); err != nil {
		return nil, err
	}
	if err := trace.Validate(); err != nil {
		return nil, err
	}
	regSummaries, err := trace.SummarizeRegions()
	if err != nil {
		return nil, err
	}
	if _, _, err := d.CheckTraceScoped(trace, ScopeBlock); err != nil {
		return nil, err
	}

	byName := make(map[string]RegionSummary, len(regSummaries))
	for _, s := range regSummaries {
		byName[s.Name] = s
	}

	// Order regions by first appearance across d.Edges followed by any remaining
	// regions in d.Regions so CPM node ordering is deterministic and topological.
	var orderedRegions []string
	seenRegion := make(map[string]bool, len(d.Regions))
	for _, e := range d.Edges {
		if !seenRegion[e.Source] {
			seenRegion[e.Source] = true
			orderedRegions = append(orderedRegions, e.Source)
		}
		if !seenRegion[e.Target] {
			seenRegion[e.Target] = true
			orderedRegions = append(orderedRegions, e.Target)
		}
	}
	for _, r := range d.Regions {
		if !seenRegion[r] {
			seenRegion[r] = true
			orderedRegions = append(orderedRegions, r)
		}
	}

	n := len(orderedRegions)
	idxOf := make(map[string]int, n)
	for i, r := range orderedRegions {
		idxOf[r] = i
	}

	inDeg := make([]int, n)
	adj := make([][]int, n)
	rev := make([][]int, n)
	for _, e := range d.Edges {
		u := idxOf[e.Source]
		v := idxOf[e.Target]
		adj[u] = append(adj[u], v)
		rev[v] = append(rev[v], u)
		inDeg[v]++
	}

	var queue []int
	for i := 0; i < n; i++ {
		if inDeg[i] == 0 {
			queue = append(queue, i)
		}
	}
	topo := make([]int, 0, n)
	for len(queue) > 0 {
		u := queue[0]
		queue = queue[1:]
		topo = append(topo, u)
		for _, v := range adj[u] {
			inDeg[v]--
			if inDeg[v] == 0 {
				queue = append(queue, v)
			}
		}
	}
	if len(topo) != n {
		return nil, fmt.Errorf("iket: cycle detected in DAG %q", d.Name)
	}

	nodes := make([]CriticalPathNode, n)
	for i, name := range orderedRegions {
		s := byName[name]
		var mean uint64
		if s.Ranges > 0 {
			mean = s.TotalDurNs / uint64(s.Ranges)
		}
		nodes[i] = CriticalPathNode{
			Region:     name,
			Count:      s.Ranges,
			MeanDurNs:  mean,
			TotalDurNs: s.TotalDurNs,
		}
	}

	pred := make([]int, n)
	for i := range pred {
		pred[i] = -1
	}
	var makespan uint64
	makespanSink := -1
	for _, u := range topo {
		var es uint64
		bestP := -1
		for _, p := range rev[u] {
			ef := nodes[p].EarliestFinishNs
			if bestP == -1 || ef > es || (ef == es && nodes[p].TotalDurNs > nodes[bestP].TotalDurNs) {
				es = ef
				bestP = p
			}
		}
		pred[u] = bestP
		nodes[u].EarliestStartNs = es
		nodes[u].EarliestFinishNs = es + nodes[u].TotalDurNs
		if nodes[u].EarliestFinishNs > makespan || (makespanSink == -1 && nodes[u].TotalDurNs > 0) {
			makespan = nodes[u].EarliestFinishNs
			makespanSink = u
		}
	}

	for i := len(topo) - 1; i >= 0; i-- {
		u := topo[i]
		lf := makespan
		if len(adj[u]) > 0 {
			lf = math.MaxUint64
			for _, v := range adj[u] {
				lf = min(lf, nodes[v].LatestStartNs)
			}
		}
		nodes[u].LatestFinishNs = lf
		nodes[u].LatestStartNs = lf - nodes[u].TotalDurNs
		nodes[u].SlackNs = lf - nodes[u].EarliestFinishNs
		nodes[u].OnCriticalPath = nodes[u].SlackNs == 0 && nodes[u].TotalDurNs > 0
	}

	var chain []string
	if makespan > 0 && makespanSink != -1 {
		for cur := makespanSink; cur != -1; cur = pred[cur] {
			if nodes[cur].TotalDurNs > 0 {
				chain = append(chain, nodes[cur].Region)
			}
		}
		slices.Reverse(chain)
	}

	var bottleneck string
	var maxCritDur uint64
	for _, nd := range nodes {
		if nd.OnCriticalPath && (bottleneck == "" || nd.TotalDurNs > maxCritDur) {
			bottleneck = nd.Region
			maxCritDur = nd.TotalDurNs
		}
	}

	return &CriticalPathReport{
		DAGName:          d.Name,
		MakespanNs:       makespan,
		BottleneckRegion: bottleneck,
		CriticalChain:    chain,
		Nodes:            nodes,
	}, nil
}

func validatePayloadType(payloadType PayloadType) error {
	switch payloadType {
	case PayloadNone,
		PayloadI8, PayloadUI8,
		PayloadI16, PayloadUI16,
		PayloadI32, PayloadUI32,
		PayloadI64,
		PayloadFP4, PayloadFP8,
		PayloadFP16, PayloadBF16,
		PayloadFP32, PayloadFP64,
		PayloadPTR:
		return nil
	default:
		return fmt.Errorf("iket: invalid payload type %d", payloadType)
	}
}

func validatePayload(typ PayloadType, val Payload) error {
	if err := validatePayloadType(typ); err != nil {
		return err
	}
	if typ == PayloadNone {
		if !val.IsZero() {
			return errors.New("iket: non-zero payloadVal with PayloadNone")
		}
		return nil
	}
	if val.IsZero() {
		return fmt.Errorf("iket: missing payloadVal for payloadType %d", typ)
	}
	switch typ {
	case PayloadI8, PayloadI16, PayloadI32, PayloadI64:
		if _, err := val.Int(); err != nil {
			return fmt.Errorf("iket: invalid integer payload %q for payloadType %d: %w", val, typ, err)
		}
	case PayloadUI8, PayloadUI16, PayloadUI32, PayloadPTR:
		if _, err := val.Uint(); err != nil {
			return fmt.Errorf("iket: invalid unsigned/pointer payload %q for payloadType %d: %w", val, typ, err)
		}
	case PayloadFP4, PayloadFP8, PayloadFP16, PayloadBF16, PayloadFP32, PayloadFP64:
		if _, err := val.FloatForType(typ); err != nil {
			return fmt.Errorf("iket: invalid float payload %q for payloadType %d: %w", val, typ, err)
		}
	}
	return nil
}

func coercePayload(payloadType PayloadType, raw any) (Payload, error) {
	if payloadType == PayloadNone {
		return "", nil
	}
	switch v := raw.(type) {
	case Payload:
		return v, nil
	case string:
		return Payload(v), nil
	case int:
		return Int64Payload(int64(v)), nil
	case int8:
		return Int64Payload(int64(v)), nil
	case int16:
		return Int64Payload(int64(v)), nil
	case int32:
		return Int64Payload(int64(v)), nil
	case int64:
		return Int64Payload(v), nil
	case uint:
		return Uint64Payload(uint64(v)), nil
	case uint8:
		return Uint64Payload(uint64(v)), nil
	case uint16:
		return Uint64Payload(uint64(v)), nil
	case uint32:
		return Uint64Payload(uint64(v)), nil
	case uint64:
		return Uint64Payload(v), nil
	case float32:
		return Float64Payload(float64(v)), nil
	case float64:
		return Float64Payload(v), nil
	default:
		return "", fmt.Errorf("iket: unsupported payload value type %T", raw)
	}
}

// SetRangePayload sets the typed payload on Launches[launchIdx].Ranges[rangeIdx].
func (it *Trace) SetRangePayload(launchIdx, rangeIdx int, payloadType PayloadType, payloadVal any) error {
	if it == nil {
		return errors.New("iket: nil trace")
	}
	coerced, err := coercePayload(payloadType, payloadVal)
	if err != nil {
		return err
	}
	if err := validatePayload(payloadType, coerced); err != nil {
		return err
	}
	if launchIdx < 0 || launchIdx >= len(it.Launches) {
		return fmt.Errorf("iket: launchIdx %d out of range [0, %d)", launchIdx, len(it.Launches))
	}
	r := &it.Launches[launchIdx].Ranges
	if rangeIdx < 0 || rangeIdx >= len(*r) {
		return fmt.Errorf("iket: rangeIdx %d out of range [0, %d)", rangeIdx, len(*r))
	}
	(*r)[rangeIdx].PayloadType = payloadType
	(*r)[rangeIdx].PayloadVal = coerced
	return nil
}

// SetMarkerPayload sets the typed payload on Launches[launchIdx].Markers[markerIdx].
func (it *Trace) SetMarkerPayload(launchIdx, markerIdx int, payloadType PayloadType, payloadVal any) error {
	if it == nil {
		return errors.New("iket: nil trace")
	}
	coerced, err := coercePayload(payloadType, payloadVal)
	if err != nil {
		return err
	}
	if err := validatePayload(payloadType, coerced); err != nil {
		return err
	}
	if launchIdx < 0 || launchIdx >= len(it.Launches) {
		return fmt.Errorf("iket: launchIdx %d out of range [0, %d)", launchIdx, len(it.Launches))
	}
	m := &it.Launches[launchIdx].Markers
	if markerIdx < 0 || markerIdx >= len(*m) {
		return fmt.Errorf("iket: markerIdx %d out of range [0, %d)", markerIdx, len(*m))
	}
	(*m)[markerIdx].PayloadType = payloadType
	(*m)[markerIdx].PayloadVal = coerced
	return nil
}

// PromoteFlushRangesToInternalEvents removes all ranges whose region name
// matches flushRegionName from it.Launches (and it.GraphLaunches) and appends
// corresponding [InternalFlushStart] and [InternalFlushEnd] entries to
// the preceding/enclosing range's InternalEvents on the same warp.
func (it *Trace) PromoteFlushRangesToInternalEvents(flushRegionName string) (flushCount int, totalFlushNs uint64, err error) {
	if it == nil {
		return 0, 0, errors.New("iket: nil trace")
	}
	if err := validateName("flush region", flushRegionName); err != nil {
		return 0, 0, err
	}
	if err := it.Validate(); err != nil {
		return 0, 0, err
	}
	promote := func(l *Launch) {
		kept := make([]Range, 0, len(l.Ranges))
		var pending []struct {
			locIdx int
			start  uint64
			end    uint64
		}
		for _, r := range l.Ranges {
			if it.StringTable[r.RangeNameIdx] == flushRegionName {
				flushCount++
				totalFlushNs += r.EndTs - r.StartTs
				pending = append(pending, struct {
					locIdx int
					start  uint64
					end    uint64
				}{
					locIdx: r.PrimaryLocIdx(),
					start:  r.StartTs,
					end:    r.EndTs,
				})
				continue
			}
			r.RangeID = len(kept)
			kept = append(kept, r)
		}
		if len(kept) > 0 && len(pending) > 0 {
			for _, p := range pending {
				targetIdx := len(kept) - 1
				for i := len(kept) - 1; i >= 0; i-- {
					if kept[i].PrimaryLocIdx() == p.locIdx {
						targetIdx = i
						break
					}
				}
				kept[targetIdx].InternalEvents = append(kept[targetIdx].InternalEvents,
					InternalEvent{
						Timestamp: p.start,
						EventID:   InternalFlushStart,
					},
					InternalEvent{
						Timestamp: p.end,
						EventID:   InternalFlushEnd,
					},
				)
			}
		}
		l.Ranges = kept
	}
	for i := range it.Launches {
		promote(&it.Launches[i])
	}
	for k, gls := range it.GraphLaunches {
		for li := range gls {
			promote(&gls[li])
		}
		it.GraphLaunches[k] = gls
	}
	return flushCount, totalFlushNs, nil
}

func payloadTypeName(t PayloadType) string {
	switch t {
	case PayloadI8:
		return "i8"
	case PayloadUI8:
		return "ui8"
	case PayloadI16:
		return "i16"
	case PayloadUI16:
		return "ui16"
	case PayloadI32:
		return "i32"
	case PayloadUI32:
		return "ui32"
	case PayloadI64:
		return "i64"
	case PayloadFP4:
		return "fp4"
	case PayloadFP8:
		return "fp8"
	case PayloadFP16:
		return "fp16"
	case PayloadBF16:
		return "bf16"
	case PayloadFP32:
		return "fp32"
	case PayloadFP64:
		return "fp64"
	case PayloadPTR:
		return "pointer"
	default:
		return ""
	}
}

func formatPayloadArgs(payloadType PayloadType, payloadVal Payload) string {
	if payloadType == PayloadNone || payloadVal.IsZero() {
		return ""
	}
	tname := payloadTypeName(payloadType)
	switch payloadType {
	case PayloadI8, PayloadI16, PayloadI32, PayloadI64:
		v, err := payloadVal.Int()
		if err != nil {
			return ""
		}
		return fmt.Sprintf(`,"payload_type":%q,"payload":%d`, tname, v)
	case PayloadUI8, PayloadUI16, PayloadUI32:
		u, err := payloadVal.Uint()
		if err != nil {
			return ""
		}
		return fmt.Sprintf(`,"payload_type":%q,"payload":%d`, tname, u)
	case PayloadFP4, PayloadFP8, PayloadFP16, PayloadBF16, PayloadFP32, PayloadFP64:
		f, err := payloadVal.FloatForType(payloadType)
		if err != nil {
			return ""
		}
		return fmt.Sprintf(`,"payload_type":%q,"payload":%g`, tname, f)
	case PayloadPTR:
		if u, err := payloadVal.Uint(); err == nil {
			return fmt.Sprintf(`,"payload_type":"pointer","payload":"0x%x"`, u)
		}
		return fmt.Sprintf(`,"payload_type":"pointer","payload":%s`, quote(payloadVal.String()))
	default:
		return ""
	}
}

// WriteChromeTrace writes it as Chrome Trace Event JSON, preserving typed
// range and marker payloads in event args as well as internal flush events.
func (it *Trace) WriteChromeTrace(w io.Writer) error {
	if err := it.Validate(); err != nil {
		return err
	}
	allLaunches := it.orderedAllLaunches()

	var origin uint64
	hasEvents := false
	noteTs := func(ts uint64) {
		if !hasEvents || ts < origin {
			origin = ts
			hasEvents = true
		}
	}
	totalEvents := 0
	for _, l := range allLaunches {
		for _, r := range l.Ranges {
			noteTs(r.StartTs)
			totalEvents++
			for _, ie := range r.InternalEvents {
				noteTs(ie.Timestamp)
				totalEvents++
			}
		}
		for _, m := range l.Markers {
			noteTs(m.Timestamp)
			totalEvents++
		}
	}
	if !hasEvents {
		return ErrNoEvents
	}

	bw := bufio.NewWriter(w)
	fmt.Fprintf(bw, `{"displayTimeUnit":"ns","otherData":{"clock":"globaltimer","origin_ns":"%d","events":%d},"traceEvents":[`,
		origin, totalEvents)
	sep := "\n"
	emit := func(format string, args ...any) {
		bw.WriteString(sep)
		fmt.Fprintf(bw, format, args...)
		sep = ",\n"
	}

	for li, l := range allLaunches {
		emit(`{"ph":"M","name":"process_name","pid":%d,"args":{"name":%s}}`, li, quote(l.KernelName))
		gx := l.GridDimX
		gy := l.GridDimY
		blockOf := func(loc Location) uint32 {
			return uint32((loc.CTAID[2]*gy+loc.CTAID[1])*gx + loc.CTAID[0])
		}
		seenTid := make(map[int64]bool)
		emitThreadMeta := func(locIdx int) (uint32, uint16, int64) {
			loc := it.LocationTable[locIdx]
			blk := blockOf(loc)
			wp := uint16(loc.WarpID)
			t := tid(blk, wp)
			if !seenTid[t] {
				seenTid[t] = true
				emit(`{"ph":"M","name":"thread_name","pid":%d,"tid":%d,"args":{"name":"block %d warp %d"}}`, li, t, blk, wp)
			}
			return blk, wp, t
		}
		for _, r := range l.Ranges {
			blk, wp, t := emitThreadMeta(r.PrimaryLocIdx())
			name := quote(it.StringTable[r.RangeNameIdx])
			pType, pVal := r.EffectivePayload()
			pArgs := formatPayloadArgs(pType, pVal)
			emit(`{"ph":"X","name":%s,"pid":%d,"tid":%d,"ts":%s,"dur":%s,"args":{"block":%d,"warp":%d%s}}`,
				name, li, t, micros(r.StartTs-origin), micros(r.EndTs-r.StartTs), blk, wp, pArgs)
			for _, ie := range r.InternalEvents {
				evName := "internal_event"
				switch ie.EventID {
				case InternalFlushStart:
					evName = "smem_flush_start"
				case InternalFlushEnd:
					evName = "smem_flush_end"
				}
				ieArgs := formatPayloadArgs(ie.PayloadType, ie.PayloadVal)
				emit(`{"ph":"i","s":"t","name":%s,"pid":%d,"tid":%d,"ts":%s,"args":{"block":%d,"warp":%d,"event_id":%d%s}}`,
					quote(evName), li, t, micros(ie.Timestamp-origin), blk, wp, ie.EventID, ieArgs)
			}
		}
		for _, m := range l.Markers {
			blk, wp, t := emitThreadMeta(m.LocIdx)
			name := quote(it.StringTable[m.MarkerNameIdx])
			pArgs := formatPayloadArgs(m.PayloadType, m.PayloadVal)
			emit(`{"ph":"i","s":"t","name":%s,"pid":%d,"tid":%d,"ts":%s,"args":{"block":%d,"warp":%d%s}}`,
				name, li, t, micros(m.Timestamp-origin), blk, wp, pArgs)
		}
	}
	bw.WriteString("\n]}\n")
	return bw.Flush()
}

// WriteChromeTraceWithPayloads writes it as Chrome Trace Event JSON with
// typed range and marker payloads rendered in each event's args.
func (it *Trace) WriteChromeTraceWithPayloads(w io.Writer) error {
	return it.WriteChromeTrace(w)
}

func tid(block uint32, warp uint16) int64 { return int64(block)*32 + int64(warp) }

func micros(ns uint64) string {
	return fmt.Sprintf("%d.%03d", ns/1000, ns%1000)
}

func quote(s string) string {
	b, _ := json.Marshal(s)
	return string(b)
}
