package bwprobe

import (
	"bytes"
	"crypto/sha256"
	_ "embed"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"slices"
	"strconv"
	"strings"
)

//go:embed mix.cu
var mixSource string

// MixSource returns the CUDA source of bw_stream and bw_dep. It is apart
// from [Source] and [OwnedSource], so that their records keep naming the
// sources and binaries they measured.
func MixSource() string { return mixSource }

// MixSourceSHA256 returns the hex SHA-256 of [MixSource].
func MixSourceSHA256() string { return fmt.Sprintf("%x", sha256.Sum256([]byte(mixSource))) }

// Names of the kernels in [MixSource]. bw_stream takes (src, bstride,
// stride, cols, passes, ctl, lead_ns, window_ns, out, sink); bw_dep takes
// (ctl, lead_ns, window_ns, out, sink). Both are launched with [Threads]
// threads per block.
const (
	StreamKernel = "bw_stream"
	DepKernel    = "bw_dep"
)

// Work of the mix arms, beside [WorkOwned].
const (
	WorkStream = "stream" // bw_stream: read-only, each block over a slice it alone touches
	WorkDep    = "dep"    // bw_dep: one chain of dependent multiply-adds per lane, registers only
)

// Shape of the mix kernels' chunks.
const (
	StreamLoads    = 8   // 16-byte loads per lane per chunk
	StreamColBytes = 512 // bytes a warp reads at each load
	// DepChunkFMAs is what one chunk of bw_dep computes: 32 lanes of 64
	// steps of 16 dependent multiply-adds.
	DepChunkFMAs = 32 * 64 * 16
)

// MixVersion is the version of the encoded [Mix]. Decoding refuses any
// other version.
const MixVersion = 1

// Thresholds of the mix preregistration (testdata/mix-prereg.txt), used by
// [JudgeMix].
const (
	MixCachedMin  = 1.5   // S0: cached over once, at least
	MixWindowBand = 0.05  // S1: 400 ms over 20 ms within 1 plus or minus this
	MixOnceMax    = 1.10  // S1: 20 ms over once, at most
	MixFlatMax    = 1.10  // S2: most over least of the stream facts, at most
	MixAnchorBand = 0.025 // A1: owned alone over gb10-owned.json within 1 plus or minus this
	MixDepAABand  = 0.02  // F0: every process's dep A/A ratio within 1 plus or minus this
	MixPropBand   = 0.02  // F1: rate per SM over that at the fewest SMs within 1 plus or minus this
	MixOverlapMin = 0.99  // P: a pair's overlap median, at least
)

// MixSizes are the sizes of the mix arms.
type MixSizes struct {
	OwnedSlice  uint64 // chunks of each block's bw_owned slice
	StreamCols  uint64 // columns of each region of a block's bw_stream slice
	CachedCols  uint64 // the same in cached arms
	StrideBytes uint64 // bytes between a lane's bw_stream loads
	ShortNS     uint64
	LongNS      uint64
	OnceNS      uint64 // window of once arms, longer than any single pass
}

// MixName returns the name of a mix arm: its role, its window, and the
// work and SMs of each launch, as in "pair/20ms/owned8+dep40".
func MixName(role string, windowNS uint64, parts ...Part) string {
	s := make([]string, len(parts))
	for i, p := range parts {
		s[i] = p.Work + strconv.Itoa(p.SMs)
	}
	w := "once"
	if role != OwnedOnce {
		w = strconv.FormatUint(windowNS/1_000_000, 10) + "ms"
	}
	return role + "/" + w + "/" + strings.Join(s, "+")
}

// StreamBlockBytes returns the bytes from one block's bw_stream slice to
// the next for cols columns of 512 bytes and the given stride. A slice
// whose regions fill the stride takes StreamLoads strides of its own;
// a smaller one sits beside the other blocks' in each region.
func StreamBlockBytes(cols, stride uint64) uint64 {
	if cols*StreamColBytes >= stride {
		return StreamLoads * stride
	}
	return cols * StreamColBytes
}

// MixPlan returns the arms of the mix run on a device of units units of
// unit SMs:
//
//   - bw_stream alone on the first 1 to all units over the short and the
//     long window and once; cached on the first 1 and 2 units;
//   - bw_owned alone on the first 1 to all units over the short window;
//   - bw_dep alone on the first 1 to units-1 units over the short window;
//   - for k of 1 to half the units, bw_owned on the first k units beside
//     bw_dep on the rest, and bw_dep on the first k beside bw_owned on
//     the rest, over the short window;
//   - A/A arms: bw_stream alone on 2 units, bw_owned and bw_dep alone on
//     3 units, again.
func MixPlan(unit, units int, z MixSizes) ([]Arm, error) {
	if unit < 1 || units < 6 || z.OwnedSlice == 0 || z.StreamCols == 0 || z.CachedCols == 0 || z.StrideBytes == 0 ||
		z.ShortNS == 0 || z.LongNS <= z.ShortNS || z.OnceNS == 0 {
		return nil, fmt.Errorf("mix plan: %d units of %d SMs, sizes %+v", units, unit, z)
	}
	if z.StreamCols*StreamColBytes != z.StrideBytes || uint64(unit*units)*z.CachedCols*StreamColBytes > z.StrideBytes {
		return nil, fmt.Errorf("mix plan: stream regions of %d columns must fill the stride of %d bytes, and cached regions of %d columns on every SM fit in it", z.StreamCols, z.StrideBytes, z.CachedCols)
	}
	part := func(work string, k int) Part { return Part{Work: work, Restrict: ByGreen, SMs: k * unit, Units: k} }
	var arms []Arm
	add := func(role string, window uint64, parts ...Part) *Arm {
		kind := KindAlone
		if len(parts) == 2 {
			kind = KindPair
		}
		arms = append(arms, Arm{Name: MixName(role, window, parts...), Kind: kind, Parts: parts, WindowNS: window})
		return &arms[len(arms)-1]
	}
	stream := func(role string, k int, window, cols, passes uint64) {
		a := add(role, window, part(WorkStream, k))
		a.SliceChunks, a.Passes, a.StrideBytes = cols, passes, z.StrideBytes
	}
	for _, w := range []uint64{z.ShortNS, z.LongNS} {
		for k := 1; k <= units; k++ {
			stream(OwnedAlone, k, w, z.StreamCols, 0)
		}
	}
	for k := 1; k <= units; k++ {
		stream(OwnedOnce, k, z.OnceNS, z.StreamCols, 1)
	}
	for k := 1; k <= 2; k++ {
		stream(OwnedCached, k, z.ShortNS, z.CachedCols, 0)
	}
	for k := 1; k <= units; k++ {
		add(OwnedAlone, z.ShortNS, part(WorkOwned, k)).SliceChunks = z.OwnedSlice
	}
	for k := 1; k < units; k++ {
		add(OwnedAlone, z.ShortNS, part(WorkDep, k))
	}
	for k := 1; 2*k <= units; k++ {
		add(OwnedPair, z.ShortNS, part(WorkOwned, k), part(WorkDep, units-k)).SliceChunks = z.OwnedSlice
		add(OwnedPair, z.ShortNS, part(WorkDep, k), part(WorkOwned, units-k)).SliceChunks = z.OwnedSlice
	}
	stream(OwnedAA, 2, z.ShortNS, z.StreamCols, 0)
	add(OwnedAA, z.ShortNS, part(WorkOwned, 3)).SliceChunks = z.OwnedSlice
	add(OwnedAA, z.ShortNS, part(WorkDep, 3))
	return arms, nil
}

// A Mix is the record of the mix arms on one device.
type Mix struct {
	Version    int        `json:"version"`
	Scope      string     `json:"scope"` // always [Scope]
	Device     Device     `json:"device"`
	Conditions Conditions `json:"conditions"` // WindowNS is the short window
	Green      Green      `json:"green"`

	// Preregistered is the SHA-256 of the note, committed before the run,
	// that says what each arm predicts; PreregisteredAt names it.
	Preregistered   string `json:"preregistered_sha256"`
	PreregisteredAt string `json:"preregistered_at"`

	Method string    `json:"method"`
	Works  []MixWork `json:"works"`
	Rows   []MixRow  `json:"rows"`
	AA     []AA      `json:"aa"` // one per A/A arm, against the alone arm of the same launch

	// DepLoopMemory is the memory instructions in the inner loop of
	// bw_dep in the CUBIN the run used, or -1 if it was not read;
	// DepLoopCheck says how it was found.
	DepLoopMemory int    `json:"dep_loop_memory_instructions"`
	DepLoopCheck  string `json:"dep_loop_check"`

	// Verdicts are [JudgeMix] of the record against the owned record
	// PriorSHA256 names.
	PriorSHA256 string    `json:"prior_owned_sha256"`
	Verdicts    []Verdict `json:"verdicts"`

	// Supersedes lists the arms of the first record whose values this
	// record replaces; empty if it replaces none.
	Supersedes  []string `json:"supersedes"`
	NotMeasured []string `json:"not_measured"`
	Deviations  []string `json:"deviations"` // empty if there are none

	// Provenance names mix.cu and its CUBIN; OwnedSourceSHA256 and
	// OwnedCubinSHA256 name owned.cu and its CUBIN.
	Provenance        Provenance `json:"provenance"`
	OwnedSourceSHA256 string     `json:"owned_source_sha256"`
	OwnedCubinSHA256  string     `json:"owned_cubin_sha256"`
}

// A MixWork describes one kind of work of the mix arms.
type MixWork struct {
	Work     string `json:"work"`
	Kernel   string `json:"kernel"`
	RateUnit string `json:"rate_unit"`
	Method   string `json:"method"`
	// SliceBytes is what each block of an alone, once or pair launch
	// owns, read plus written, and CachedSliceBytes the same in a cached
	// launch; both zero for work that touches no memory.
	SliceBytes       int64 `json:"slice_bytes"`
	CachedSliceBytes int64 `json:"cached_slice_bytes"`
	StrideBytes      int64 `json:"stride_bytes,omitempty"` // stream: between a lane's loads
}

// A MixRow is one mix arm. For a pair, each part's OfAlone is its rate
// over the alone arm of the same work and SMs, per process.
type MixRow struct {
	Arm      string  `json:"arm"`
	Role     string  `json:"role"`
	WindowNS int64   `json:"window_ns"`
	Parts    []Side  `json:"parts"`
	N        int     `json:"n"`
	Overlap  *Spread `json:"overlap,omitempty"` // pairs only
	Discards int     `json:"discards"`
}

// A Verdict is one preregistered rule applied to a record.
type Verdict struct {
	Rule    string  `json:"rule"`
	Arm     string  `json:"arm"`
	Value   float64 `json:"value"`
	Verdict string  `json:"verdict"`
}

// ReduceMix turns the samples of mix arms into rows and A/A controls. A
// value is a median over processes of each process's mean over its
// counted samples.
func ReduceMix(samples []Sample) ([]MixRow, []AA) {
	pp, arms, names := byArm(samples)
	windows := make(map[string]uint64)
	for _, s := range samples {
		if _, ok := windows[s.Arm]; !ok {
			windows[s.Arm] = s.WindowNS
		}
	}
	var rows []MixRow
	var aa []AA
	for _, name := range names {
		p := pp[name]
		if len(p.rates) == 0 {
			continue
		}
		a := arms[name]
		role := strings.Split(name, "/")[0]
		row := MixRow{Arm: name, Role: role, WindowNS: int64(windows[name]), N: len(p.rates), Discards: p.discards}
		for i, part := range a.Parts {
			var v, of []float64
			alone := pp[MixName(OwnedAlone, windows[name], part)]
			for proc, r := range p.rates {
				v = append(v, r[i])
				if alone == nil || role != OwnedPair {
					continue
				}
				if d, ok := alone.rates[proc]; ok && d[0] > 0 {
					of = append(of, r[i]/d[0])
				}
			}
			row.Parts = append(row.Parts, Side{Work: part.Work, SMs: part.SMs, Rate: spread(v), OfAlone: spread(of), SMsSeen: p.sms[i]})
		}
		if role == OwnedPair {
			var ov []float64
			for proc := range p.rates {
				ov = append(ov, p.overlap[proc])
			}
			o := spread(ov)
			row.Overlap = &o
		}
		rows = append(rows, row)
		if role != OwnedAA {
			continue
		}
		of := MixName(OwnedAlone, windows[name], a.Parts[0])
		if b := pp[of]; b != nil {
			var v []float64
			for proc, r := range p.rates {
				if d, ok := b.rates[proc]; ok && d[0] > 0 {
					v = append(v, r[0]/d[0])
				}
			}
			if len(v) > 0 {
				aa = append(aa, AA{Arm: name, Of: of, N: len(v), Ratio: spread(v)})
			}
		}
	}
	return rows, aa
}

// row returns the row of the named arm.
func (m Mix) row(arm string) (MixRow, bool) {
	for _, r := range m.Rows {
		if r.Arm == arm {
			return r, true
		}
	}
	return MixRow{}, false
}

// aa returns the A/A control of the given work.
func (m Mix) aa(work string) (AA, bool) {
	for _, a := range m.AA {
		if r, ok := m.row(a.Arm); ok && r.Parts[0].Work == work {
			return a, true
		}
	}
	return AA{}, false
}

// JudgeMix applies the rules of testdata/mix-prereg.txt to m, with prior
// the owned record the anchors are compared with. It reads only the
// medians, ranges and the dep loop count the record holds.
func JudgeMix(m Mix, prior Owned) []Verdict {
	var out []Verdict
	put := func(rule, arm string, v float64, ok bool, yes, no string) bool {
		s := no
		if ok {
			s = yes
		}
		out = append(out, Verdict{Rule: rule, Arm: arm, Value: v, Verdict: s})
		return ok
	}
	med := func(arm string) float64 {
		r, ok := m.row(arm)
		if !ok {
			return math.NaN()
		}
		return r.Parts[0].Rate.Median
	}
	short, long := uint64(m.Conditions.WindowNS), uint64(0)
	unit := m.Green.Unit
	var counts []int
	for _, r := range m.Rows {
		if r.Role == OwnedAlone && r.Parts[0].Work == WorkStream {
			if uint64(r.WindowNS) != short {
				long = uint64(r.WindowNS)
			} else {
				counts = append(counts, r.Parts[0].SMs)
			}
		}
	}
	sp := func(work string, sms int) Part { return Part{Work: work, SMs: sms} }
	stream := func(role string, w uint64, sms int) string { return MixName(role, w, sp(WorkStream, sms)) }

	// S0: the stream instrument tells L2-served reads from DRAM reads.
	s0 := true
	for _, k := range []int{unit, 2 * unit} {
		v := med(stream(OwnedCached, short, k)) / med(stream(OwnedOnce, 0, k))
		s0 = put("S0", stream(OwnedCached, short, k), v, v >= MixCachedMin, "holds", "fails") && s0
	}
	// S1, per count: no window effect and no gain over a single pass.
	var facts []float64
	for _, k := range counts {
		a := stream(OwnedAlone, short, k)
		w := med(stream(OwnedAlone, long, k)) / med(a)
		o := med(a) / med(stream(OwnedOnce, 0, k))
		okw := put("S1 window", a, w, math.Abs(w-1) <= MixWindowBand, "holds", "fails")
		oko := put("S1 once", a, o, o <= MixOnceMax, "holds", "fails")
		if put("fact", a, med(a), s0 && okw && oko, "fact", "no fact") {
			facts = append(facts, med(a))
		}
	}
	// S2: flat in SM count, among the facts.
	if len(facts) > 1 {
		v := slices.Max(facts) / slices.Min(facts)
		put("S2", "", v, v <= MixFlatMax, "flat", "not flat")
	}

	// A1: the owned anchors agree with the prior record.
	a1 := true
	for _, k := range []int{unit, m.Device.SMs} {
		arm := MixName(OwnedAlone, short, sp(WorkOwned, k))
		var was float64
		for _, r := range prior.Rows {
			if r.Arm == OwnedName(OwnedAlone, short, k) {
				was = r.Parts[0].Rate.Median
			}
		}
		v := med(arm) / was
		a1 = put("A1", arm, v, math.Abs(v-1) <= MixAnchorBand, "holds", "fails") && a1
	}
	for _, r := range m.Rows {
		if r.Role == OwnedAlone && r.Parts[0].Work == WorkOwned {
			put("fact", r.Arm, r.Parts[0].Rate.Median, a1, "fact", "no fact")
		}
	}

	// F0: the dep instrument repeats and its loop touches no memory.
	f0 := false
	if a, ok := m.aa(WorkDep); ok {
		v := math.Max(math.Abs(a.Ratio.Min-1), math.Abs(a.Ratio.Max-1))
		f0 = put("F0 aa", a.Arm, v, v <= MixDepAABand, "holds", "fails")
	}
	f0 = put("F0 loop", "", float64(m.DepLoopMemory), m.DepLoopMemory == 0, "holds", "fails") && f0
	var per0 float64
	prop := true
	for _, r := range m.Rows {
		if r.Role != OwnedAlone || r.Parts[0].Work != WorkDep {
			continue
		}
		put("fact", r.Arm, r.Parts[0].Rate.Median, f0, "fact", "no fact")
		per := r.Parts[0].Rate.Median / float64(r.Parts[0].SMs)
		if per0 == 0 {
			per0 = per
			continue
		}
		prop = math.Abs(per/per0-1) <= MixPropBand && prop
	}
	if f0 {
		put("F1", "", per0, prop, "proportional", "not proportional")
	}

	// P: each side of a pair against its work's A/A band.
	for _, r := range m.Rows {
		if r.Role != OwnedPair {
			continue
		}
		over := r.Overlap.Median >= MixOverlapMin
		for _, s := range r.Parts {
			rule := "P " + s.Work + strconv.Itoa(s.SMs)
			valid := over && ((s.Work == WorkOwned && a1) || (s.Work == WorkDep && f0))
			a, ok := m.aa(s.Work)
			v := s.OfAlone
			switch {
			case !valid || !ok:
				put(rule, r.Arm, v.Median, false, "", "no fact")
			case a.Ratio.Min <= v.Median && v.Median <= a.Ratio.Max:
				put(rule, r.Arm, v.Median, true, "unaffected", "")
			case v.Max < a.Ratio.Min:
				put(rule, r.Arm, v.Median, true, "slowed", "")
			case v.Min > a.Ratio.Max:
				put(rule, r.Arm, v.Median, true, "faster", "")
			default:
				put(rule, r.Arm, v.Median, true, "unresolved", "")
			}
		}
	}
	return out
}

// Validate reports whether m is a complete, self-consistent mix record of
// this version. Beyond the shape it checks the premise of the design: a
// block's pass over its slice is at least four times the L2 size, and
// cached slices together fit in half of it.
func (m Mix) Validate() error {
	fail := func(format string, args ...any) error {
		return fmt.Errorf("bwprobe: mix: "+format, args...)
	}
	if m.Version != MixVersion {
		return fail("version %d, want %d", m.Version, MixVersion)
	}
	r := Record{Version: RecordVersion, Scope: m.Scope, Device: m.Device, Conditions: m.Conditions, Green: m.Green}
	if err := r.validateEnvelope(); err != nil {
		return fail("%v", err)
	}
	if !hexSHA256.MatchString(m.Preregistered) || m.PreregisteredAt == "" || strings.ContainsAny(m.PreregisteredAt, `\`) || strings.HasPrefix(m.PreregisteredAt, "/") {
		return fail("preregistration %q at %q: want its SHA-256 and a repository path", m.Preregistered, m.PreregisteredAt)
	}
	l2 := int64(m.Device.L2Bytes)
	works := make(map[string]MixWork)
	for _, w := range m.Works {
		per, unit := PerUnit(w.Work)
		if _, ok := works[w.Work]; ok || per <= 0 || w.RateUnit != unit || w.Kernel == "" || w.Method == "" {
			return fail("work %+v unknown, repeated or incomplete", w)
		}
		touches := w.Work != WorkDep
		if touches && (w.SliceBytes < 4*l2 || w.SliceBytes%ChunkBytes != 0 || w.CachedSliceBytes < 0) ||
			!touches && (w.SliceBytes != 0 || w.CachedSliceBytes != 0) {
			return fail("work %s: slice of %d bytes: a block's pass must touch at least four times the L2 size of %d", w.Work, w.SliceBytes, l2)
		}
		if (w.Work == WorkStream) != (w.StrideBytes > 0) {
			return fail("work %s: stride of %d bytes", w.Work, w.StrideBytes)
		}
		works[w.Work] = w
	}
	for _, w := range []string{WorkStream, WorkOwned, WorkDep} {
		if _, ok := works[w]; !ok {
			return fail("no %s work", w)
		}
	}
	if m.Method == "" || len(m.Rows) == 0 {
		return fail("no method or no rows")
	}
	unit := m.Green.Unit
	roles := make(map[string]bool)
	seen := make(map[string]bool)
	for _, row := range m.Rows {
		if seen[row.Arm] {
			return fail("row %q repeated", row.Arm)
		}
		seen[row.Arm] = true
		roles[row.Role] = true
		var parts []Part
		for _, p := range row.Parts {
			parts = append(parts, Part{Work: p.Work, SMs: p.SMs})
		}
		want := 1
		switch row.Role {
		case OwnedPair:
			want = 2
		case OwnedAlone, OwnedAA:
		case OwnedOnce, OwnedCached:
			if len(parts) > 0 && parts[0].Work != WorkStream {
				return fail("%s: %s of %s work", row.Arm, row.Role, parts[0].Work)
			}
		default:
			return fail("%s: role %q", row.Arm, row.Role)
		}
		if row.WindowNS <= 0 || row.Arm != MixName(row.Role, uint64(row.WindowNS), parts...) || len(row.Parts) != want {
			return fail("%s: name, window %d or %d parts do not match role %s", row.Arm, row.WindowNS, len(row.Parts), row.Role)
		}
		if row.N <= 0 || row.N > m.Conditions.Processes || row.Discards < 0 {
			return fail("%s: n %d, discards %d", row.Arm, row.N, row.Discards)
		}
		total := 0
		for _, p := range row.Parts {
			if _, ok := works[p.Work]; !ok || p.SMs <= 0 || p.SMs%unit != 0 || !p.Rate.valid() {
				return fail("%s: part %+v", row.Arm, p)
			}
			if err := checkSMs(p.SMsSeen, p.SMs, m.Device.SMs); err != nil {
				return fail("%s: %v", row.Arm, err)
			}
			if (row.Role == OwnedPair) != p.OfAlone.valid() || row.Role != OwnedPair && p.OfAlone != (Spread{}) {
				return fail("%s: a ratio to alone is present exactly on pairs", row.Arm)
			}
			total += p.SMs
		}
		if total > m.Device.SMs {
			return fail("%s: %d SMs on a device of %d", row.Arm, total, m.Device.SMs)
		}
		if row.Role == OwnedCached && works[WorkStream].CachedSliceBytes*int64(total) > l2/2 {
			return fail("%s: cached slices of %d bytes on %d SMs do not fit in half the L2 of %d", row.Arm, works[WorkStream].CachedSliceBytes, total, l2)
		}
		if (row.Overlap != nil) != (row.Role == OwnedPair) {
			return fail("%s: an overlap is present exactly on pairs", row.Arm)
		}
		if row.Role == OwnedPair {
			if !row.Overlap.valid() || row.Overlap.Max > 1 || row.Parts[0].Work == row.Parts[1].Work {
				return fail("%s: overlap %+v, works %s and %s", row.Arm, *row.Overlap, row.Parts[0].Work, row.Parts[1].Work)
			}
			for _, sm := range row.Parts[0].SMsSeen {
				if slices.Contains(row.Parts[1].SMsSeen, sm) {
					return fail("%s: SM %d in both launches", row.Arm, sm)
				}
			}
		}
	}
	for _, role := range []string{OwnedAlone, OwnedOnce, OwnedCached, OwnedAA} {
		if !roles[role] {
			return fail("no %s arm", role)
		}
	}
	if len(m.AA) == 0 {
		return fail("no A/A control")
	}
	for _, a := range m.AA {
		if !seen[a.Arm] || !seen[a.Of] || a.Arm == a.Of || a.N <= 0 || !a.Ratio.valid() {
			return fail("A/A control %+v", a)
		}
	}
	if m.DepLoopMemory < -1 || m.DepLoopCheck == "" {
		return fail("dep loop: %d memory instructions, check %q", m.DepLoopMemory, m.DepLoopCheck)
	}
	if !hexSHA256.MatchString(m.PriorSHA256) || len(m.Verdicts) == 0 {
		return fail("verdicts against prior %q: %d", m.PriorSHA256, len(m.Verdicts))
	}
	if m.Supersedes == nil {
		return fail("supersedes must be a list, empty if nothing is superseded")
	}
	for _, s := range m.Supersedes {
		if !strings.HasPrefix(s, KindAlone+"/") && !strings.HasPrefix(s, KindPair+"/") {
			return fail("supersedes %q: not an alone or pair arm", s)
		}
	}
	if m.NotMeasured == nil || m.Deviations == nil || slices.Contains(m.Deviations, "") {
		return fail("not measured and deviations must be lists of statements, empty if there are none")
	}
	if err := m.Provenance.validate(); err != nil {
		return fail("%v", err)
	}
	if !hexSHA256.MatchString(m.OwnedSourceSHA256) || !hexSHA256.MatchString(m.OwnedCubinSHA256) {
		return fail("owned source %q, CUBIN %q", m.OwnedSourceSHA256, m.OwnedCubinSHA256)
	}
	return nil
}

// Encode returns m as indented JSON with a trailing newline. It refuses a
// record that does not validate.
func (m Mix) Encode() ([]byte, error) {
	if err := m.Validate(); err != nil {
		return nil, err
	}
	b, err := json.MarshalIndent(m, "", "\t")
	if err != nil {
		return nil, fmt.Errorf("bwprobe: encode mix: %w", err)
	}
	return append(b, '\n'), nil
}

// DecodeMix decodes and validates one mix record, refusing unknown fields
// as [DecodeRecord] does.
func DecodeMix(data []byte) (Mix, error) {
	var m Mix
	dec := json.NewDecoder(bytes.NewReader(data))
	dec.DisallowUnknownFields()
	if err := dec.Decode(&m); err != nil {
		return Mix{}, fmt.Errorf("bwprobe: decode mix: %w", err)
	}
	if dec.More() {
		return Mix{}, errors.New("bwprobe: decode mix: data after the record")
	}
	if err := m.Validate(); err != nil {
		return Mix{}, err
	}
	return m, nil
}
