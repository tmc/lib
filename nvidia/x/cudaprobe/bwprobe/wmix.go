package bwprobe

import (
	"bytes"
	"crypto/sha256"
	_ "embed"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"math/bits"
	"slices"
	"strconv"
	"strings"
)

//go:embed wmix.cu
var wmixSource string

// WMixSource returns the CUDA source of bw_wmix and bw_nonzero. It is
// apart from the other sources, so that their records keep naming the
// sources and binaries they measured.
func WMixSource() string { return wmixSource }

// WMixSourceSHA256 returns the hex SHA-256 of [WMixSource].
func WMixSourceSHA256() string { return fmt.Sprintf("%x", sha256.Sum256([]byte(wmixSource))) }

// Names of the kernels in [WMixSource]. bw_wmix takes (src, dst, bstride,
// stride, cols, mask, passes, ctl, lead_ns, window_ns, out, tally, sink)
// and is launched with [Threads] threads per block; bw_nonzero takes (p,
// words, count).
const (
	WMixKernel    = "bw_wmix"
	NonzeroKernel = "bw_nonzero"
)

// WMixCycle is the operations of one warp over the 4 rounds of a bw_wmix
// mask: a mix of s stores writes s/WMixCycle of the bytes it moves.
const WMixCycle = 4 * StreamLoads

// WMixVersion is the version of the encoded [WMix]. Decoding refuses any
// other version.
const WMixVersion = 1

// Works of the write-mix arms, beside [WorkStream] and [WorkOwned]: "w<s>"
// is bw_wmix storing s of every [WMixCycle] operations to a buffer of its
// own, "i<s>" the same storing into the columns of the read buffer its
// loads skip.
const (
	WMixApart   = "w"
	WMixInPlace = "i"
)

// WMixWork returns the work name of bw_wmix with s stores of every
// [WMixCycle] operations, apart or in place.
func WMixWork(kind string, s int) string { return kind + strconv.Itoa(s) }

// ParseWMixWork returns the kind and store count of a bw_wmix work name.
func ParseWMixWork(work string) (kind string, s int, ok bool) {
	if len(work) < 2 || (work[0] != 'w' && work[0] != 'i') {
		return "", 0, false
	}
	n, err := strconv.Atoi(work[1:])
	if err != nil || n < 0 || n > WMixCycle || WMixWork(work[:1], n) != work {
		return "", 0, false
	}
	return work[:1], n, true
}

// WMixMask returns the bw_wmix mask of s stores in every [WMixCycle]
// operations, spread evenly: operation o is a store if floor((o+1)s/32)
// exceeds floor(os/32).
func WMixMask(s int) uint32 {
	var m uint32
	for o := range WMixCycle {
		if (o+1)*s/WMixCycle > o*s/WMixCycle {
			m |= 1 << o
		}
	}
	return m
}

// Thresholds of the write-mix preregistration (testdata/wmix-prereg.txt),
// used by [JudgeWMix].
const (
	// WMixBand is the half-width of the band around 1 a predicted-over-
	// measured median must lie in to agree: the largest deviation from 1
	// of any process's A/A ratio in gb10-owned.json, gb10-mix.json and
	// gb10-shape.json (aa/20ms/stream16 of gb10-mix.json, 0.972).
	WMixBand        = 0.028
	WMixAnchorBand  = 0.025 // A: stream and owned alone over gb10-mix.json within 1 plus or minus this
	WMixAABand      = 0.025 // AA: A/A median within 1 plus or minus this
	WMixCachedMin   = 1.5   // C0: cached over once, at least
	WMixWindowBand  = 0.05  // C1: 400 ms over 20 ms within 1 plus or minus this
	WMixOnceMax     = 1.10  // C1: 20 ms over once, at most
	WMixTallyBand   = 1e-3  // W: realised write fraction within this of s/32
	WMixMajority    = 5     // H: counts of 6 that must read one way
	WMixControlFrac = 3     // the mix with the window, once and cached controls
)

// Bases of a prediction: which arms of the same process stand for 0% and
// 50% written.
const (
	BasisSelf      = "self"      // w0 and w16: bw_wmix itself
	BasisReference = "reference" // stream and owned: the kernels of gb10-mix.json
	BasisInPlace   = "inplace"   // w0 and i16, for the in-place mixes
)

// WMixSizes are the sizes of the write-mix arms.
type WMixSizes struct {
	StrideBytes uint64 // bytes between a lane's operations
	Cols        uint64 // columns of each region of a block's slice
	CachedCols  uint64
	OwnedSlice  uint64 // chunks of each block's bw_owned slice
	Stores      []int  // the mixes, as stores of every WMixCycle, besides 0 and 16
	Warps       uint64 // warps per block
	ShortNS     uint64
	LongNS      uint64
	OnceNS      uint64
}

// WMixName returns the name of a write-mix arm, as "alone/20ms/w3/8".
func WMixName(role string, windowNS uint64, work string, sms int) string {
	return ShapeName(role, windowNS, work, sms)
}

// WMixPlan returns the arms of the write-mix run on a device of units
// units of unit SMs. At each count k of 1 to all units, adjacent in the
// order: bw_stream and bw_owned alone, bw_wmix apart at 0, every mix and
// 16 stores, then in place at every mix and 16; at the first and last
// count an A/A arm of the control mix after them. Then the control mix and
// 16 apart over the long window and once at every count, and the control
// mix cached on 1 and 2 units.
func WMixPlan(unit, units int, z WMixSizes) ([]Arm, error) {
	if unit < 1 || units < 2 || z.StrideBytes == 0 || z.Cols*StreamColBytes != z.StrideBytes || z.Warps == 0 ||
		(z.Cols/z.Warps)%4 != 0 || z.CachedCols == 0 || (z.CachedCols/z.Warps)%4 != 0 || z.CachedCols%z.Warps != 0 ||
		uint64(2*unit)*z.CachedCols*StreamColBytes > z.StrideBytes || z.OwnedSlice == 0 ||
		!slices.Contains(z.Stores, WMixControlFrac) || z.ShortNS == 0 || z.LongNS <= z.ShortNS || z.OnceNS == 0 {
		return nil, fmt.Errorf("write-mix plan: %d units of %d SMs, sizes %+v", units, unit, z)
	}
	for _, s := range z.Stores {
		if s <= 0 || s >= WMixCycle/2 {
			return nil, fmt.Errorf("write-mix plan: mix of %d stores of %d", s, WMixCycle)
		}
	}
	var arms []Arm
	add := func(role string, window uint64, work string, k int, cols, passes uint64) *Arm {
		kind := KindAlone
		if role == OwnedAA {
			kind = KindAA
		}
		a := Arm{Name: WMixName(role, window, work, k*unit), Kind: kind,
			Parts:    []Part{{Work: work, Restrict: ByGreen, SMs: k * unit, Units: k}},
			WindowNS: window, SliceChunks: cols, Passes: passes, StrideBytes: z.StrideBytes, BlocksPerSM: 1}
		if work == WorkOwned {
			a.SliceChunks, a.StrideBytes = z.OwnedSlice, 0
		}
		arms = append(arms, a)
		return &arms[len(arms)-1]
	}
	ctl := WMixWork(WMixApart, WMixControlFrac)
	for k := 1; k <= units; k++ {
		add(OwnedAlone, z.ShortNS, WorkStream, k, z.Cols, 0)
		add(OwnedAlone, z.ShortNS, WorkOwned, k, 0, 0)
		add(OwnedAlone, z.ShortNS, WMixWork(WMixApart, 0), k, z.Cols, 0)
		for _, kind := range []string{WMixApart, WMixInPlace} {
			for _, s := range append(slices.Clone(z.Stores), WMixCycle/2) {
				add(OwnedAlone, z.ShortNS, WMixWork(kind, s), k, z.Cols, 0)
			}
		}
		if k == 1 || k == units {
			add(OwnedAA, z.ShortNS, ctl, k, z.Cols, 0)
		}
	}
	for _, w := range []string{ctl, WMixWork(WMixApart, WMixCycle/2)} {
		for k := 1; k <= units; k++ {
			add(OwnedAlone, z.LongNS, w, k, z.Cols, 0)
			add(OwnedOnce, z.OnceNS, w, k, z.Cols, 1)
		}
	}
	for k := 1; k <= 2; k++ {
		add(OwnedCached, z.ShortNS, ctl, k, z.CachedCols, 0)
	}
	return arms, nil
}

// PredictedOverMeasured returns, for a mix writing fraction f of the bytes
// it moves at rate c (bytes moved per second), the time "times add"
// predicts from a 0% arm reading at c0 and a 50% arm moving c50 bytes per
// second, over the time it took: c * ((1-2f)/c0 + 2f/c50).
func PredictedOverMeasured(c, f, c0, c50 float64) float64 {
	return c * ((1-2*f)/c0 + 2*f/c50)
}

// A WMix is the record of the write-mix arms on one device.
type WMix struct {
	Version    int        `json:"version"`
	Scope      string     `json:"scope"` // always [Scope]
	Device     Device     `json:"device"`
	Conditions Conditions `json:"conditions"` // WindowNS is the short window
	Green      Green      `json:"green"`

	Preregistered   string `json:"preregistered_sha256"`
	PreregisteredAt string `json:"preregistered_at"`

	Method string     `json:"method"`
	Works  []WMixSpec `json:"works"`
	Rows   []WMixRow  `json:"rows"`
	AA     []AA       `json:"aa"`

	// Census is, per mix, the bytes a single pass of 8 blocks stored, read
	// back from the device: the words of dst that are no longer zero.
	Census []WMixCensus `json:"census"`

	// Ratios are, per process, the time "times add" predicts for each
	// mix over its measured time, and the kernel comparisons.
	Ratios []WMixRatio `json:"ratios"`

	PriorSHA256 string    `json:"prior_mix_sha256"`
	Verdicts    []Verdict `json:"verdicts"`

	Host        HostState `json:"host"`
	NotMeasured []string  `json:"not_measured"`
	Deviations  []string  `json:"deviations"`

	// Provenance names wmix.cu and its CUBIN; the others name mix.cu and
	// owned.cu, whose bw_stream and bw_owned run beside it.
	Provenance        Provenance `json:"provenance"`
	MixSourceSHA256   string     `json:"mix_source_sha256"`
	MixCubinSHA256    string     `json:"mix_cubin_sha256"`
	OwnedSourceSHA256 string     `json:"owned_source_sha256"`
	OwnedCubinSHA256  string     `json:"owned_cubin_sha256"`
}

// A WMixSpec describes one work of the write-mix arms.
type WMixSpec struct {
	Work     string `json:"work"`
	Kernel   string `json:"kernel"`
	Stores   int    `json:"stores"` // of every WMixCycle operations; -1 for bw_stream and bw_owned
	Mask     uint32 `json:"mask,omitempty"`
	RateUnit string `json:"rate_unit"`
	// SliceBytes is the bytes a block touches in one pass, read plus
	// written; nominal write fraction is Stores/WMixCycle.
	SliceBytes int64  `json:"slice_bytes"`
	Method     string `json:"method"`

	// What the driver reports for the kernel at Threads threads per
	// block, and the global loads and stores in the innermost loop of
	// its SASS that holds a load (-1 if the listing could not be read).
	Registers  int `json:"registers"`
	LocalBytes int `json:"local_bytes"`
	Occupancy  int `json:"occupancy"`
	LoopLoads  int `json:"loop_loads"`
	LoopStores int `json:"loop_stores"`
}

// A WMixRow is one write-mix arm. ReadBytes and WrittenBytes are the
// realised bytes of the counted chunks of all its counted runs, as the
// kernel tallied them (bw_wmix only), and WriteFraction their ratio.
type WMixRow struct {
	Arm           string  `json:"arm"`
	Role          string  `json:"role"`
	Work          string  `json:"work"`
	SMs           int     `json:"sms"`
	WindowNS      int64   `json:"window_ns"`
	Rate          Spread  `json:"rate"`
	N             int     `json:"n"`
	Discards      int     `json:"discards"`
	SMsSeen       []int   `json:"sms_seen"`
	ReadBytes     uint64  `json:"read_bytes,omitempty"`
	WrittenBytes  uint64  `json:"written_bytes,omitempty"`
	WriteFraction float64 `json:"write_fraction"`
}

// A WMixCensus is the bytes one pass of a mix stored, by reading back the
// buffer it wrote, in every process.
type WMixCensus struct {
	Work     string `json:"work"`
	Blocks   int    `json:"blocks"`
	Expected uint64 `json:"expected_bytes"` // blocks * slice * stores / WMixCycle
	Min      uint64 `json:"min_bytes"`
	Max      uint64 `json:"max_bytes"`
	N        int    `json:"n"`
}

// A WMixRatio is one quantity per process at one SM count: for a mix, the
// predicted over the measured time on a basis; for a kernel comparison
// (Basis "kernel"), one arm's rate over another's.
type WMixRatio struct {
	Of    string  `json:"of"` // the mix's work, or "w0/stream" and "w16/owned"
	Basis string  `json:"basis"`
	SMs   int     `json:"sms"`
	F     float64 `json:"write_fraction"` // realised, of the mix
	N     int     `json:"n"`
	Ratio Spread  `json:"ratio"`
}

// ReduceWMix turns the samples of write-mix arms into rows, A/A controls
// and ratios. A value is a median over processes of each process's mean
// over its counted samples; a ratio is taken within each process. The
// realised bytes of a row are the sums over its counted samples.
func ReduceWMix(samples []Sample) ([]WMixRow, []AA, []WMixRatio) {
	tally := make(map[string][2]uint64)
	windows := make(map[string]uint64)
	for _, s := range samples {
		if _, ok := windows[s.Arm]; !ok {
			windows[s.Arm] = s.WindowNS
		}
		if s.Discard == "" && len(s.Parts) > 0 {
			t := tally[s.Arm]
			tally[s.Arm] = [2]uint64{t[0] + s.Parts[0].ReadBytes, t[1] + s.Parts[0].WrittenBytes}
		}
	}
	pp, arms, names := byArm(samples)
	var rows []WMixRow
	var aa []AA
	short := int64(math.MaxInt64)
	for _, name := range names {
		p := pp[name]
		if len(p.rates) == 0 {
			continue
		}
		part := arms[name].Parts[0]
		var v []float64
		for _, r := range p.rates {
			v = append(v, r[0])
		}
		role := strings.Split(name, "/")[0]
		row := WMixRow{Arm: name, Role: role, Work: part.Work, SMs: part.SMs, WindowNS: int64(windows[name]),
			Rate: spread(v), N: len(p.rates), Discards: p.discards, SMsSeen: p.sms[0]}
		if t := tally[name]; t[0]+t[1] > 0 {
			row.ReadBytes, row.WrittenBytes = t[0], t[1]
			row.WriteFraction = float64(t[1]) / float64(t[0]+t[1])
		}
		if role == OwnedAlone {
			short = min(short, row.WindowNS)
		}
		rows = append(rows, row)
		if role == OwnedAA {
			of := WMixName(OwnedAlone, windows[name], part.Work, part.SMs)
			if r, ok := shapeRatio(pp, name, of); ok {
				aa = append(aa, AA{Arm: name, Of: of, N: r.N, Ratio: r.Ratio})
			}
		}
	}
	frac := make(map[string]float64)
	for _, r := range rows {
		if r.Role == OwnedAlone && r.WindowNS == short {
			frac[r.Arm] = r.WriteFraction
		}
	}
	name := func(work string, sms int) string { return WMixName(OwnedAlone, uint64(short), work, sms) }
	var ratios []WMixRatio
	for _, r := range rows {
		if r.Role != OwnedAlone || r.WindowNS != short {
			continue
		}
		kind, s, ok := ParseWMixWork(r.Work)
		if !ok {
			continue
		}
		var bases [][3]string // basis, 0% arm, 50% arm
		switch {
		case kind == WMixApart && s > 0 && s < WMixCycle/2:
			bases = [][3]string{
				{BasisSelf, name(WMixWork(WMixApart, 0), r.SMs), name(WMixWork(WMixApart, WMixCycle/2), r.SMs)},
				{BasisReference, name(WorkStream, r.SMs), name(WorkOwned, r.SMs)},
			}
		case kind == WMixInPlace && s > 0 && s < WMixCycle/2:
			bases = [][3]string{{BasisInPlace, name(WMixWork(WMixApart, 0), r.SMs), name(WMixWork(WMixInPlace, WMixCycle/2), r.SMs)}}
		}
		f := frac[r.Arm]
		for _, b := range bases {
			p, p0, p50 := pp[r.Arm], pp[b[1]], pp[b[2]]
			if p0 == nil || p50 == nil {
				continue
			}
			var v []float64
			for proc, x := range p.rates {
				d0, ok0 := p0.rates[proc]
				d50, ok50 := p50.rates[proc]
				if ok0 && ok50 && d0[0] > 0 && d50[0] > 0 {
					v = append(v, PredictedOverMeasured(x[0], f, d0[0], d50[0]))
				}
			}
			if len(v) > 0 {
				ratios = append(ratios, WMixRatio{Of: r.Work, Basis: b[0], SMs: r.SMs, F: f, N: len(v), Ratio: spread(v)})
			}
		}
		for _, c := range [][2]string{{WMixWork(WMixApart, 0), WorkStream}, {WMixWork(WMixApart, WMixCycle/2), WorkOwned}} {
			if r.Work != c[0] {
				continue
			}
			if x, ok := shapeRatio(pp, r.Arm, name(c[1], r.SMs)); ok {
				ratios = append(ratios, WMixRatio{Of: c[0] + "/" + c[1], Basis: "kernel", SMs: r.SMs, F: f, N: x.N, Ratio: x.Ratio})
			}
		}
	}
	return rows, aa, ratios
}

func (m WMix) row(arm string) (WMixRow, bool) {
	for _, r := range m.Rows {
		if r.Arm == arm {
			return r, true
		}
	}
	return WMixRow{}, false
}

// WMixBandOf returns the reading of a predicted-over-measured ratio:
// "agrees" if its median is within [WMixBand] of 1; "disagrees" if it is
// not and every process's ratio is on the same side of 1; "unresolved"
// otherwise.
func WMixBandOf(r Spread) string {
	switch {
	case math.Abs(r.Median-1) <= WMixBand:
		return "agrees"
	case r.Min > 1 || r.Max < 1:
		return "disagrees"
	}
	return "unresolved"
}

// JudgeWMix applies the rules of testdata/wmix-prereg.txt to m, with
// prior the mix record the anchors are compared with.
func JudgeWMix(m WMix, prior Mix) []Verdict {
	var out []Verdict
	put := func(rule, arm string, v float64, ok bool, yes, no string) bool {
		x := no
		if ok {
			x = yes
		}
		out = append(out, Verdict{Rule: rule, Arm: arm, Value: v, Verdict: x})
		return ok
	}
	med := func(arm string) float64 {
		r, ok := m.row(arm)
		if !ok {
			return math.NaN()
		}
		return r.Rate.Median
	}
	short, long := uint64(m.Conditions.WindowNS), uint64(0)
	var counts []int
	for _, r := range m.Rows {
		if r.Role != OwnedAlone {
			continue
		}
		if uint64(r.WindowNS) != short {
			long = uint64(r.WindowNS)
		} else if r.Work == WorkStream {
			counts = append(counts, r.SMs)
		}
	}
	unit := m.Green.Unit
	name := func(role string, w uint64, work string, k int) string { return WMixName(role, w, work, k) }
	full := func(arm string) bool { r, ok := m.row(arm); return ok && r.N == m.Conditions.Processes }

	// A: bw_stream and bw_owned reproduce gb10-mix.json at every count.
	anchors := true
	for _, work := range []string{WorkStream, WorkOwned} {
		for _, k := range counts {
			arm := name(OwnedAlone, short, work, k)
			var was float64
			for _, r := range prior.Rows {
				if r.Arm == MixName(OwnedAlone, short, Part{Work: work, SMs: k}) {
					was = r.Parts[0].Rate.Median
				}
			}
			v := med(arm) / was
			anchors = put("A", arm, v, math.Abs(v-1) <= WMixAnchorBand, "holds", "fails") && anchors
		}
	}

	// K: no kernel spills, each fits one block per SM, and the innermost
	// loop of bw_stream holds its 8 loads, of bw_wmix 8 loads and 8
	// stores (one of each per operation, the mask choosing which runs).
	kernels := make(map[string]bool)
	for _, w := range m.Works {
		if _, ok := kernels[w.Kernel]; ok {
			continue
		}
		ok := w.LocalBytes == 0 && w.Occupancy >= 1
		switch w.Kernel {
		case StreamKernel:
			ok = ok && w.LoopLoads == StreamLoads
		case WMixKernel:
			ok = ok && w.LoopLoads == StreamLoads && w.LoopStores == StreamLoads
		}
		kernels[w.Kernel] = put("K", w.Kernel, float64(w.LoopLoads), ok, "holds", "fails")
	}

	// W: the realised write fractions and the census.
	stored := make(map[string]bool)
	for _, w := range m.Works {
		if w.Stores < 0 {
			continue
		}
		ok := true
		for _, r := range m.Rows {
			if r.Work == w.Work {
				ok = math.Abs(r.WriteFraction-float64(w.Stores)/WMixCycle) <= WMixTallyBand && ok
			}
		}
		put("W tally", w.Work, float64(w.Stores)/WMixCycle, ok, "holds", "fails")
		for _, c := range m.Census {
			if c.Work == w.Work {
				ok = put("W census", w.Work, float64(c.Max), c.Min == c.Expected && c.Max == c.Expected && c.N == m.Conditions.Processes, "holds", "fails") && ok
			}
		}
		stored[w.Work] = ok && kernels[w.Kernel]
	}

	// C0, C1: the bytes of bw_wmix come from DRAM.
	ctl := WMixWork(WMixApart, WMixControlFrac)
	c0 := true
	for _, k := range []int{unit, 2 * unit} {
		arm := name(OwnedCached, short, ctl, k)
		v := med(arm) / med(name(OwnedOnce, 0, ctl, k))
		c0 = put("C0", arm, v, v >= WMixCachedMin, "holds", "fails") && c0
	}
	c1 := make(map[int]bool)
	for _, k := range counts {
		ok := c0
		for _, w := range []string{ctl, WMixWork(WMixApart, WMixCycle/2)} {
			a := name(OwnedAlone, short, w, k)
			wv := med(name(OwnedAlone, long, w, k)) / med(a)
			o := med(a) / med(name(OwnedOnce, 0, w, k))
			ok = put("C1 window", a, wv, math.Abs(wv-1) <= WMixWindowBand, "holds", "fails") && ok
			ok = put("C1 once", a, o, o <= WMixOnceMax, "holds", "fails") && ok
		}
		c1[k] = ok
	}
	fact := func(work string, k int) bool {
		arm := name(OwnedAlone, short, work, k)
		if work == WorkStream {
			return full(arm) && kernels[StreamKernel]
		}
		if work == WorkOwned {
			return full(arm) && kernels[OwnedKernel]
		}
		_, _, ok := ParseWMixWork(work)
		return ok && full(arm) && c1[k] && stored[work]
	}

	// AA: the noise floor of this run.
	aaOK := len(m.AA) > 0
	for _, a := range m.AA {
		aaOK = put("AA", a.Arm, a.Ratio.Median, math.Abs(a.Ratio.Median-1) <= WMixAABand, "holds", "fails") && aaOK
	}

	// P per mix, basis and count; H per mix and basis.
	type key struct{ of, basis string }
	bands := make(map[key][]string)
	var keys []key
	for _, r := range m.Ratios {
		if r.Basis == "kernel" {
			continue
		}
		var w0, w50 string
		switch r.Basis {
		case BasisSelf:
			w0, w50 = WMixWork(WMixApart, 0), WMixWork(WMixApart, WMixCycle/2)
		case BasisReference:
			w0, w50 = WorkStream, WorkOwned
		case BasisInPlace:
			w0, w50 = WMixWork(WMixApart, 0), WMixWork(WMixInPlace, WMixCycle/2)
		}
		valid := aaOK && fact(r.Of, r.SMs) && fact(w0, r.SMs) && fact(w50, r.SMs) && (r.Basis != BasisReference || anchors)
		band := "no verdict"
		if valid {
			band = WMixBandOf(r.Ratio)
		}
		put("P "+r.Basis+" "+r.Of, strconv.Itoa(r.SMs), r.Ratio.Median, true, band, "")
		k := key{r.Of, r.Basis}
		if _, ok := bands[k]; !ok {
			keys = append(keys, k)
		}
		bands[k] = append(bands[k], band)
	}
	for _, k := range keys {
		n := func(b string) int {
			c := 0
			for _, x := range bands[k] {
				if x == b {
					c++
				}
			}
			return c
		}
		h := "unresolved"
		switch {
		case n("agrees") >= WMixMajority:
			h = "agrees"
		case n("disagrees") >= WMixMajority:
			h = "disagrees"
		}
		put("H "+k.basis, k.of, float64(n("agrees")), true, h, "")
	}
	return out
}

// Validate reports whether m is a complete, self-consistent write-mix
// record of this version. Beyond the shape it checks the premise of the
// design: every block's pass touches at least four times the L2 size,
// the realised fraction of every bw_wmix row is the one its work names
// within [WMixTallyBand], and the census expects what the mask stores.
func (m WMix) Validate() error {
	fail := func(format string, args ...any) error {
		return fmt.Errorf("bwprobe: write mix: "+format, args...)
	}
	if m.Version != WMixVersion {
		return fail("version %d, want %d", m.Version, WMixVersion)
	}
	r := Record{Version: RecordVersion, Scope: m.Scope, Device: m.Device, Conditions: m.Conditions, Green: m.Green}
	if err := r.validateEnvelope(); err != nil {
		return fail("%v", err)
	}
	if !hexSHA256.MatchString(m.Preregistered) || m.PreregisteredAt == "" || strings.ContainsAny(m.PreregisteredAt, `\`) || strings.HasPrefix(m.PreregisteredAt, "/") {
		return fail("preregistration %q at %q: want its SHA-256 and a repository path", m.Preregistered, m.PreregisteredAt)
	}
	if m.Method == "" {
		return fail("no method")
	}
	l2 := int64(m.Device.L2Bytes)
	works := make(map[string]WMixSpec)
	for _, w := range m.Works {
		_, s, isMix := ParseWMixWork(w.Work)
		switch {
		case w.Work == WorkStream || w.Work == WorkOwned:
			if w.Stores != -1 || w.Mask != 0 {
				return fail("work %s: stores %d, mask %#x", w.Work, w.Stores, w.Mask)
			}
		case !isMix || w.Stores != s || w.Mask != WMixMask(s) || w.Kernel != WMixKernel:
			return fail("work %+v: stores, mask and kernel must be the ones its name gives", w)
		}
		if _, ok := works[w.Work]; ok || w.Kernel == "" || w.Method == "" || w.RateUnit == "" || w.SliceBytes < 4*l2 {
			return fail("work %+v repeated or incomplete, or its slice within reach of the L2 of %d", w, l2)
		}
		works[w.Work] = w
	}
	for _, w := range []string{WorkStream, WorkOwned, WMixWork(WMixApart, 0), WMixWork(WMixApart, WMixCycle/2)} {
		if _, ok := works[w]; !ok {
			return fail("no %s work", w)
		}
	}
	if len(m.Rows) == 0 {
		return fail("no rows")
	}
	seen := make(map[string]bool)
	roles := make(map[string]bool)
	for _, row := range m.Rows {
		w, ok := works[row.Work]
		switch {
		case seen[row.Arm]:
			return fail("row %q repeated", row.Arm)
		case !ok:
			return fail("%s: work %q", row.Arm, row.Work)
		case row.Role != OwnedAlone && row.Role != OwnedOnce && row.Role != OwnedCached && row.Role != OwnedAA:
			return fail("%s: role %q", row.Arm, row.Role)
		case row.WindowNS <= 0 || row.Arm != WMixName(row.Role, uint64(row.WindowNS), row.Work, row.SMs):
			return fail("%s: name does not match role, window, work and SMs", row.Arm)
		case row.N <= 0 || row.N > m.Conditions.Processes || row.Discards < 0 || row.SMs <= 0 || row.SMs%m.Green.Unit != 0 || row.SMs > m.Device.SMs || !row.Rate.valid():
			return fail("%s: n %d, discards %d, %d SMs, rate %+v", row.Arm, row.N, row.Discards, row.SMs, row.Rate)
		}
		if err := checkSMs(row.SMsSeen, row.SMs, m.Device.SMs); err != nil {
			return fail("%s: %v", row.Arm, err)
		}
		if w.Stores >= 0 {
			if row.ReadBytes+row.WrittenBytes == 0 || math.Abs(row.WriteFraction-float64(row.WrittenBytes)/float64(row.ReadBytes+row.WrittenBytes)) > 1e-12 {
				return fail("%s: write fraction %v of %d read and %d written", row.Arm, row.WriteFraction, row.ReadBytes, row.WrittenBytes)
			}
		} else if row.ReadBytes != 0 || row.WrittenBytes != 0 || row.WriteFraction != 0 {
			return fail("%s: bytes tallied for a kernel that tallies none", row.Arm)
		}
		seen[row.Arm] = true
		roles[row.Role] = true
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
	if len(m.Census) == 0 {
		return fail("no census")
	}
	for _, c := range m.Census {
		w, ok := works[c.Work]
		if !ok || w.Stores < 0 || c.Blocks <= 0 || c.N <= 0 || c.Min > c.Max ||
			c.Expected != uint64(c.Blocks)*uint64(w.SliceBytes)*uint64(bits.OnesCount32(w.Mask))/WMixCycle {
			return fail("census %+v", c)
		}
	}
	seenRatio := make(map[string]bool)
	for _, r := range m.Ratios {
		key := r.Of + "/" + r.Basis + "/" + strconv.Itoa(r.SMs)
		known := r.Basis == BasisSelf || r.Basis == BasisReference || r.Basis == BasisInPlace || r.Basis == "kernel"
		if !known || seenRatio[key] || r.N <= 0 || r.N > m.Conditions.Processes || !r.Ratio.valid() || r.F < 0 || r.F > 1 {
			return fail("ratio %+v unknown, repeated or incomplete", r)
		}
		seenRatio[key] = true
	}
	if !hexSHA256.MatchString(m.PriorSHA256) || len(m.Verdicts) == 0 {
		return fail("verdicts against prior %q: %d", m.PriorSHA256, len(m.Verdicts))
	}
	h := m.Host
	for _, name := range []string{h.Before, h.After} {
		if name == "" || strings.ContainsAny(name, `/\`) {
			return fail("host state file %q: want a base name", name)
		}
	}
	if !hexSHA256.MatchString(h.BeforeSHA256) || !hexSHA256.MatchString(h.AfterSHA256) || h.OtherCompute != (m.Conditions.OtherComputeProcesses != 0) {
		return fail("host state %+v with %d other compute processes", h, m.Conditions.OtherComputeProcesses)
	}
	if m.NotMeasured == nil || m.Deviations == nil || slices.Contains(m.Deviations, "") {
		return fail("not measured and deviations must be lists of statements, empty if there are none")
	}
	if err := m.Provenance.validate(); err != nil {
		return fail("%v", err)
	}
	for _, d := range []string{m.MixSourceSHA256, m.MixCubinSHA256, m.OwnedSourceSHA256, m.OwnedCubinSHA256} {
		if !hexSHA256.MatchString(d) {
			return fail("source or CUBIN digest %q", d)
		}
	}
	return nil
}

// Encode returns m as indented JSON with a trailing newline. It refuses a
// record that does not validate.
func (m WMix) Encode() ([]byte, error) {
	if err := m.Validate(); err != nil {
		return nil, err
	}
	b, err := json.MarshalIndent(m, "", "\t")
	if err != nil {
		return nil, fmt.Errorf("bwprobe: encode write mix: %w", err)
	}
	return append(b, '\n'), nil
}

// DecodeWMix decodes and validates one write-mix record, refusing unknown
// fields as [DecodeRecord] does.
func DecodeWMix(data []byte) (WMix, error) {
	var m WMix
	dec := json.NewDecoder(bytes.NewReader(data))
	dec.DisallowUnknownFields()
	if err := dec.Decode(&m); err != nil {
		return WMix{}, fmt.Errorf("bwprobe: decode write mix: %w", err)
	}
	if dec.More() {
		return WMix{}, errors.New("bwprobe: decode write mix: data after the record")
	}
	if err := m.Validate(); err != nil {
		return WMix{}, err
	}
	return m, nil
}
