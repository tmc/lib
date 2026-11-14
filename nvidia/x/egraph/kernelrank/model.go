package kernelrank

import (
	"errors"
	"fmt"
	"math"
	"slices"
	"sort"
	"strings"

	"github.com/tmc/lib/nvidia/x/cudaroofline"
)

// A Rate is the cost of one unit of a feature and where the number came
// from. A Rate with an empty Basis is unknown.
type Rate struct {
	NsPerUnit float64
	Basis     Basis
	Note      string
}

func (r Rate) known() bool { return r.Basis != "" }

// A Band is how far the model's predicted time ratio has been from the
// measured one on the fit pairs of one class, as |log(measured/predicted)|.
type Band struct {
	Log   float64
	Pairs int
}

// MinBandPairs is the number of fit pairs a class needs before the model
// ranks a pair of that class. One agreeing pair is not a band.
const MinBandPairs = 2

// A Model predicts which of two candidates is faster from their
// structural features, or declines.
//
// The predicted time of a candidate is a roofline with structure:
//
//	(max(memory, compute) + local) / coverage + launches
//
// where memory is DRAM and L2 bytes at their rates, compute is tensor and
// scalar FLOPs at theirs, local is frame bytes, and coverage is the share
// of SMs the grid reaches. Every launch costs the launch floor, and a
// submission gap as well when the timing boundary includes them. A
// launch whose record says how it follows the work before it (queued on
// a stream, a graph node, a dependent-launch edge, a stage of a
// persistent kernel, after a host wait) is charged the device's record
// for that kind of boundary, [FactLaunchNs], instead of the fitted gap;
// with no record for the kind the candidate is declined.
//
// Occupancy decides legality and is extracted with waves and fill for
// other models to read, but it is not a factor here: on the L4 corpus a
// kernel whose resident warps fell from 99.8% to 16.6% ran in the same
// time, and one whose grid filled 3.6 times fewer block slots ran 2.4
// times slower, not 3.6.
//
// The warps resident on each SM the grid reaches, its depth, is not
// priced either, because the rates carry no account of how an SM's
// throughput grows with them: that depends on the kernel and saturates.
// Depth is not ignored, though. Two candidates of different depth form a
// class of their own, so the model calls them only inside a band learned
// from fit pairs that differ the same way, and declines otherwise. For
// candidates with the same work the predicted ratio is the ratio of
// depths, the most depth can do. [Model.Predict] does not see depth.
//
// The DRAM and tensor rates are the
// product's measured ceilings from cudaroofline. The others have no
// device record, so [Calibrate] takes them from the fit part of a corpus,
// and a feature with no rate makes every pair that needs it unknown.
type Model struct {
	Product         string
	AllowUnverified bool

	DRAM, L2, Scalar Rate // ns per byte, ns per FLOP

	// Tensor holds a rate per operand precision, each a measured device
	// record. Tensor rates are never fitted on the corpus and never
	// borrowed from another precision: a candidate whose precision has no
	// entry is not priced.
	Tensor      map[cudaroofline.Precision]Rate
	Local       Rate // ns per frame byte
	LaunchFloor Rate // ns of device time per launch, however little it does
	Launch      Rate // ns of submission gap per launch

	Bands map[string]Band

	// Blind is the largest measured time ratio among fit pairs whose
	// features are identical: what the features cannot see.
	Blind float64

	// Refuted lists fit candidates that ran faster than a measured
	// device ceiling allows. The ceiling, not the run, is in question.
	Refuted []string
}

// A Call is a model's answer for one pair.
type Call int

const (
	Unknown   Call = iota // a needed record is missing: not ranked
	Illegal               // a candidate cannot run on the device: not ranked
	Benchmark             // inside the uncertainty band: measure these
	Equal                 // identical estimates, from a model with no band
	PickFirst             // the first candidate is predicted faster
	PickSecond
)

func (c Call) String() string {
	return [...]string{"unknown", "illegal", "benchmark these", "equal", "pick first", "pick second"}[c]
}

// A Verdict is a model's call on one pair with what it rests on.
type Verdict struct {
	Call   Call
	Ratio  float64 // predicted time of the first over the second; 0 when not estimated
	Band   float64 // the class's band as a ratio (>= 1); 0 when none applies
	Class  string  // what binds each candidate
	Reason string  // why the call is Unknown, Illegal or Benchmark

	// Reported lists the device facts the call rests on that are held
	// only as an outside report; see [Features.Reported].
	Reported []string
}

type estimate struct {
	feat  Features
	ns    float64
	class string
}

// estimate prices one candidate. It needs a rate for every feature the
// candidate has.
func (m *Model) estimate(b Boundary, f Features) (estimate, error) {
	need := func(name string, x float64, r Rate) (float64, error) {
		if x == 0 {
			return 0, nil
		}
		if !r.known() {
			return 0, fmt.Errorf("%w: no %s rate for %s", ErrUnknown, name, m.Product)
		}
		return x * r.NsPerUnit, nil
	}
	// Each part is priced at its own share of the device: a launch
	// that reaches a quarter of the SMs takes four times as long for
	// its work, whatever the launch beside it reaches.
	var terms [6]float64
	var work float64
	var err error
	if len(f.Groups) > 0 && (b.Kind == KernelSum || b.Kind == KernelSpan) {
		// The price of launches at once is the span from the first
		// start to the last end, which neither boundary encloses.
		return estimate{}, fmt.Errorf("%w: launches at once are priced over their span, first start to last end; a %s boundary is not that span", ErrUnknown, b.Kind)
	}
	grouped := make([]bool, len(f.Parts))
	for _, g := range f.Groups {
		for _, lane := range g.Lanes {
			for _, i := range lane {
				grouped[i] = true
			}
		}
	}
	times := make([]float64, len(f.Parts))   // each part's time on its own share
	compute := make([]float64, len(f.Parts)) // the FLOPs' share of it
	for pi, p := range f.Parts {
		var part [5]float64
		dramBytes := p.DRAMBytes
		if p.AloneDRAM > 0 {
			// Priced below from the device's record for the share.
			dramBytes = 0
		}
		for i, t := range []struct {
			name string
			x    float64
			r    Rate
		}{
			{"DRAM", dramBytes, m.DRAM}, {"L2", p.L2Bytes, m.L2},
			{string(p.Precision), p.Tensor, m.Tensor[p.Precision]}, {"scalar", p.Scalar, m.Scalar},
			{"local frame", p.LocalBytes, m.Local},
		} {
			if part[i], err = need(t.name, t.x, t.r); err != nil {
				return estimate{}, err
			}
			terms[i] += part[i]
		}
		t := (max(part[0]+part[1], part[2]+part[3]) + part[4]) / p.Coverage
		if p.AloneDRAM > 0 {
			// A confined launch moves its DRAM bytes at the rate the
			// device recorded for its share, which already is the
			// time on that share: it is not divided by coverage.
			// Other work scales with the SMs it reaches.
			dram := p.DRAMBytes / p.AloneDRAM
			t = max(dram+part[1]/p.Coverage, (part[2]+part[3])/p.Coverage) + part[4]/p.Coverage
			terms[0] += dram * p.Coverage
		}
		times[pi], compute[pi] = t, (part[2]+part[3])/p.Coverage
		if !grouped[pi] {
			work += t
		}
	}
	// Each lane of a group runs its parts one after another on its own
	// share. Two lanes at once take as long as the slower, or as long
	// as their DRAM traffic takes at the bandwidth the device sustains
	// for the two, whichever is longer. A lane beside FMAs, or of FMAs
	// beside DRAM traffic, runs at the share of its alone rate the
	// device kept for it.
	for _, g := range f.Groups {
		slowest, err := groupTime(f, g, times, compute, m.Product)
		if err != nil {
			return estimate{}, err
		}
		work += g.Scale * slowest
	}
	if f.LaunchN > 1 {
		// One launch per candidate is the same floor on both sides of
		// every pair; only a difference in launch count needs the rate.
		if terms[5], err = need("launch floor", float64(f.LaunchN), m.LaunchFloor); err != nil {
			return estimate{}, err
		}
	}
	if b.SubmitGaps {
		// A launch whose record says how it follows the one before is
		// priced at the device's record for that kind of boundary; the
		// fitted gap covers only launches that do not say.
		if f.BoundaryMissing != "" {
			return estimate{}, fmt.Errorf("%w: no %s%s record for %s", ErrUnknown, FactLaunchNs, f.BoundaryMissing, m.Product)
		}
		gap, err := need("launch gap", float64(f.LaunchN-f.BoundaryN), m.Launch)
		if err != nil {
			return estimate{}, err
		}
		terms[5] += gap + f.BoundaryNs
	}
	mem, cpu := terms[0]+terms[1], terms[2]+terms[3]
	if mem+cpu == 0 {
		return estimate{}, fmt.Errorf("%w: no modelled work", ErrUnknown)
	}
	class := "scalar"
	switch {
	case mem >= cpu && terms[0] >= terms[1]:
		class = "dram"
	case mem >= cpu:
		class = "l2"
	case terms[2] >= terms[3]:
		class = "tensor"
	}
	if terms[4] > 0 {
		class += "+local"
	}
	switch {
	case f.Staged:
		class += "+staged"
	case len(f.Groups) > 0:
		class += "+overlap"
	}
	if b.SubmitGaps {
		class += "+gaps"
	}
	return estimate{feat: f, ns: work + terms[5], class: class}, nil
}

// compare returns the predicted time ratio of a over b and the pair's
// class, without consulting the bands.
func (m *Model) compare(d Decision, a, b Candidate) (ratio float64, class string, err error) {
	ratio, class, _, err = m.compareOn(d, a, b)
	return ratio, class, err
}

// compareOn is compare, and also returns the reported device facts the
// two candidates' features rest on.
func (m *Model) compareOn(d Decision, a, b Candidate) (ratio float64, class string, reported []string, err error) {
	if d.Device.Product != m.Product {
		return 0, "", nil, fmt.Errorf("%w: model is calibrated for %q, not %q", ErrUnknown, m.Product, d.Device.Product)
	}
	dev := LookupDeviceFacts(d.Device)
	fa, err := Extract(dev, a, m.AllowUnverified)
	if err != nil {
		return 0, "", nil, fmt.Errorf("%s: %w", a.Name, err)
	}
	fb, err := Extract(dev, b, m.AllowUnverified)
	if err != nil {
		return 0, "", nil, fmt.Errorf("%s: %w", b.Name, err)
	}
	reported = slices.Clone(fa.Reported)
	for _, r := range fb.Reported {
		if i, ok := slices.BinarySearch(reported, r); !ok {
			reported = slices.Insert(reported, i, r)
		}
	}
	if sameWork(d.Boundary, fa, fb) {
		// Nothing priced differs, so no rate is needed: only the share
		// of the device each grid reaches can separate them.
		// When the work is in several parts that reach different
		// shares, how much each part weighs takes the rates.
		switch depth, shares := depthRatio(fa, fb), sameShares(fa, fb); {
		case shares && fa.Depth == fb.Depth:
			return 1, "identical", reported, nil
		case shares:
			return depth, "depth", reported, nil
		case len(fa.Parts) != 1:
		case fa.Depth == fb.Depth:
			return fb.Coverage / fa.Coverage, "coverage", reported, nil
		default:
			return fb.Coverage / fa.Coverage * depth, "coverage|depth", reported, nil
		}
	}
	ea, err := m.estimate(d.Boundary, fa)
	if err != nil {
		return 0, "", nil, fmt.Errorf("%s: %w", a.Name, err)
	}
	eb, err := m.estimate(d.Boundary, fb)
	if err != nil {
		return 0, "", nil, fmt.Errorf("%s: %w", b.Name, err)
	}
	cs := []string{ea.class, eb.class}
	sort.Strings(cs)
	class = strings.Join(cs, "|")
	if !sameShares(fa, fb) {
		class += "|coverage"
	}
	if fa.Code != fb.Code || fa.Code == CodeOver {
		// Past the knee a kernel pays for its text in a way no rate
		// here describes, and a candidate whose text is not recorded
		// may be past it.
		class += "|code"
	}
	if fa.ColdLaunches != fb.ColdLaunches {
		class += "|cold"
	}
	if !slices.Equal(fa.Policy, fb.Policy) {
		// No rate prices a cache policy, so the predicted ratio leaves
		// it out; the band of such pairs is learned from such pairs.
		class += "|policy"
	}
	if fa.Depth != fb.Depth {
		// The rates price work, not how many warps share an SM while
		// doing it. The pair is set apart so its band is learned from
		// pairs that differ the same way.
		class += "|depth"
	}
	return ea.ns / eb.ns, class, reported, nil
}

// depthRatio returns the time ratio of x over y that their resident warps
// per SM would give if an SM's throughput grew in proportion to them. It
// is the most depth can do, not an expectation: an SM saturates, and
// work bound by memory does not speed up at all. It is 1 when either
// candidate has launches of different depth.
func depthRatio(x, y Features) float64 {
	if x.Depth == 0 || y.Depth == 0 {
		return 1
	}
	return y.Depth / x.Depth
}

// sameWork reports whether nothing the model prices differs between x and
// y. Launch boundaries count only when the timing boundary includes the
// time the device idles at them.
func sameWork(b Boundary, x, y Features) bool {
	if b.SubmitGaps && (x.BoundaryN != y.BoundaryN || x.BoundaryNs != y.BoundaryNs || x.BoundaryMissing != y.BoundaryMissing) {
		return false
	}
	if b.SubmitGaps && x.BodyTriggers+y.BodyTriggers > 0 {
		// Two triggers in a body need not sit at the same place.
		return false
	}
	if x.Code != y.Code || x.Code == CodeOver || x.ColdLaunches != y.ColdLaunches {
		return false
	}
	if !slices.Equal(x.Policy, y.Policy) {
		// A load that treats the caches differently is a different
		// kernel. That holds when only one record states a policy:
		// silence is not a statement that the loads are ordinary.
		return false
	}
	if len(x.Parts) != len(y.Parts) || x.LaunchN != y.LaunchN {
		return false
	}
	for i, p := range x.Parts {
		q := y.Parts[i]
		if p.DRAMBytes != q.DRAMBytes || p.L2Bytes != q.L2Bytes || p.Tensor != q.Tensor || p.Precision != q.Precision ||
			p.Scalar != q.Scalar || p.LocalBytes != q.LocalBytes {
			return false
		}
	}
	return x.Staged == y.Staged && slices.EqualFunc(x.Groups, y.Groups, Group.equal)
}

// sameShares reports whether the parts of x and y reach the same shares
// of the device, part for part.
func sameShares(x, y Features) bool {
	if len(x.Parts) != len(y.Parts) {
		return false
	}
	for i, p := range x.Parts {
		if p.Coverage != y.Parts[i].Coverage {
			return false
		}
	}
	return true
}

// Rank calls the pair (a, b) of d. Legality and memory are checked before
// anything is priced. Rank does not read samples.
func (m *Model) Rank(d Decision, a, b Candidate) Verdict {
	ratio, class, reported, err := m.compareOn(d, a, b)
	switch {
	case errors.Is(err, ErrIllegal):
		return Verdict{Call: Illegal, Reason: err.Error()}
	case err != nil:
		return Verdict{Call: Unknown, Reason: err.Error()}
	case class == "identical":
		return Verdict{Call: Benchmark, Ratio: 1, Class: class, Reason: "no modelled feature separates them", Reported: reported}
	}
	band, ok := m.Bands[class]
	if !ok || band.Pairs < MinBandPairs {
		return Verdict{Call: Unknown, Ratio: ratio, Class: class, Reported: reported,
			Reason: fmt.Sprintf("%d fit pairs of class %s; need %d to state a band", band.Pairs, class, MinBandPairs)}
	}
	v := Verdict{Ratio: ratio, Band: math.Exp(band.Log), Class: class, Reported: reported}
	switch {
	case math.Abs(math.Log(ratio)) <= band.Log:
		v.Call, v.Reason = Benchmark, "predicted ratio is inside the band"
	case ratio < 1:
		v.Call = PickFirst
	default:
		v.Call = PickSecond
	}
	return v
}

type arm struct {
	id   string
	d    Decision
	c    Candidate
	feat Features
	ns   float64 // median time at the decision's boundary

	// gaps reports whether ns holds time the device idled at launch
	// boundaries that no record prices. fit is ns without the time at
	// boundaries the device does have a record for.
	gaps bool
	fit  float64
}

// newArm returns the arm of c in d. A boundary that includes submission
// gaps does not keep an arm out of the fits when every launch says how
// it follows and the device records what that costs: the idle time is
// then known and is taken out.
func newArm(d Decision, c Candidate, f Features) arm {
	a := arm{id: d.ID + "/" + c.Name, d: d, c: c, feat: f, ns: c.MedianNs()}
	a.gaps, a.fit = d.Boundary.SubmitGaps, a.ns
	if a.gaps && f.BoundaryN == f.LaunchN && f.BoundaryMissing == "" && f.BoundaryNs < a.ns {
		a.gaps, a.fit = false, a.ns-f.BoundaryNs
	}
	return a
}

// Calibrate builds a model for product from the fit candidates of ds.
// Held-out candidates are not read. Rates cudaroofline has measured for
// the product are used as they stand; the rest are fitted:
//
//   - L2 and scalar rates (and DRAM or tensor without a device record) are
//     ceilings, the fastest rate any fit candidate without a local frame
//     achieved;
//   - the launch floor is the shortest device time per launch any fit
//     candidate achieved;
//   - the local-frame rate is the median residual per frame byte;
//   - the launch gap is the median residual per launch where the
//     boundary includes submission gaps.
//
// A candidate timed at a boundary that includes submission gaps is kept
// out of every fit but the last, unless each of its launches says how it
// follows the one before and the device records what that costs. The
// recorded time is then taken out and the candidate is fitted like one
// timed without gaps.
//
// Rates are fitted only on candidates priced as one part; a candidate
// whose launches each record their own work is priced by the rates, not
// used to find them.
//
// A rate no fit candidate exercises stays unknown.
func Calibrate(product string, ds []Decision, allowUnverified bool) *Model {
	m := &Model{Product: product, AllowUnverified: allowUnverified, Bands: make(map[string]Band)}
	var arms []arm
	for _, d := range ds {
		if d.Device.Product != product {
			continue
		}
		dev := LookupDeviceFacts(d.Device)
		m.DRAM, m.Tensor = dev.DRAM, dev.Tensor
		for _, c := range d.Candidates {
			if c.Split != Fit {
				continue
			}
			f, err := Extract(dev, c, allowUnverified)
			if err != nil {
				continue
			}
			arms = append(arms, newArm(d, c, f))
		}
	}
	ceiling := func(r *Rate, name string, x func(Features) float64) {
		best, who := math.Inf(1), ""
		for _, a := range arms {
			if len(a.feat.Parts) != 1 || a.gaps || a.feat.LocalBytes > 0 || x(a.feat) == 0 {
				continue
			}
			if v := a.fit * a.feat.Coverage / x(a.feat); v < best {
				best, who = v, a.id
			}
		}
		switch {
		case who == "":
		case !r.known():
			*r = Rate{NsPerUnit: best, Basis: CorpusFit, Note: "fastest fit candidate: " + who}
		case best < r.NsPerUnit:
			m.Refuted = append(m.Refuted, fmt.Sprintf("%s ceiling: %s ran %.2fx faster (%s)", name, who, r.NsPerUnit/best, r.Note))
		}
	}
	ceiling(&m.DRAM, "DRAM", func(f Features) float64 {
		if f.L2Bytes > 0 {
			return 0 // mixed traffic says nothing about either rate alone
		}
		return f.DRAMBytes
	})
	ceiling(&m.L2, "L2", func(f Features) float64 {
		if f.DRAMBytes > f.L2Bytes/16 {
			return 0
		}
		return f.L2Bytes
	})
	for prec, r := range m.Tensor {
		// A measured rate is checked against the corpus, not replaced.
		ceiling(&r, string(prec), func(f Features) float64 {
			if f.Precision != prec {
				return 0
			}
			return f.Tensor
		})
	}
	ceiling(&m.Scalar, "scalar", func(f Features) float64 { return f.Scalar })
	for _, a := range arms {
		if v := a.fit / float64(a.feat.LaunchN); !a.gaps && (!m.LaunchFloor.known() || v < m.LaunchFloor.NsPerUnit) {
			m.LaunchFloor = Rate{NsPerUnit: v, Basis: CorpusFit, Note: "shortest fit launch: " + a.id}
		}
	}
	floor := func(f Features) float64 {
		if f.LaunchN > 1 {
			return float64(f.LaunchN) * m.LaunchFloor.NsPerUnit
		}
		return 0
	}

	body := func(f Features) float64 {
		return max(f.DRAMBytes*m.DRAM.NsPerUnit+f.L2Bytes*m.L2.NsPerUnit, f.Tensor*m.Tensor[f.Precision].NsPerUnit+f.Scalar*m.Scalar.NsPerUnit)
	}
	residual := func(r *Rate, name string, use func(arm) bool, per func(arm) float64) {
		var vs []float64
		for _, a := range arms {
			if use(a) {
				vs = append(vs, per(a))
			}
		}
		if len(vs) == 0 {
			return
		}
		sort.Float64s(vs)
		*r = Rate{NsPerUnit: max(0, vs[len(vs)/2]), Basis: CorpusFit, Note: fmt.Sprintf("median residual of %d fit candidates per %s", len(vs), name)}
	}
	residual(&m.Local, "frame byte",
		func(a arm) bool { return len(a.feat.Parts) == 1 && !a.gaps && a.feat.LocalBytes > 0 },
		func(a arm) float64 { return ((a.fit-floor(a.feat))*a.feat.Coverage - body(a.feat)) / a.feat.LocalBytes })
	residual(&m.Launch, "launch",
		func(a arm) bool {
			return len(a.feat.Parts) == 1 && a.gaps && a.feat.LaunchN > 0 && a.feat.BoundaryN == 0
		},
		func(a arm) float64 {
			return (a.ns - floor(a.feat) - (body(a.feat)+a.feat.LocalBytes*m.Local.NsPerUnit)/a.feat.Coverage) / float64(a.feat.LaunchN)
		})

	for i, a := range arms {
		for _, b := range arms[i+1:] {
			if a.d.ID != b.d.ID {
				continue
			}
			ratio, class, err := m.compare(a.d, a.c, b.c)
			if err != nil {
				continue
			}
			measured := a.ns / b.ns
			if class == "identical" {
				m.Blind = max(m.Blind, measured, 1/measured)
				continue
			}
			band := m.Bands[class]
			band.Log = max(band.Log, math.Abs(math.Log(measured/ratio)))
			band.Pairs++
			m.Bands[class] = band
		}
	}
	return m
}

// groupTime returns the time g's lanes take at once, from each part's
// time on its own share and the FLOPs' share of it.
//
// A lane of FMAs beside DRAM traffic, or one of DRAM traffic beside
// FMAs, runs at the share of its alone rate the device kept for it
// (g.Beside). Two lanes that both move DRAM bytes take as long as the
// slower, or as long as their DRAM bytes take at the bandwidth the
// device sustains for the two (g.DRAM), whichever is longer, unless one
// lane is bound by its FLOPs. Then it is the FMA side of g.Bound: it
// runs at its share, and the other lane, at its share, moves its own
// bytes and the FMA lane's at its own alone rate. That the DRAM lane's
// pool moves both lanes' bytes is an assumption; the records beside
// DRAM traffic hold FMAs that move no bytes.
func groupTime(f Features, g Group, times, compute []float64, product string) (float64, error) {
	if len(g.Lanes) == 1 {
		var t float64
		for _, i := range g.Lanes[0] {
			t += times[i]
		}
		return t, nil
	}
	var t, flops, dramT, bytes [2]float64
	for j, lane := range g.Lanes {
		for _, i := range lane {
			p := f.Parts[i]
			t[j] += times[i]
			if p.DRAMBytes > 0 {
				flops[j] += compute[i]
				dramT[j] += p.DRAMBytes / p.AloneDRAM
				bytes[j] += p.DRAMBytes
			}
		}
	}
	boundPart := func(j int) error {
		for _, i := range g.Lanes[j] {
			if f.Parts[i].DRAMBytes == 0 {
				continue
			}
			if c, d := compute[i], f.Parts[i].DRAMBytes/f.Parts[i].AloneDRAM; c > d {
				return fmt.Errorf("%w: %s is bound by its FLOPs (%.0f ns against %.0f ns of DRAM traffic) in %s", ErrUnknown, f.Parts[i].Kernel, c, d, g.Name)
			}
		}
		return fmt.Errorf("%w: lane %d is bound by its FLOPs (%.0f ns against %.0f ns of DRAM traffic) in %s", ErrUnknown, j, flops[j], dramT[j], g.Name)
	}
	if g.Beside != nil {
		for j := range g.Lanes {
			if flops[j] > 0 && boundPartAny(f, g.Lanes[j], compute) {
				// The DRAM lane's record is of a DRAM-bound launch.
				return 0, fmt.Errorf("%w; the records beside FMAs hold DRAM-bound launches", boundPart(j))
			}
		}
		return max(t[0]/g.Beside[0], t[1]/g.Beside[1]), nil
	}
	bound := [2]bool{flops[0] > dramT[0], flops[1] > dramT[1]}
	switch {
	case bound[0] && bound[1]:
		return 0, fmt.Errorf("%w; so is the other lane, and no record holds compute beside compute", boundPart(0))
	case bound[0] || bound[1]:
		c := 0
		if bound[1] {
			c = 1
		}
		d := 1 - c
		shares := g.Bound[c]
		if shares == nil {
			return 0, fmt.Errorf("%w; %s", boundPart(c), g.why[1+c])
		}
		rate := bytes[d] / dramT[d] // the DRAM lane's own alone rate
		return max(t[c]/shares[c], (t[d]+bytes[c]/rate)/shares[d]), nil
	}
	for j := range g.Lanes {
		if boundPartAny(f, g.Lanes[j], compute) {
			// The pair record is of DRAM-bound launches.
			return 0, fmt.Errorf("%w; the pair record holds DRAM-bound launches", boundPart(j))
		}
	}
	if g.DRAM <= 0 {
		return 0, fmt.Errorf("%w: %s", ErrUnknown, g.why[0])
	}
	return max(t[0], t[1], (bytes[0]+bytes[1])/g.DRAM), nil
}

// boundPartAny reports whether a part of lane that moves DRAM bytes is
// bound by its FLOPs.
func boundPartAny(f Features, lane []int, compute []float64) bool {
	return slices.ContainsFunc(lane, func(i int) bool {
		p := f.Parts[i]
		return p.DRAMBytes > 0 && compute[i] > p.DRAMBytes/p.AloneDRAM
	})
}
