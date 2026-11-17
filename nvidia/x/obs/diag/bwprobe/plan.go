package bwprobe

import (
	"fmt"
	"slices"
	"strings"
)

// Work a launch does, for [Part.Work].
const (
	WorkDRAM = "dram" // bw_copy over a working set several times the L2 size
	WorkL2   = "l2"   // bw_copy over a working set well under the L2 size
	WorkFMA  = "fma"  // bw_fma: registers only
)

// Ways a launch is kept to some of the device's SMs, for [Part.Restrict].
const (
	ByGrid  = "grid"  // one block per SM, as many blocks as SMs
	ByGreen = "green" // a green context of whole pool units, one block per SM it holds
)

// Kinds of arm.
const (
	KindAlone = "alone" // one launch
	KindPair  = "pair"  // two launches on disjoint green contexts, sharing a window
	KindAA    = "aa"    // an alone arm again, under another name

	// KindStreams is n DRAM copies at once, each in its own green
	// context, the contexts together holding every group.
	KindStreams = "streams"
)

// A Part is one launch of an arm.
type Part struct {
	Work     string `json:"work"`
	Restrict string `json:"restrict"`
	SMs      int    `json:"sms"`             // blocks, and SMs the launch may use
	Units    int    `json:"units,omitempty"` // green: pool units of the context
}

// An Arm is one configuration the probe times.
type Arm struct {
	Name  string `json:"name"`
	Kind  string `json:"kind"`
	Parts []Part `json:"parts"` // one, two for a pair, or one per share

	// Check arms only: what the buffers hold, the pool units by index,
	// and the window, which overrides the run's.
	Fill     string `json:"fill,omitempty"`
	Pool     []int  `json:"pool,omitempty"`
	WindowNS uint64 `json:"window_ns,omitempty"`

	// Owned and mix arms only: the chunks of each block's slice (for
	// bw_stream, the columns of each region of it), and the passes over
	// it before a block stops, 0 for until the deadline.
	SliceChunks uint64 `json:"slice_chunks,omitempty"`
	Passes      uint64 `json:"passes,omitempty"`

	// Stream arms only: the bytes between a lane's loads.
	StrideBytes uint64 `json:"stride_bytes,omitempty"`

	// Shape arms only: the blocks that sit side by side in each region,
	// and the blocks of the launch per SM it may use.
	Group       uint64 `json:"group,omitempty"`
	BlocksPerSM int    `json:"blocks_per_sm,omitempty"`
}

// AloneName returns the name of the alone arm of p.
func AloneName(p Part) string {
	return fmt.Sprintf("%s/%s/%s/%d", KindAlone, p.Restrict, p.Work, p.SMs)
}

// PairName returns the name of the pair arm of a and b.
func PairName(a, b Part) string {
	return fmt.Sprintf("%s/%s+%s/%d+%d", KindPair, a.Work, b.Work, a.SMs, b.SMs)
}

// StreamsName returns the name of the streams arm of the given parts.
func StreamsName(parts []Part) string {
	sms := make([]string, len(parts))
	for i, p := range parts {
		sms[i] = fmt.Sprint(p.SMs)
	}
	return fmt.Sprintf("%s/%s/%s", KindStreams, WorkDRAM, strings.Join(sms, "+"))
}

// Splits returns every way to divide units into shares of whole units,
// each as its shares' sizes in non-increasing order, in order of the
// number of shares and then from the most even split down.
func Splits(units int) [][]int {
	var out [][]int
	var rec func(left, most int, cur []int)
	rec = func(left, most int, cur []int) {
		if left == 0 {
			out = append(out, slices.Clone(cur))
			return
		}
		for k := min(left, most); k >= 1; k-- {
			rec(left-k, k, append(cur, k))
		}
	}
	rec(units, units, nil)
	slices.SortStableFunc(out, func(a, b []int) int {
		if len(a) != len(b) {
			return len(a) - len(b)
		}
		return slices.Max(a) - slices.Max(b)
	})
	return out
}

// GridSMs returns the SM counts the grid arms use on a device of sms SMs
// pooled in units of unit SMs: 1, 2 and 4, then every multiple of the
// unit, then sms.
func GridSMs(sms, unit int) []int {
	var out []int
	for _, n := range []int{1, 2, 4} {
		if n < unit && n <= sms {
			out = append(out, n)
		}
	}
	for n := unit; n < sms; n += unit {
		out = append(out, n)
	}
	out = append(out, sms)
	slices.Sort(out)
	return slices.Compact(out)
}

// Plan returns the arms for a device of sms SMs whose green contexts are
// built from units of unit SMs, of which there are units:
//
//   - DRAM-bound copy alone, by grid at each of [GridSMs], and by green
//     context at every whole number of units;
//   - L2-resident copy and register-only multiply-adds alone in green
//     contexts of 1 to units-1 units;
//   - an A/A arm: the DRAM copy by grid on every SM again;
//   - for every split of the units into k and units-k, a pair of the
//     DRAM copy with each of the DRAM copy, the L2 copy and the
//     multiply-adds, the other launch on the k units;
//   - for every way to divide all the units into shares ([Splits]), the
//     DRAM copy on each share at once.
func Plan(sms, unit, units int) ([]Arm, error) {
	if sms < 2 || unit < 1 || units < 2 || unit*units > sms {
		return nil, fmt.Errorf("plan: %d SMs in %d units of %d", sms, units, unit)
	}
	var arms []Arm
	alone := func(p Part) {
		arms = append(arms, Arm{Name: AloneName(p), Kind: KindAlone, Parts: []Part{p}})
	}
	green := func(work string, k int) Part {
		return Part{Work: work, Restrict: ByGreen, SMs: k * unit, Units: k}
	}
	for _, n := range GridSMs(sms, unit) {
		alone(Part{Work: WorkDRAM, Restrict: ByGrid, SMs: n})
	}
	for k := 1; k <= units; k++ {
		alone(green(WorkDRAM, k))
	}
	for _, w := range []string{WorkL2, WorkFMA} {
		for k := 1; k < units; k++ {
			alone(green(w, k))
		}
	}
	all := Part{Work: WorkDRAM, Restrict: ByGrid, SMs: sms}
	arms = append(arms, Arm{Name: KindAA + strings.TrimPrefix(AloneName(all), KindAlone), Kind: KindAA, Parts: []Part{all}})
	for _, w := range []string{WorkDRAM, WorkL2, WorkFMA} {
		for k := 1; k < units; k++ {
			a, b := green(w, k), green(WorkDRAM, units-k)
			arms = append(arms, Arm{Name: PairName(a, b), Kind: KindPair, Parts: []Part{a, b}})
		}
	}
	for _, split := range Splits(units) {
		var parts []Part
		for _, k := range split {
			parts = append(parts, green(WorkDRAM, k))
		}
		arms = append(arms, Arm{Name: StreamsName(parts), Kind: KindStreams, Parts: parts})
	}
	return arms, nil
}

// Order returns the order in which process p runs the arms: forward and
// then backward in even processes, backward and then forward in odd ones,
// so that every arm runs once in each half and the halves mirror.
func Order(arms []Arm, p int) []Arm {
	fwd := slices.Clone(arms)
	rev := slices.Clone(arms)
	slices.Reverse(rev)
	if p%2 == 1 {
		fwd, rev = rev, fwd
	}
	return append(fwd, rev...)
}
