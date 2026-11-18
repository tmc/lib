package cudatimer

import (
	_ "embed"
	"errors"
	"fmt"
	"math"
	"math/bits"
	"slices"
)

// Source is the device side of the probes. Compile it with cudaphase.h
// (ikettrace.PhaseHeader) available as a header.
//
//go:embed cudatimer.cu
var Source string

// Tear kernels, in the order of their modes.
var TearKernels = []string{
	"timer_tear_gt64",       // one 64-bit read of %globaltimer
	"timer_tear_gtsplit",    // %globaltimer_lo, then %globaltimer_hi
	"timer_tear_gtretry",    // hi, lo, hi, retried until the two hi agree
	"timer_tear_gtdelayed",  // lo, a delay, then hi: a positive control
	"timer_tear_clocksplit", // %clock, then %clock_hi
	"timer_tear_clock64",    // one 64-bit read of %clock64
}

// Layout of the device rows, matching cudatimer.cu.
const (
	TearWindow = 16             // reads kept around the first change of the high word
	TearRow    = 8 + TearWindow // uint64 values per tear reader
	ReleaseRow = 4              // uint64 values per block per release
	PingRow    = 4              // uint64 values per block per round
)

// Steps summarizes consecutive reads of one counter. Add each reader's
// reads separately; deltas never cross readers.
type Steps struct {
	Readers    int
	Deltas     int            // consecutive pairs
	Zero       int            // pairs that read the same value
	Backward   int            // pairs whose second read is lower
	MinNonzero uint64         // smallest forward step, 0 if none
	GCD        uint64         // GCD of the forward steps
	Align      uint64         // largest power of two dividing every value read; 0 if every value was 0
	Hist       map[uint64]int // forward steps by size
	or         uint64
}

// Add adds one reader's reads, in the order it read them.
func (s *Steps) Add(reads []uint64) {
	s.Readers++
	if s.Hist == nil {
		s.Hist = make(map[uint64]int)
	}
	for i, v := range reads {
		s.or |= v
		if i == 0 {
			continue
		}
		s.Deltas++
		p := reads[i-1]
		switch {
		case v == p:
			s.Zero++
		case v < p:
			s.Backward++
		default:
			d := v - p
			s.Hist[d]++
			s.GCD = gcd(s.GCD, d)
			if s.MinNonzero == 0 || d < s.MinNonzero {
				s.MinNonzero = d
			}
		}
	}
	if s.or != 0 {
		s.Align = 1 << bits.TrailingZeros64(s.or)
	}
}

// Tick returns the counter's tick: the step every forward step is a
// multiple of. It is resolved only if some reads repeated, so the reader
// sampled faster than the counter moved, the smallest step equals the GCD,
// and no step went backward. Otherwise the smallest step bounds the tick
// from above and the error says why.
func (s *Steps) Tick() (uint64, error) {
	switch {
	case s.Deltas == 0:
		return 0, errors.New("no steps")
	case s.Backward > 0:
		return 0, fmt.Errorf("%d of %d steps went backward", s.Backward, s.Deltas)
	case s.MinNonzero == 0:
		return 0, errors.New("counter never moved")
	case s.Zero == 0:
		return 0, fmt.Errorf("no repeated reads: tick unresolved, at most %d", s.MinNonzero)
	case s.MinNonzero != s.GCD:
		return 0, fmt.Errorf("smallest step %d is not the GCD %d of the steps", s.MinNonzero, s.GCD)
	}
	return s.GCD, nil
}

func gcd(a, b uint64) uint64 {
	for b != 0 {
		a, b = b, a%b
	}
	return a
}

// A Tear is one reader's row from a timer_tear_* kernel.
type Tear struct {
	Reads     uint64
	Backward  uint64 // reads lower than the read before them
	Wrapped   bool   // the high word changed during the run
	FirstPrev uint64 // the first backward step, from FirstPrev to FirstCur
	FirstCur  uint64
	MaxBack   uint64   // the largest backward step
	SM        int      // smid, or -1 if the row was never written
	Window    []uint64 // reads around the first change of the high word
}

// DecodeTears splits a tear kernel's output into readers.
func DecodeTears(buf []uint64) ([]Tear, error) {
	if len(buf)%TearRow != 0 {
		return nil, fmt.Errorf("tear buffer of %d values is not a multiple of %d", len(buf), TearRow)
	}
	var ts []Tear
	for r := range slices.Chunk(buf, TearRow) {
		kept := r[7]
		if kept > TearWindow {
			return nil, fmt.Errorf("reader %d kept %d reads, more than %d", len(ts), kept, TearWindow)
		}
		ts = append(ts, Tear{
			Reads: r[0], Backward: r[1], Wrapped: r[2] != 0,
			FirstPrev: r[3], FirstCur: r[4], MaxBack: r[5],
			SM:     int(r[6]) - 1,
			Window: slices.Clone(r[8 : 8+kept]),
		})
	}
	return ts, nil
}

// TearSummary counts tears over readers.
type TearSummary struct {
	Readers    int    // rows written
	Wrapped    int    // readers whose high word changed: the denominator
	Torn       int    // wrapped readers that stepped backward
	Backward   uint64 // backward steps over all readers
	Reads      uint64
	WindowTorn int // wrapped readers whose kept window steps backward
	Unwrapped  int // readers that never saw the high word change; excluded
}

// SummarizeTears counts the readers that saw the high word change and,
// of those, the ones that stepped backward, from the device's own count
// and, independently, from the window of reads it kept.
func SummarizeTears(ts []Tear) TearSummary {
	var s TearSummary
	for _, t := range ts {
		if t.SM < 0 {
			continue
		}
		s.Readers++
		s.Reads += t.Reads
		if !t.Wrapped {
			s.Unwrapped++
			continue
		}
		s.Wrapped++
		s.Backward += t.Backward
		if t.Backward > 0 {
			s.Torn++
		}
		var w Steps
		w.Add(t.Window)
		if w.Backward > 0 {
			s.WindowTorn++
		}
	}
	return s
}

// SeriesGHz returns the clock rate, in cycles per nanosecond, between
// consecutive (cycles, nanoseconds) samples. Samples are pairs in a flat
// slice; a pair of zeros ends the series.
func SeriesGHz(series []uint64) []float64 {
	var ghz []float64
	for i := 2; i+1 < len(series); i += 2 {
		c0, t0, c1, t1 := series[i-2], series[i-1], series[i], series[i+1]
		if c1 == 0 && t1 == 0 {
			break
		}
		if t1 > t0 && c1 > c0 {
			ghz = append(ghz, float64(c1-c0)/float64(t1-t0))
		}
	}
	return ghz
}

// An Exchange is one ping-pong round between a reference SM and a peer:
// the reference reads T1 and sends, the peer reads T2 on receipt and
// replies, and the reference reads T3 on receipt.
type Exchange struct{ T1, T2, T3 uint64 }

// An Offset is the NTP estimate of a peer's timer minus the reference's.
// The true offset lies within Bound of Offset.
type Offset struct {
	Offset float64 // nanoseconds
	Bound  float64 // half the round trip of the best round, plus one tick
	RTT    uint64  // round trip of the best round
	Rounds int
}

// Contains reports whether the true offset can be x.
func (o Offset) Contains(x float64) bool { return math.Abs(o.Offset-x) <= o.Bound }

// EstimateOffset estimates a peer's offset from the round with the
// shortest round trip. The peer's T2 lies between T1 and T3 on the
// reference's clock, so offset = T2 - (T1+T3)/2 within (T3-T1)/2; a read
// quantized to tick moves each bound by up to one tick.
func EstimateOffset(ex []Exchange, tick uint64) (Offset, error) {
	best := -1
	for i, e := range ex {
		if e.T3 < e.T1 {
			return Offset{}, fmt.Errorf("round %d: reply read %d before send read %d", i, e.T3, e.T1)
		}
		if best < 0 || e.T3-e.T1 < ex[best].T3-ex[best].T1 {
			best = i
		}
	}
	if best < 0 {
		return Offset{}, errors.New("no exchanges")
	}
	e := ex[best]
	rtt := e.T3 - e.T1
	return Offset{
		Offset: float64(e.T2) - (float64(e.T1)+float64(e.T3))/2,
		Bound:  float64(rtt)/2 + float64(tick),
		RTT:    rtt,
		Rounds: len(ex),
	}, nil
}

// DecodePings splits timer_pingpong output for blocks blocks of rounds
// rounds into each peer's exchanges and every block's smid. Block 0 is
// the reference; its exchanges are nil. The 48-bit times the device sends
// are not used: rows hold full reads.
func DecodePings(buf []uint64, blocks, rounds int) ([][]Exchange, []int, error) {
	if blocks <= 0 || rounds <= 0 || len(buf) != blocks*rounds*PingRow {
		return nil, nil, fmt.Errorf("ping buffer of %d values is not %d blocks x %d rounds", len(buf), blocks, rounds)
	}
	ex := make([][]Exchange, blocks)
	sm := make([]int, blocks)
	sm[0] = int(buf[3]) - 1
	for k := 1; k < blocks; k++ {
		for r := range rounds {
			row := buf[(k*rounds+r)*PingRow:]
			ex[k] = append(ex[k], Exchange{T1: row[0], T2: row[1], T3: row[2]})
			sm[k] = int(row[3]) - 1
		}
	}
	return ex, sm, nil
}

// A Release is one release's first reads, by block.
type Release struct {
	First    []uint64 // warp 0's read, by block
	Second   []uint64 // warp 1's read, by block
	SM       []int    // smid, by block
	Releaser int      // block that set the flag
}

// DecodeReleases splits timer_release output for blocks blocks.
func DecodeReleases(buf []uint64, blocks int) ([]Release, error) {
	if blocks <= 0 || len(buf)%(blocks*ReleaseRow) != 0 {
		return nil, fmt.Errorf("release buffer of %d values is not a multiple of %d blocks", len(buf), blocks)
	}
	var rs []Release
	for it := range slices.Chunk(buf, blocks*ReleaseRow) {
		r := Release{Releaser: -1}
		for b := range blocks {
			row := it[b*ReleaseRow : (b+1)*ReleaseRow]
			r.First = append(r.First, row[0])
			r.Second = append(r.Second, row[1])
			r.SM = append(r.SM, int(row[2])-1)
			if row[3] != 0 {
				if r.Releaser >= 0 {
					return nil, fmt.Errorf("release %d: blocks %d and %d both released", len(rs), r.Releaser, b)
				}
				r.Releaser = b
			}
		}
		if r.Releaser < 0 {
			return nil, fmt.Errorf("release %d: no block released", len(rs))
		}
		rs = append(rs, r)
	}
	return rs, nil
}

// ReleaseSummary describes first reads after each release, in nanoseconds.
type ReleaseSummary struct {
	Releases int
	SMs      int         // distinct SMs that read
	Spread   []float64   // per release: latest minus earliest warp 0 read, releaser excluded
	Floor    []float64   // per release: largest |warp 1 - warp 0| within one block
	late     [][]float64 // per release, by block: warp 0 read minus the median; NaN for the releaser
}

// LateBy returns block b's median lateness over the releases it did not
// release: its warp 0 read minus the median warp 0 read of the
// non-releasing blocks.
func (s ReleaseSummary) LateBy(b int) float64 {
	var v []float64
	for _, l := range s.late {
		if b < len(l) && !math.IsNaN(l[b]) {
			v = append(v, l[b])
		}
	}
	return Median(v)
}

// SummarizeReleases measures each release's spread, excluding the block
// that released (it reads the flag it wrote, not one it polled), and the
// floor from two warps of the same block, which share an SM and so share
// any timer offset.
func SummarizeReleases(rs []Release) ReleaseSummary {
	s := ReleaseSummary{Releases: len(rs)}
	sms := make(map[int]bool)
	for _, r := range rs {
		var firsts []float64
		lo, hi := uint64(math.MaxUint64), uint64(0)
		floor := 0.0
		for b, t := range r.First {
			sms[r.SM[b]] = true
			floor = max(floor, math.Abs(float64(r.Second[b])-float64(t)))
			if b == r.Releaser {
				continue
			}
			lo, hi = min(lo, t), max(hi, t)
			firsts = append(firsts, float64(t))
		}
		s.Spread = append(s.Spread, float64(hi-lo))
		s.Floor = append(s.Floor, floor)
		med := Median(firsts)
		late := make([]float64, len(r.First))
		for b, t := range r.First {
			late[b] = float64(t) - med
			if b == r.Releaser {
				late[b] = math.NaN()
			}
		}
		s.late = append(s.late, late)
	}
	s.SMs = len(sms)
	return s
}

// Median returns the median of v, the mean of the middle two for an even
// count, or NaN for none. It does not modify v.
func Median(v []float64) float64 {
	if len(v) == 0 {
		return math.NaN()
	}
	s := slices.Sorted(slices.Values(v))
	n := len(s)
	if n%2 == 1 {
		return s[n/2]
	}
	return (s[n/2-1] + s[n/2]) / 2
}
