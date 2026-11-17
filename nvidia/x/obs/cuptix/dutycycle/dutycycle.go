package dutycycle

import (
	"errors"
	"fmt"
	"math"
	"time"
)

// Source is the CUDA C duty-cycle kernel:
//
//	duty_mma(u64 *start, u64 window_ns, u64 period_ns, u64 busy_ns, float *sink)
//
// *start must be zero before the launch; the first block to run stores
// %globaltimer there, and every block times its window and its periods from
// it. Launch at most as many blocks as are resident at once, so that none
// starts after the window ends.
const Source = `
__device__ __forceinline__ unsigned long long globaltimer() {
	unsigned long long t;
	asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
	return t;
}

__device__ __forceinline__ void mma16816(float& d0, float& d1, float& d2, float& d3,
		unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0, unsigned b1) {
	asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
		"{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
		: "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
		: "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

extern "C" __global__ void duty_mma(unsigned long long* start, unsigned long long window_ns,
		unsigned long long period_ns, unsigned long long busy_ns, float* sink) {
	__shared__ unsigned long long t0;
	if (threadIdx.x == 0) {
		atomicCAS(start, 0ull, globaltimer());
		t0 = *(volatile unsigned long long*)start;
	}
	__syncthreads();
	const unsigned long long end = t0 + window_ns;
	// 1.0 in each half of every register: the products are exact and the
	// sums grow by 16 per step, far from overflow in any window.
	const unsigned one = 0x3c003c00u;
	float d[4][4] = {};
	for (;;) {
		// One timer read per warp, so that every lane takes the same branch
		// and mma.sync stays converged.
		unsigned long long now = __shfl_sync(0xffffffffu, globaltimer(), 0);
		if (now >= end) {
			break;
		}
		unsigned long long phase = (now - t0) % period_ns;
		if (phase < busy_ns) {
			// A busy step overruns busy_ns by up to its own length, so it
			// is kept short: 16 MMAs per warp, well under a microsecond
			// with 16 warps per SM, against a period of tens.
#pragma unroll
			for (int i = 0; i < 4; i++) {
#pragma unroll
				for (int c = 0; c < 4; c++) {
					mma16816(d[c][0], d[c][1], d[c][2], d[c][3], one, one, one, one, one, one);
				}
			}
		} else {
			unsigned long long left = period_ns - phase;
			__nanosleep(left < 1000ull ? (unsigned)left : 1000u);
		}
	}
	float acc = 0;
#pragma unroll
	for (int c = 0; c < 4; c++) {
		acc += d[c][0] + d[c][1] + d[c][2] + d[c][3];
	}
	if (acc < 0) {
		sink[0] = acc;
	}
}
`

// KernelName is the name of the kernel in [Source].
const KernelName = "duty_mma"

// A Schedule sets the kernel's duty cycle: busy for Busy of every Period,
// for Window in all.
type Schedule struct {
	Window time.Duration
	Period time.Duration
	Busy   time.Duration
}

// Fraction returns the share of the window the kernel keeps the tensor
// pipes busy.
func (s Schedule) Fraction() float64 {
	return float64(s.Busy) / float64(s.Period)
}

// Validate reports whether s is a schedule the kernel can run and a
// sampler can resolve: a period of at least 2µs, a busy time within it,
// and a window of at least 1000 periods.
func (s Schedule) Validate() error {
	if s.Period < 2*time.Microsecond {
		return fmt.Errorf("dutycycle: period %v below 2µs", s.Period)
	}
	if s.Busy < 0 || s.Busy > s.Period {
		return fmt.Errorf("dutycycle: busy %v outside period %v", s.Busy, s.Period)
	}
	if s.Window < 1000*s.Period {
		return fmt.Errorf("dutycycle: window %v below 1000 periods of %v", s.Window, s.Period)
	}
	return nil
}

// Schedules returns one schedule per fraction, sharing window and period.
func Schedules(window, period time.Duration, fractions ...float64) ([]Schedule, error) {
	out := make([]Schedule, 0, len(fractions))
	for _, f := range fractions {
		if f < 0 || f > 1 || math.IsNaN(f) {
			return nil, fmt.Errorf("dutycycle: fraction %v outside [0, 1]", f)
		}
		s := Schedule{Window: window, Period: period, Busy: time.Duration(math.Round(f * float64(period)))}
		if err := s.Validate(); err != nil {
			return nil, err
		}
		out = append(out, s)
	}
	return out, nil
}

// An Interval is one counter sample over [Start, End) on the sampler's
// clock.
type Interval struct {
	Start, End uint64
	Value      float64
}

// Mean returns the mean value of the samples that lie wholly inside
// [from, to), and how many there were. It fails if there are none, or if a
// sample it would average is not finite.
func Mean(samples []Interval, from, to uint64) (float64, int, error) {
	sum, n := 0.0, 0
	for _, s := range samples {
		if s.Start < from || s.End > to || s.End <= s.Start {
			continue
		}
		if math.IsNaN(s.Value) || math.IsInf(s.Value, 0) {
			return 0, 0, fmt.Errorf("dutycycle: sample [%d, %d) reads %v", s.Start, s.End, s.Value)
		}
		sum += s.Value
		n++
	}
	if n == 0 {
		return 0, 0, fmt.Errorf("dutycycle: no sample inside [%d, %d)", from, to)
	}
	return sum / float64(n), n, nil
}

// A Point is a counter's mean reading while the kernel ran at fraction Set.
type Point struct {
	Set      float64
	Measured float64
}

// A Tolerance bounds [Check]: each normalized reading must lie within Track
// of its set fraction, and an idle device must read at most Idle of the
// fraction-1 reading.
type Tolerance struct {
	Track float64
	Idle  float64
}

// DefaultTolerance is ±0.1 tracking and an idle reading below 5% of full.
var DefaultTolerance = Tolerance{Track: 0.1, Idle: 0.05}

// ErrNotTracking reports a counter reading that does not follow the duty
// cycle it was given.
var ErrNotTracking = errors.New("dutycycle: counter does not track the duty cycle")

// Check reports whether points, read with the kernel running, and idle,
// read with no kernel resident, track their set fractions within tol. It
// needs a point at fraction 1 to normalize by, and one at or below 0.5 so
// that a counter stuck near full cannot pass.
func Check(points []Point, idle float64, tol Tolerance) error {
	ref, low := -1.0, false
	for _, p := range points {
		if p.Set == 1 {
			ref = p.Measured
		}
		if p.Set <= 0.5 {
			low = true
		}
	}
	if ref < 0 {
		return errors.New("dutycycle: no point at fraction 1")
	}
	if !low {
		return errors.New("dutycycle: no point at or below fraction 0.5")
	}
	if ref <= 0 || math.IsNaN(ref) || math.IsInf(ref, 0) {
		return fmt.Errorf("%w: fraction 1 reads %v", ErrNotTracking, ref)
	}
	for _, p := range points {
		got := p.Measured / ref
		if math.IsNaN(got) || math.Abs(got-p.Set) > tol.Track {
			return fmt.Errorf("%w: fraction %.2f reads %.3f of full", ErrNotTracking, p.Set, got)
		}
	}
	if got := idle / ref; math.IsNaN(got) || got > tol.Idle || got < -tol.Idle {
		return fmt.Errorf("%w: idle device reads %.3f of full", ErrNotTracking, got)
	}
	return nil
}
