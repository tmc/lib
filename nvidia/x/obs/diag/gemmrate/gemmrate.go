package gemmrate

import (
	"errors"
	"fmt"
	"math"
	"slices"
)

// Precisions of a [Config].
const (
	BF16  = "bf16"  // BF16 inputs
	FP8   = "fp8"   // FP8 E4M3 inputs
	NVFP4 = "nvfp4" // FP4 E2M1 inputs with a UE4M3 scale per 16 elements of K
)

// ErrUnsupported reports that the device or library cannot run the
// configured product. A caller records it as unsupported, not as a rate.
var ErrUnsupported = errors.New("unsupported")

// Config describes a measurement.
//
// The product is D = op(A)*B with op(A) M by K and B K by N, column-major,
// A stored transposed (the TN layout cuBLASLt requires for FP8 and NVFP4
// and uses here for every precision). D is BF16.
type Config struct {
	M, N, K   int
	Precision string // BF16, FP8 or NVFP4
	Runs      int    // timed calls
	Warmup    int    // untimed calls before the first timed one
	// Ring is the number of distinct A and B buffers the calls cycle
	// through, so that consecutive calls do not find their inputs in L2.
	// 1 reuses one pair for every call.
	Ring int
}

func (c Config) validate() error {
	switch c.Precision {
	case BF16, FP8, NVFP4:
	default:
		return fmt.Errorf("unknown precision %q", c.Precision)
	}
	if c.M <= 0 || c.N <= 0 || c.K <= 0 {
		return fmt.Errorf("shape %dx%dx%d not positive", c.M, c.N, c.K)
	}
	if c.Precision == FP8 && (c.M%16 != 0 || c.N%16 != 0 || c.K%16 != 0) {
		return fmt.Errorf("fp8 shape %dx%dx%d not a multiple of 16", c.M, c.N, c.K)
	}
	if c.Precision == NVFP4 && (c.M%32 != 0 || c.N%32 != 0 || c.K%32 != 0) {
		return fmt.Errorf("nvfp4 shape %dx%dx%d not a multiple of 32", c.M, c.N, c.K)
	}
	if c.Runs < 1 {
		return fmt.Errorf("runs %d < 1", c.Runs)
	}
	if c.Warmup < 0 {
		return fmt.Errorf("warmup %d < 0", c.Warmup)
	}
	if c.Ring < 1 {
		return fmt.Errorf("ring %d < 1", c.Ring)
	}
	return nil
}

// inputBytes returns the size of one A and one B, with their block scales.
func (c Config) inputBytes() int {
	switch c.Precision {
	case FP8:
		return c.K * (c.M + c.N)
	case NVFP4:
		return c.K*(c.M+c.N)/2 + scaleBytes(c.M, c.K) + scaleBytes(c.N, c.K)
	}
	return 2 * c.K * (c.M + c.N)
}

// flops returns the floating-point operations of one call.
func (c Config) flops() float64 {
	return 2 * float64(c.M) * float64(c.N) * float64(c.K)
}

// Result is a measurement.
type Result struct {
	Config
	// Device is the name the driver reports for the device.
	Device string
	// Method describes what was timed and how.
	Method string
	// TFLOPS holds one rate per timed call, in call order.
	TFLOPS []float64
	// Median, Min and Max summarize TFLOPS.
	Median, Min, Max float64
	// Algorithm describes the algorithm cuBLASLt's heuristic chose.
	Algorithm string
	// SMClockNote says what is known of the SM clock during the runs.
	SMClockNote string `json:",omitempty"`
}

// Summarize returns the median, minimum and maximum of rates. The median of
// an even count is the mean of the middle two. It returns an error if rates
// is empty or holds a rate that is not positive and finite.
func Summarize(rates []float64) (median, min, max float64, err error) {
	if len(rates) == 0 {
		return 0, 0, 0, errors.New("no rates")
	}
	for i, r := range rates {
		if !(r > 0) || math.IsInf(r, 0) {
			return 0, 0, 0, fmt.Errorf("rate %d is %v, not positive and finite", i, r)
		}
	}
	s := slices.Clone(rates)
	slices.Sort(s)
	n := len(s)
	median = s[n/2]
	if n%2 == 0 {
		median = (s[n/2-1] + s[n/2]) / 2
	}
	return median, s[0], s[n-1], nil
}
