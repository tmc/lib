package ikettrace

import (
	"bufio"
	"cmp"
	"errors"
	"fmt"
	"io"
	"math"
	"slices"
	"sort"
)

const (
	// DefaultCalibrationSamples is the default number of bracketed host-device
	// clock readings K collected by MeasureClockCalibration and MeasureDeviceClock.
	DefaultCalibrationSamples = 32

	// DefaultMinFitSpanNs is the minimum host time span (2 seconds) required
	// across calibration samples to estimate Scale via linear regression rather
	// than fixing Scale=1.0 and folding clock drift into UncertaintyNs.
	DefaultMinFitSpanNs uint64 = 2_000_000_000

	// DefaultMaxDriftPpm is the conservative clock frequency drift bound
	// (100 ppm) folded into UncertaintyNs when calibration samples span less
	// than MinFitSpanNs.
	DefaultMaxDriftPpm = 100.0

	// DefaultRawDriftFloorPPM is the smallest bound (0.5 ppm) a
	// [ClockTimeline] puts on the device %globaltimer rate against host
	// CLOCK_MONOTONIC_RAW, however well the anchors fit it. On the GB10 the
	// two agree to 0.03 ppm.
	DefaultRawDriftFloorPPM = 0.5

	// DefaultRecalibrationIntervalNs is how often a [ClockSession] asks for
	// a new calibration (5 seconds).
	DefaultRecalibrationIntervalNs uint64 = 5_000_000_000

	// DefaultMaxSessionCalibrations is how many calibrations a
	// [ClockSession] keeps before dropping the oldest.
	DefaultMaxSessionCalibrations = 128
)

var (
	// ErrCausalStitchViolation reports that a calibrated device kernel or IKET
	// stage violates host-device causal ordering beyond calibration uncertainty
	// (for example, a host launch span ends after the kernel it launched starts,
	// or a device kernel ends after host stream synchronization returns).
	ErrCausalStitchViolation = errors.New("iket: host-device causal stitch violation")

	// ErrUnresolvedGap reports that a derived host-device gap is smaller than
	// the calibration uncertainty_ns and therefore cannot be reported as a
	// resolved duration.
	ErrUnresolvedGap = errors.New("iket: host-device gap smaller than calibration uncertainty")
)

// ClockCalibration maps device %globaltimer timestamps to host CLOCK_MONOTONIC
// nanoseconds:
//
//	hostNs = BaseHostNs + (deviceTs - DeviceBaseNs) * Scale
//
// where BaseHostNs is DeviceBaseNs + OffsetNs when OffsetNs != 0, and
// HostBaseNs otherwise.
//
// UncertaintyNs bounds the calibration error at HostBaseNs (half the minimum
// host-device-host round trip plus one device %globaltimer tick, plus bounded
// drift across the sample window when Scale is not fit over a multi-second
// window). The host clock keeps drifting against %globaltimer after the
// calibration: NTP slews CLOCK_MONOTONIC by tens of ppm. DriftBoundPPM bounds
// that rate, and [ClockCalibration.UncertaintyAtNs] grows the bound with the
// host time elapsed since HostBaseNs. Any derived host-device gap smaller than
// the uncertainty must be treated as unresolved via [ClockCalibration.ResolveGapNs].
type ClockCalibration struct {
	Rank                int     `json:"rank"`
	HostBaseNs          uint64  `json:"host_base_ns"`
	DeviceBaseNs        uint64  `json:"device_base_ns"`
	OffsetNs            int64   `json:"offset_ns"`
	UncertaintyNs       uint64  `json:"uncertainty_ns"`
	Scale               float64 `json:"scale"`
	TimerTickNs         uint64  `json:"timer_tick_ns,omitempty"`
	MinRoundTripNs      uint64  `json:"min_round_trip_ns,omitempty"`
	Samples             int     `json:"samples,omitempty"`
	SpanNs              uint64  `json:"span_ns,omitempty"`
	DriftFitted         bool    `json:"drift_fitted,omitempty"`
	FittedScale         float64 `json:"fitted_scale,omitempty"`
	FittedDriftPPM      float64 `json:"fitted_drift_ppm,omitempty"`
	DriftUncertaintyPPM float64 `json:"drift_uncertainty_ppm,omitempty"`
	DriftUnresolved     bool    `json:"drift_unresolved,omitempty"`
	DriftBoundPPM       float64 `json:"drift_bound_ppm,omitempty"`

	// RawBaseNs is the host CLOCK_MONOTONIC_RAW reading paired with
	// HostBaseNs, within RawPairErrNs. It is zero when the samples carried
	// no raw readings.
	RawBaseNs    uint64 `json:"raw_base_ns,omitempty"`
	RawPairErrNs uint64 `json:"raw_pair_err_ns,omitempty"`
	// RawScale is the fitted CLOCK_MONOTONIC_RAW nanoseconds per device
	// tick, and RawDriftBoundPPM bounds its error. Both are set only by
	// [ClockTimeline.At] once the anchors span MinFitSpanNs.
	RawScale         float64 `json:"raw_scale,omitempty"`
	RawDriftBoundPPM float64 `json:"raw_drift_bound_ppm,omitempty"`
}

// Validate checks that c has a non-negative rank and a finite, non-negative scale.
func (c ClockCalibration) Validate() error {
	if c.Rank < 0 {
		return fmt.Errorf("iket: negative calibration rank %d", c.Rank)
	}
	if math.IsNaN(c.Scale) || math.IsInf(c.Scale, 0) || c.Scale < 0 {
		return fmt.Errorf("iket: invalid clock calibration scale %v", c.Scale)
	}
	return nil
}

// EffectiveScale returns c.Scale, or 1.0 when c.Scale == 0.
func (c ClockCalibration) EffectiveScale() float64 {
	if c.Scale == 0 || math.IsNaN(c.Scale) || math.IsInf(c.Scale, 0) {
		return 1.0
	}
	return c.Scale
}

// EffectiveOffsetNs returns the signed host-minus-device offset in nanoseconds
// at DeviceBaseNs. When OffsetNs is explicitly set, it takes precedence so
// callers and perturbation tests can adjust OffsetNs directly; otherwise it is
// derived as int64(HostBaseNs) - int64(DeviceBaseNs).
func (c ClockCalibration) EffectiveOffsetNs() int64 {
	if c.OffsetNs != 0 {
		return c.OffsetNs
	}
	return int64(c.HostBaseNs) - int64(c.DeviceBaseNs)
}

func (c ClockCalibration) effectiveHostBaseNs() (uint64, int64) {
	if c.OffsetNs != 0 {
		baseSigned := int64(c.DeviceBaseNs) + c.OffsetNs
		if baseSigned < 0 {
			return 0, baseSigned
		}
		return uint64(baseSigned), baseSigned
	}
	return c.HostBaseNs, int64(c.HostBaseNs)
}

// UncertaintyAtNs returns the uncertainty of a timestamp mapped to host time
// hostNs: UncertaintyNs plus DriftBoundPPM times the host time between
// HostBaseNs and hostNs, in either direction. When DriftBoundPPM is zero it
// returns UncertaintyNs.
func (c ClockCalibration) UncertaintyAtNs(hostNs uint64) uint64 {
	if c.DriftBoundPPM <= 0 || hostNs == 0 {
		return c.UncertaintyNs
	}
	base, _ := c.effectiveHostBaseNs()
	driftNs := math.Ceil(float64(absDiffU64(hostNs, base)) * c.DriftBoundPPM / 1e6)
	return c.UncertaintyNs + uint64(driftNs)
}

// UncertaintyFrom returns the uncertainty of a timestamp mapped to host time
// h.MonoNs, using h's raw reading to measure the host clock's slew since the
// anchor instead of budgeting for it.
//
// When both c and h have raw readings, the mapping error at h is the
// measured |Δraw*Scale/RawScale - Δmono| between the anchor and h, plus
// RawDriftBoundPPM of Δraw for the device rate against the raw clock.
// UncertaintyFrom returns UncertaintyNs plus those and the pairing errors
// h.ErrNs and RawPairErrNs. Until a [ClockTimeline] has fitted RawScale, it
// takes RawScale as 1 and budgets DriftBoundPPM for the device rate: the
// budget then covers the device oscillator alone, not the oscillator plus
// whatever slew NTP applies. Without raw readings it returns
// UncertaintyAtNs(h.MonoNs).
func (c ClockCalibration) UncertaintyFrom(h HostInstant) uint64 {
	if c.RawBaseNs == 0 || h.RawNs == 0 || h.MonoNs == 0 {
		return c.UncertaintyAtNs(h.MonoNs)
	}
	rawScale, rawBound := c.RawScale, c.RawDriftBoundPPM
	if rawScale <= 0 || rawBound <= 0 {
		rawScale, rawBound = 1, c.DriftBoundPPM
	}
	base, _ := c.effectiveHostBaseNs()
	dRaw := float64(int64(h.RawNs - c.RawBaseNs))
	dMono := float64(int64(h.MonoNs - base))
	measured := math.Abs(dRaw*c.EffectiveScale()/rawScale - dMono)
	rate := math.Abs(dRaw) * rawBound / 1e6
	return c.UncertaintyNs + uint64(math.Ceil(measured+rate)) + h.ErrNs + c.RawPairErrNs
}

// MapTimestamp converts a device %globaltimer timestamp into calibrated host
// CLOCK_MONOTONIC nanoseconds. When Scale == 0 and all base/offset fields are
// zero, deviceTs is returned unchanged.
func (c ClockCalibration) MapTimestamp(deviceTs uint64) uint64 {
	if c.Scale == 0 && c.HostBaseNs == 0 && c.DeviceBaseNs == 0 && c.OffsetNs == 0 {
		return deviceTs
	}
	scale := c.EffectiveScale()
	hostBaseU, hostBaseSigned := c.effectiveHostBaseNs()
	if c.OffsetNs != 0 && hostBaseSigned < 0 {
		delta := float64(int64(deviceTs)-int64(c.DeviceBaseNs)) * scale
		mapped := float64(hostBaseSigned) + delta
		if mapped <= 0 {
			return 0
		}
		return uint64(math.Round(mapped))
	}
	if deviceTs >= c.DeviceBaseNs {
		diff := deviceTs - c.DeviceBaseNs
		if scale == 1.0 {
			return hostBaseU + diff
		}
		return hostBaseU + uint64(math.Round(float64(diff)*scale))
	}
	diff := c.DeviceBaseNs - deviceTs
	var scaled uint64
	if scale == 1.0 {
		scaled = diff
	} else {
		scaled = uint64(math.Round(float64(diff) * scale))
	}
	if scaled >= hostBaseU {
		return 0
	}
	return hostBaseU - scaled
}

// SessionSpanAttrs returns the canonical session-span attribute key/value pairs
// describing this clock calibration and its uncertainty_ns.
func (c ClockCalibration) SessionSpanAttrs() map[string]any {
	hostBase, _ := c.effectiveHostBaseNs()
	attrs := map[string]any{
		"clock.rank":           c.Rank,
		"clock.offset_ns":      c.EffectiveOffsetNs(),
		"clock.uncertainty_ns": int64(c.UncertaintyNs),
		"clock.scale":          c.EffectiveScale(),
		"clock.host_base_ns":   int64(hostBase),
		"clock.device_base_ns": int64(c.DeviceBaseNs),
		"offset_ns":            c.EffectiveOffsetNs(),
		"uncertainty_ns":       int64(c.UncertaintyNs),
	}
	if c.TimerTickNs > 0 {
		attrs["clock.timer_tick_ns"] = int64(c.TimerTickNs)
	}
	if c.MinRoundTripNs > 0 {
		attrs["clock.min_rtt_ns"] = int64(c.MinRoundTripNs)
	}
	if c.Samples > 0 {
		attrs["clock.samples"] = c.Samples
	}
	return attrs
}

// ApplyToSessionAttrs copies c.SessionSpanAttrs() onto dst.
func (c ClockCalibration) ApplyToSessionAttrs(dst map[string]any) {
	if dst == nil {
		return
	}
	for k, v := range c.SessionSpanAttrs() {
		dst[k] = v
	}
}

// WithOffsetPerturbation returns a copy of c with OffsetNs shifted by deltaNs.
func (c ClockCalibration) WithOffsetPerturbation(deltaNs int64) ClockCalibration {
	out := c
	out.OffsetNs = c.EffectiveOffsetNs() + deltaNs
	return out
}

// HostDeviceGap represents a derived time gap between a host CLOCK_MONOTONIC
// timestamp and a calibrated device %globaltimer timestamp.
//
// Any gap smaller than UncertaintyNs (or with UncertaintyNs == 0) is marked
// Unresolved = true with DurationNs = 0 so sub-uncertainty gaps are never
// reported as resolved numbers.
type HostDeviceGap struct {
	RawGapNs      int64  `json:"-"`
	DurationNs    uint64 `json:"duration_ns,omitempty"`
	UncertaintyNs uint64 `json:"uncertainty_ns"`
	Unresolved    bool   `json:"unresolved"`
}

// Value returns the resolved gap duration in nanoseconds, or ErrUnresolvedGap
// if the gap is smaller than calibration uncertainty_ns.
func (g HostDeviceGap) Value() (uint64, error) {
	if g.Unresolved {
		return 0, fmt.Errorf("%w: raw gap %d ns < uncertainty %d ns", ErrUnresolvedGap, g.RawGapNs, g.UncertaintyNs)
	}
	return g.DurationNs, nil
}

// ApplyAttrs writes the gap's resolution status and uncertainty onto attrs
// under prefix. When Unresolved is true, prefix+"_ns" is omitted so an
// unresolved host-device gap is never reported as a number.
func (g HostDeviceGap) ApplyAttrs(attrs map[string]any, prefix string) {
	if attrs == nil || prefix == "" {
		return
	}
	attrs[prefix+"_unresolved"] = g.Unresolved
	attrs[prefix+"_uncertainty_ns"] = int64(g.UncertaintyNs)
	if !g.Unresolved {
		attrs[prefix+"_ns"] = int64(g.DurationNs)
	} else {
		delete(attrs, prefix+"_ns")
	}
}

// ResolveGapNs classifies a signed host-device gap against c.UncertaintyNs.
// If gapNs < 0, c.UncertaintyNs == 0, or uint64(gapNs) < c.UncertaintyNs, the
// returned HostDeviceGap has Unresolved = true and DurationNs = 0.
func (c ClockCalibration) ResolveGapNs(gapNs int64) HostDeviceGap {
	return resolveGapNs(gapNs, c.UncertaintyNs)
}

func resolveGapNs(gapNs int64, u uint64) HostDeviceGap {
	if u == 0 || gapNs < 0 || uint64(gapNs) < u {
		return HostDeviceGap{
			RawGapNs:      gapNs,
			DurationNs:    0,
			UncertaintyNs: u,
			Unresolved:    true,
		}
	}
	return HostDeviceGap{
		RawGapNs:      gapNs,
		DurationNs:    uint64(gapNs),
		UncertaintyNs: u,
		Unresolved:    false,
	}
}

// ResolveHostToDeviceGap computes the gap from hostNs to calibratedDeviceNs
// (or maps deviceTick if calibratedDeviceNs is in the uncalibrated device domain)
// and marks it unresolved when smaller than c.UncertaintyAtNs(hostNs).
func (c ClockCalibration) ResolveHostToDeviceGap(hostNs, calibratedDeviceNs uint64) HostDeviceGap {
	return c.resolveHostToDeviceGap(hostNs, calibratedDeviceNs, c.UncertaintyAtNs(hostNs))
}

func (c ClockCalibration) resolveHostToDeviceGap(hostNs, calibratedDeviceNs, u uint64) HostDeviceGap {
	devHostNs := calibratedDeviceNs
	if c.EffectiveOffsetNs() > 0 && calibratedDeviceNs < hostNs/2 {
		devHostNs = c.MapTimestamp(calibratedDeviceNs)
	}
	return resolveGapNs(int64(devHostNs)-int64(hostNs), u)
}

// ResolveDeviceToHostGap computes the gap from calibratedDeviceNs to hostNs
// (or maps deviceTick if calibratedDeviceNs is in the uncalibrated device domain)
// and marks it unresolved when smaller than c.UncertaintyAtNs(hostNs).
func (c ClockCalibration) ResolveDeviceToHostGap(calibratedDeviceNs, hostNs uint64) HostDeviceGap {
	return c.resolveDeviceToHostGap(calibratedDeviceNs, hostNs, c.UncertaintyAtNs(hostNs))
}

func (c ClockCalibration) resolveDeviceToHostGap(calibratedDeviceNs, hostNs, u uint64) HostDeviceGap {
	devHostNs := calibratedDeviceNs
	if c.EffectiveOffsetNs() > 0 && calibratedDeviceNs < hostNs/2 {
		devHostNs = c.MapTimestamp(calibratedDeviceNs)
	}
	return resolveGapNs(int64(hostNs)-int64(devHostNs), u)
}

// ClockSample is one host-bracketed device %globaltimer reading.
// HostStartNs (or HostBeforeNs) and HostEndNs (or HostAfterNs) are host
// CLOCK_MONOTONIC readings taken immediately before launching and immediately
// after synchronizing a tiny kernel that writes %globaltimer to DeviceTick.
// HostRawStartNs and HostRawEndNs, when set, are CLOCK_MONOTONIC_RAW
// readings taken just after the first and just before the second
// CLOCK_MONOTONIC reading.
type ClockSample struct {
	HostStartNs    uint64 `json:"host_start_ns"`
	HostBeforeNs   uint64 `json:"-"`
	DeviceTick     uint64 `json:"device_tick"`
	HostEndNs      uint64 `json:"host_end_ns"`
	HostAfterNs    uint64 `json:"-"`
	HostRawStartNs uint64 `json:"host_raw_start_ns,omitempty"`
	HostRawEndNs   uint64 `json:"host_raw_end_ns,omitempty"`
}

func (s ClockSample) startNs() uint64 {
	if s.HostStartNs != 0 {
		return s.HostStartNs
	}
	return s.HostBeforeNs
}

func (s ClockSample) endNs() uint64 {
	if s.HostEndNs != 0 {
		return s.HostEndNs
	}
	return s.HostAfterNs
}

// RoundTripNs returns the host bracket duration HostEndNs - HostStartNs.
func (s ClockSample) RoundTripNs() uint64 {
	start, end := s.startNs(), s.endNs()
	if end <= start {
		return 0
	}
	return end - start
}

// MidHostNs returns the midpoint of the host bracket [HostStartNs, HostEndNs].
func (s ClockSample) MidHostNs() uint64 {
	return s.startNs() + s.RoundTripNs()/2
}

// CalibrationConfig configures MeasureClockCalibration, MeasureDeviceClock,
// and CalibrateFromSamples.
type CalibrationConfig struct {
	// Rank is the GPU rank or device ordinal.
	Rank int
	// Samples is the number of bracketed readings K to collect. When <= 0,
	// DefaultCalibrationSamples (32) is used.
	Samples int
	// TimerTickNs is the device %globaltimer tick resolution in nanoseconds
	// (32 ns on Hopper/Blackwell, 1024 ns on Ada/L4). When 0,
	// DefaultGlobalTimerToleranceNs (1000 ns) is used.
	TimerTickNs uint64
	// MinFitSpanNs is the minimum host time span across samples required to
	// fit Scale via linear regression. When 0, DefaultMinFitSpanNs (2s) is used.
	MinFitSpanNs uint64
	// MaxDriftPpm is the clock drift bound in parts per million. It is
	// folded into UncertaintyNs when the sample span is shorter than
	// MinFitSpanNs, and it is the calibration's DriftBoundPPM, the rate at
	// which uncertainty grows with host time elapsed since the calibration.
	// When <= 0, DefaultMaxDriftPpm (100 ppm) is used.
	MaxDriftPpm float64
	// RawDriftFloorPPM is the smallest bound a ClockTimeline puts on the
	// device rate against CLOCK_MONOTONIC_RAW. When <= 0,
	// DefaultRawDriftFloorPPM (0.5 ppm) is used.
	RawDriftFloorPPM float64
}

func calGCDU64(a, b uint64) uint64 {
	for b != 0 {
		a, b = b, a%b
	}
	return a
}

// ResolveTickQuantumFromTimestamps derives the hardware %globaltimer tick
// quantum (such as 32 ns on Hopper/Blackwell/GB10 or 1,024 ns on Ada/L4) from a
// sequence of raw single-SM device timestamps via [SummarizeGlobalTimerDeltas].
// It returns 0 if timestamps does not contain enough non-zero deltas.
func ResolveTickQuantumFromTimestamps(timestamps []uint64) uint64 {
	minD, p50D, _, _, hist := SummarizeGlobalTimerDeltas(timestamps)
	if minD == 0 || len(hist) == 0 {
		return 0
	}
	var gcd uint64
	for d := range hist {
		if d <= 16384 {
			gcd = calGCDU64(gcd, d)
		}
	}
	if gcd == 0 {
		for d := range hist {
			gcd = calGCDU64(gcd, d)
		}
	}
	isPow2Tick := func(q uint64) bool {
		return q >= 1 && q <= 4096 && (q&(q-1)) == 0
	}
	if isPow2Tick(gcd) && minD <= 4*gcd {
		return gcd
	}
	if isPow2Tick(minD) {
		return minD
	}
	if isPow2Tick(p50D) {
		return p50D
	}
	for q := uint64(32); q <= 4096; q <<= 1 {
		if absDiffU64(minD, q)*16 <= q {
			return q
		}
	}
	if gcd > 0 {
		return gcd
	}
	return minD
}

func (cfg CalibrationConfig) withDefaults() CalibrationConfig {
	if cfg.Samples <= 0 {
		cfg.Samples = DefaultCalibrationSamples
	}
	if cfg.MinFitSpanNs < DefaultMinFitSpanNs {
		cfg.MinFitSpanNs = DefaultMinFitSpanNs
	}
	if cfg.MaxDriftPpm <= 0 {
		cfg.MaxDriftPpm = DefaultMaxDriftPpm
	}
	if cfg.RawDriftFloorPPM <= 0 {
		cfg.RawDriftFloorPPM = DefaultRawDriftFloorPPM
	}
	return cfg
}

// CalibrateFromSamples computes a ClockCalibration from K host-bracketed
// %globaltimer samples. It selects the minimum-round-trip sample for the base
// offset, computes uncertainty_ns as half the best round trip plus 1 timer
// tick, and estimates scale from a linear fit over the low-RTT samples only
// when the sample window spans at least cfg.MinFitSpanNs (>= 2 seconds). When
// the window is shorter than MinFitSpanNs (e.g., a 32 ms window), DriftFitted
// is false, DriftUnresolved is true, Scale is fixed to 1.0, and bounded clock
// drift is folded into uncertainty_ns. When the window is >= MinFitSpanNs, the
// fitted slope's endpoint confidence interval (+/-DriftUncertaintyPPM) is
// computed; if that interval contains 0 ppm, DriftUnresolved is true and Scale
// remains 1.0.
func CalibrateFromSamples(samples []ClockSample, cfg CalibrationConfig) (ClockCalibration, error) {
	cfg = cfg.withDefaults()
	if cfg.Rank < 0 {
		return ClockCalibration{}, fmt.Errorf("iket: negative calibration rank %d", cfg.Rank)
	}
	if len(samples) == 0 {
		return ClockCalibration{}, errors.New("iket: clock calibration requires at least one sample")
	}
	if cfg.TimerTickNs == 0 {
		ticks := make([]uint64, len(samples))
		for i, s := range samples {
			ticks[i] = s.DeviceTick
		}
		if q := ResolveTickQuantumFromTimestamps(ticks); q >= 1 && q <= 4096 && (q&(q-1)) == 0 {
			cfg.TimerTickNs = q
		} else {
			cfg.TimerTickNs = DefaultGlobalTimerToleranceNs
		}
	}

	bestIdx := 0
	var minRTT uint64
	var minMidHost, maxMidHost uint64

	for i, s := range samples {
		start, end := s.startNs(), s.endNs()
		if start == 0 || end == 0 {
			return ClockCalibration{}, fmt.Errorf("iket: sample[%d] has zero host timestamp (%d..%d)", i, start, end)
		}
		if end < start {
			return ClockCalibration{}, fmt.Errorf("iket: sample[%d] inverted host bracket end %d < start %d", i, end, start)
		}
		if s.DeviceTick == 0 {
			return ClockCalibration{}, fmt.Errorf("iket: sample[%d] has zero device %s tick", i, "%globaltimer")
		}
		if (s.HostRawStartNs == 0) != (s.HostRawEndNs == 0) || s.HostRawEndNs < s.HostRawStartNs {
			return ClockCalibration{}, fmt.Errorf("iket: sample[%d] has invalid raw bracket %d..%d", i, s.HostRawStartNs, s.HostRawEndNs)
		}
		rtt := s.RoundTripNs()
		mid := s.MidHostNs()
		if i == 0 || rtt < minRTT {
			bestIdx = i
			minRTT = rtt
		}
		if i == 0 || mid < minMidHost {
			minMidHost = mid
		}
		if i == 0 || mid > maxMidHost {
			maxMidHost = mid
		}
	}

	best := samples[bestIdx]
	hostBaseNs := best.MidHostNs()
	deviceBaseNs := best.DeviceTick
	offsetNs := int64(hostBaseNs) - int64(deviceBaseNs)

	// Base endpoint uncertainty_ns = ceil(minRTT / 2) + 1 timer tick.
	halfBestRTT := (minRTT + 1) / 2
	baseUncertaintyNs := halfBestRTT + cfg.TimerTickNs
	uncertaintyNs := baseUncertaintyNs

	spanNs := maxMidHost - minMidHost
	scale := 1.0
	var (
		driftFitted         bool
		fittedScale         float64
		fittedDriftPPM      float64
		driftUncertaintyPPM float64
		driftUnresolved     = true
	)
	if spanNs > 0 {
		driftUncertaintyPPM = 2.0 * float64(baseUncertaintyNs) * 1e6 / float64(spanNs)
	}

	if len(samples) >= 2 && spanNs >= cfg.MinFitSpanNs {
		fitScale, ok := fitLowRTTSamples(samples, minRTT)
		if ok {
			driftFitted = true
			fittedScale = fitScale
			fittedDriftPPM = (fitScale - 1.0) * 1e6
			if math.Abs(fittedDriftPPM) > driftUncertaintyPPM {
				driftUnresolved = false
				scale = fitScale
			}
		} else {
			driftNs := uint64(math.Ceil(float64(spanNs) * cfg.MaxDriftPpm / 1e6))
			uncertaintyNs += driftNs
		}
	} else if spanNs > 0 {
		driftNs := uint64(math.Ceil(float64(spanNs) * cfg.MaxDriftPpm / 1e6))
		uncertaintyNs += driftNs
	}

	cal := ClockCalibration{
		Rank:                cfg.Rank,
		HostBaseNs:          hostBaseNs,
		DeviceBaseNs:        deviceBaseNs,
		OffsetNs:            offsetNs,
		UncertaintyNs:       uncertaintyNs,
		Scale:               scale,
		TimerTickNs:         cfg.TimerTickNs,
		MinRoundTripNs:      minRTT,
		Samples:             len(samples),
		SpanNs:              spanNs,
		DriftFitted:         driftFitted,
		FittedScale:         fittedScale,
		FittedDriftPPM:      fittedDriftPPM,
		DriftUncertaintyPPM: driftUncertaintyPPM,
		DriftUnresolved:     driftUnresolved,
		DriftBoundPPM:       cfg.MaxDriftPpm,
	}
	if best.HostRawStartNs != 0 {
		// The raw bracket nests inside the monotonic one, so the two
		// midpoints differ by at most half the difference in length.
		inner := best.HostRawEndNs - best.HostRawStartNs
		cal.RawBaseNs = best.HostRawStartNs + inner/2
		cal.RawPairErrNs = (minRTT-min(inner, minRTT)+1)/2 + 1
	}
	if err := cal.Validate(); err != nil {
		return ClockCalibration{}, err
	}
	return cal, nil
}

func fitLowRTTSamples(samples []ClockSample, minRTT uint64) (float64, bool) {
	// Retain samples whose round-trip time is within 2x of minRTT (or at least
	// the lower half of samples sorted by RTT) so scheduling spikes do not skew
	// the slope estimate.
	rtts := make([]uint64, len(samples))
	for i, s := range samples {
		rtts[i] = s.RoundTripNs()
	}
	sortedRTTs := append([]uint64(nil), rtts...)
	sort.Slice(sortedRTTs, func(i, j int) bool { return sortedRTTs[i] < sortedRTTs[j] })
	medianRTT := sortedRTTs[len(sortedRTTs)/2]
	threshold := max(minRTT*2, medianRTT)
	if minRTT == 0 {
		threshold = medianRTT
	}

	var kept []ClockSample
	for _, s := range samples {
		if s.RoundTripNs() <= threshold {
			kept = append(kept, s)
		}
	}
	if len(kept) < 2 {
		kept = samples
	}

	var meanDev, meanHost float64
	invN := 1.0 / float64(len(kept))
	for _, s := range kept {
		meanDev += float64(s.DeviceTick) * invN
		meanHost += float64(s.MidHostNs()) * invN
	}
	var num, den float64
	for _, s := range kept {
		dx := float64(s.DeviceTick) - meanDev
		dy := float64(s.MidHostNs()) - meanHost
		num += dx * dy
		den += dx * dx
	}
	if den <= 0 {
		return 1.0, false
	}
	slope := num / den
	if math.IsNaN(slope) || math.IsInf(slope, 0) || slope <= 0 {
		return 1.0, false
	}
	return slope, true
}

// HostInstant pairs a host CLOCK_MONOTONIC reading with a
// CLOCK_MONOTONIC_RAW reading taken within ErrNs of it.
type HostInstant struct {
	MonoNs uint64 `json:"mono_ns"`
	RawNs  uint64 `json:"raw_ns,omitempty"`
	ErrNs  uint64 `json:"err_ns,omitempty"`
}

// ReadHostInstant reads CLOCK_MONOTONIC, CLOCK_MONOTONIC_RAW and
// CLOCK_MONOTONIC again. MonoNs is the second monotonic reading, so it is
// no earlier than anything that finished before the call, and ErrNs is the
// time between the two monotonic readings.
func ReadHostInstant() (HostInstant, error) {
	m0, err := MonotonicNanos()
	if err != nil {
		return HostInstant{}, err
	}
	r, err := MonotonicRawNanos()
	if err != nil {
		return HostInstant{}, err
	}
	m1, err := MonotonicNanos()
	if err != nil {
		return HostInstant{}, err
	}
	return HostInstant{MonoNs: m1, RawNs: r, ErrNs: m1 - m0}, nil
}

// ClockTimeline combines calibrations of one device clock taken at different
// times in a session. When their anchors span at least MinFitSpanNs, it fits
// Scale against the host clock across the anchors, so the mapping follows the
// host clock rate (including NTP slew of CLOCK_MONOTONIC) instead of assuming
// Scale = 1.
//
// When every anchor also carries a CLOCK_MONOTONIC_RAW reading, it fits the
// device rate against the raw clock instead (RawScale), which NTP does not
// slew, and takes the slew from the raw and monotonic readings of adjacent
// anchors. [ClockCalibration.UncertaintyFrom] then measures the slew rather
// than budgeting for it.
//
// A fitted Scale reduces the mapping error but does not shrink the
// budget-based bound: the calibration returned by [ClockTimeline.At] still
// grows [ClockCalibration.UncertaintyAtNs] at DriftBoundPPM from its own
// anchor, because the host clock rate can change between calibrations.
type ClockTimeline struct {
	// Calibrations holds the anchors, sorted by host base time.
	Calibrations        []ClockCalibration
	SpanNs              uint64
	Scale               float64
	DriftFitted         bool
	FittedDriftPPM      float64
	DriftUncertaintyPPM float64
	// RawScale is the fitted CLOCK_MONOTONIC_RAW nanoseconds per device
	// tick, zero when unfitted. RawDriftBoundPPM bounds its error.
	RawScale         float64
	RawDriftBoundPPM float64
}

// NewClockTimeline returns a timeline over cals. Calibrations with a zero
// DriftBoundPPM get cfg.MaxDriftPpm (default 100 ppm).
func NewClockTimeline(cals []ClockCalibration, cfg CalibrationConfig) (*ClockTimeline, error) {
	cfg = cfg.withDefaults()
	if len(cals) == 0 {
		return nil, errors.New("iket: clock timeline requires at least one calibration")
	}
	tl := &ClockTimeline{Calibrations: slices.Clone(cals), Scale: 1}
	hasRaw := true
	for i := range tl.Calibrations {
		c := &tl.Calibrations[i]
		if err := c.Validate(); err != nil {
			return nil, fmt.Errorf("iket: clock timeline calibration %d: %w", i, err)
		}
		if c.DriftBoundPPM <= 0 {
			c.DriftBoundPPM = cfg.MaxDriftPpm
		}
		hasRaw = hasRaw && c.RawBaseNs != 0
	}
	slices.SortFunc(tl.Calibrations, func(a, b ClockCalibration) int {
		ha, _ := a.effectiveHostBaseNs()
		hb, _ := b.effectiveHostBaseNs()
		return cmp.Compare(ha, hb)
	})
	first, _ := tl.Calibrations[0].effectiveHostBaseNs()
	last, _ := tl.Calibrations[len(tl.Calibrations)-1].effectiveHostBaseNs()
	tl.SpanNs = last - first
	if len(tl.Calibrations) < 2 || tl.SpanNs < cfg.MinFitSpanNs {
		return tl, nil
	}

	var maxU uint64
	for _, c := range tl.Calibrations {
		maxU = max(maxU, c.UncertaintyNs)
	}
	tl.DriftUncertaintyPPM = 2 * float64(maxU) * 1e6 / float64(tl.SpanNs)
	if slope, ok := fitAnchorSlope(tl.Calibrations, func(c ClockCalibration) uint64 {
		h, _ := c.effectiveHostBaseNs()
		return h
	}); ok {
		tl.DriftFitted = true
		tl.FittedDriftPPM = (slope - 1) * 1e6
		if math.Abs(tl.FittedDriftPPM) > tl.DriftUncertaintyPPM {
			tl.Scale = slope
		}
	}
	if hasRaw {
		if slope, ok := fitAnchorSlope(tl.Calibrations, func(c ClockCalibration) uint64 { return c.RawBaseNs }); ok {
			tl.RawScale = slope
			tl.RawDriftBoundPPM = tl.DriftUncertaintyPPM + cfg.RawDriftFloorPPM
		}
	}
	return tl, nil
}

// fitAnchorSlope returns the least-squares slope of host(c) against
// c.DeviceBaseNs, centered on the first anchor to keep float64 precision.
func fitAnchorSlope(cals []ClockCalibration, host func(ClockCalibration) uint64) (float64, bool) {
	x0, y0 := cals[0].DeviceBaseNs, host(cals[0])
	n := float64(len(cals))
	var meanX, meanY float64
	for _, c := range cals {
		meanX += float64(int64(c.DeviceBaseNs-x0)) / n
		meanY += float64(int64(host(c)-y0)) / n
	}
	var num, den float64
	for _, c := range cals {
		dx := float64(int64(c.DeviceBaseNs-x0)) - meanX
		dy := float64(int64(host(c)-y0)) - meanY
		num += dx * dy
		den += dx * dx
	}
	if den <= 0 {
		return 0, false
	}
	slope := num / den
	if math.IsNaN(slope) || math.IsInf(slope, 0) || slope <= 0 {
		return 0, false
	}
	return slope, true
}

// At returns the calibration for a timestamp near host time hostNs: the
// anchor nearest hostNs, with the timeline's fitted Scale when the fit
// resolved a drift. With a raw fit, Scale is instead the slew between that
// anchor and its neighbor, measured on the host, times RawScale.
func (tl *ClockTimeline) At(hostNs uint64) ClockCalibration {
	best := 0
	var bestDist uint64
	for i, c := range tl.Calibrations {
		h, _ := c.effectiveHostBaseNs()
		if d := absDiffU64(hostNs, h); i == 0 || d < bestDist {
			best, bestDist = i, d
		}
	}
	c := tl.Calibrations[best]
	if tl.DriftFitted {
		c.DriftFitted = true
		c.FittedScale = 1 + tl.FittedDriftPPM/1e6
		c.FittedDriftPPM = tl.FittedDriftPPM
		c.DriftUncertaintyPPM = tl.DriftUncertaintyPPM
		c.DriftUnresolved = tl.Scale == 1
		c.Scale = tl.Scale
		c.SpanNs = tl.SpanNs
	}
	if tl.RawScale > 0 {
		nb := best - 1
		if best == 0 {
			nb = 1
		}
		a, b := tl.Calibrations[nb], tl.Calibrations[best]
		ha, _ := a.effectiveHostBaseNs()
		hb, _ := b.effectiveHostBaseNs()
		if dr := float64(int64(b.RawBaseNs - a.RawBaseNs)); dr != 0 {
			c.Scale = float64(int64(hb-ha)) / dr * tl.RawScale
		}
		c.RawScale = tl.RawScale
		c.RawDriftBoundPPM = tl.RawDriftBoundPPM
	}
	return c
}

// ClockSession keeps the calibrations of one device clock over a session and
// says when the next is due. Uncertainty grows from the nearest anchor, so
// recalibrating every IntervalNs keeps every timestamp within IntervalNs of
// one.
type ClockSession struct {
	// IntervalNs is the recalibration interval. When 0,
	// DefaultRecalibrationIntervalNs (5 s) is used.
	IntervalNs uint64
	// MaxCalibrations bounds the anchors kept; the oldest are dropped. When
	// <= 0, DefaultMaxSessionCalibrations (128) is used.
	MaxCalibrations int

	cfg  CalibrationConfig
	cals []ClockCalibration
	tl   *ClockTimeline
}

// NewClockSession returns an empty session whose timeline uses cfg.
func NewClockSession(cfg CalibrationConfig) *ClockSession {
	return &ClockSession{cfg: cfg}
}

// Due reports whether a calibration is due at host time hostNs: the session
// has none, or the latest is IntervalNs or more before hostNs. The second
// calibration is due after MinFitSpanNs instead, if that is sooner, so the
// timeline can fit rates early.
func (cs *ClockSession) Due(hostNs uint64) bool {
	if len(cs.cals) == 0 {
		return true
	}
	interval := cs.IntervalNs
	if interval == 0 {
		interval = DefaultRecalibrationIntervalNs
	}
	if len(cs.cals) == 1 {
		interval = min(interval, cs.cfg.withDefaults().MinFitSpanNs)
	}
	last, _ := cs.cals[len(cs.cals)-1].effectiveHostBaseNs()
	return hostNs >= last+interval
}

// Add adds cal to the session and refits its timeline.
func (cs *ClockSession) Add(cal ClockCalibration) error {
	limit := cs.MaxCalibrations
	if limit <= 0 {
		limit = DefaultMaxSessionCalibrations
	}
	cals := append(cs.cals, cal)
	if len(cals) > limit {
		cals = cals[len(cals)-limit:]
	}
	tl, err := NewClockTimeline(cals, cs.cfg)
	if err != nil {
		return fmt.Errorf("iket: clock session: %w", err)
	}
	cs.cals, cs.tl = tl.Calibrations, tl
	return nil
}

// Len returns the number of calibrations in the session.
func (cs *ClockSession) Len() int { return len(cs.cals) }

// At returns the calibration for host time hostNs, as [ClockTimeline.At]
// does. It reports false when the session has no calibrations.
func (cs *ClockSession) At(hostNs uint64) (ClockCalibration, bool) {
	if cs.tl == nil {
		return ClockCalibration{}, false
	}
	return cs.tl.At(hostNs), true
}

// MeasureClockCalibration invokes sampleFn K times (cfg.Samples, default 32)
// and computes a ClockCalibration from the collected host-bracketed samples.
func MeasureClockCalibration(cfg CalibrationConfig, sampleFn func() (ClockSample, error)) (ClockCalibration, error) {
	cfg = cfg.withDefaults()
	if sampleFn == nil {
		return ClockCalibration{}, errors.New("iket: nil clock sample function")
	}
	samples := make([]ClockSample, 0, cfg.Samples)
	for i := 0; i < cfg.Samples; i++ {
		s, err := sampleFn()
		if err != nil {
			return ClockCalibration{}, fmt.Errorf("iket: clock calibration sample %d: %w", i, err)
		}
		samples = append(samples, s)
	}
	return CalibrateFromSamples(samples, cfg)
}

// MeasureDeviceClock brackets K invocations of readDeviceTick with host
// CLOCK_MONOTONIC reads (via [MonotonicNanos]) and returns the resulting
// ClockCalibration.
func MeasureDeviceClock(cfg CalibrationConfig, readDeviceTick func() (uint64, error)) (ClockCalibration, error) {
	if readDeviceTick == nil {
		return ClockCalibration{}, errors.New("iket: nil device tick reader")
	}
	return MeasureClockCalibration(cfg, func() (ClockSample, error) {
		h0, err := MonotonicNanos()
		if err != nil {
			return ClockSample{}, err
		}
		devTick, err := readDeviceTick()
		if err != nil {
			return ClockSample{}, err
		}
		h1, err := MonotonicNanos()
		if err != nil {
			return ClockSample{}, err
		}
		return ClockSample{
			HostStartNs: h0,
			DeviceTick:  devTick,
			HostEndNs:   h1,
		}, nil
	})
}

// SleepBracketResult reports the recovery of a known host sleep inserted
// between two device timestamp kernels on a calibrated timeline.
type SleepBracketResult struct {
	HostSleepNs         uint64 `json:"host_sleep_ns"`
	CalibratedFirstNs   uint64 `json:"calibrated_first_ns"`
	CalibratedSecondNs  uint64 `json:"calibrated_second_ns"`
	DeviceSpanNs        uint64 `json:"device_span_ns"`
	RecoveredSleepNs    uint64 `json:"recovered_sleep_ns"`
	ResidualNs          uint64 `json:"residual_ns"`
	FirstEndpointErrNs  uint64 `json:"first_endpoint_err_ns"`
	SecondEndpointErrNs uint64 `json:"second_endpoint_err_ns"`
	SleepRecoveryErrNs  uint64 `json:"sleep_recovery_err_ns"`
	UncertaintyNs       uint64 `json:"uncertainty_ns"`
}

// VerifySleepBracket verifies that a known host sleep [hostSleepStartNs, hostSleepEndNs]
// bracketed by two device timestamp kernel executions (devTickBeforeSleep before
// the sleep, devTickAfterSleep after the sleep):
//  1. Satisfies causal ordering (first kernel precedes sleep start within
//     c.UncertaintyNs, and sleep end precedes second kernel start within
//     c.UncertaintyNs).
//  2. Recovers the sleep duration within 2*c.UncertaintyNs (plus launch overhead).
func (c ClockCalibration) VerifySleepBracket(
	hostSleepStartNs, hostSleepEndNs uint64,
	devTickBeforeSleep, devTickAfterSleep uint64,
) (SleepBracketResult, error) {
	if err := c.Validate(); err != nil {
		return SleepBracketResult{}, err
	}
	if hostSleepEndNs <= hostSleepStartNs {
		return SleepBracketResult{}, fmt.Errorf("iket: non-positive host sleep bracket %d..%d", hostSleepStartNs, hostSleepEndNs)
	}
	if devTickAfterSleep <= devTickBeforeSleep {
		return SleepBracketResult{}, fmt.Errorf("iket: non-positive device tick bracket %d..%d", devTickBeforeSleep, devTickAfterSleep)
	}

	calFirst := c.MapTimestamp(devTickBeforeSleep)
	calSecond := c.MapTimestamp(devTickAfterSleep)
	if calSecond <= calFirst {
		return SleepBracketResult{}, fmt.Errorf("%w: second calibrated timestamp %d <= first %d", ErrCausalStitchViolation, calSecond, calFirst)
	}

	u := c.UncertaintyNs
	if u == 0 {
		u = 1000
	}
	// Add the drift since calibration at the farther sleep endpoint.
	u += max(c.UncertaintyAtNs(hostSleepStartNs), c.UncertaintyAtNs(hostSleepEndNs)) - c.UncertaintyNs

	// 1. First kernel ran BEFORE the host sleep began: calFirst <= hostSleepStartNs + u.
	if calFirst > hostSleepStartNs+u {
		return SleepBracketResult{}, fmt.Errorf(
			"%w: pre-sleep kernel calibrated timestamp %d ns (uncertainty %d ns) ends after host sleep starts at %d ns",
			ErrCausalStitchViolation, calFirst, u, hostSleepStartNs,
		)
	}
	// And first kernel should not precede hostSleepStartNs by more than launch/sync overhead + 2*u.
	maxLaunchTurnaround := max(4*u, 40_000)
	if calFirst+maxLaunchTurnaround < hostSleepStartNs {
		return SleepBracketResult{}, fmt.Errorf(
			"%w: pre-sleep kernel calibrated timestamp %d ns precedes host sleep start %d ns by %d ns (> %d ns)",
			ErrCausalStitchViolation, calFirst, hostSleepStartNs, hostSleepStartNs-calFirst, maxLaunchTurnaround,
		)
	}

	// 2. Second kernel was launched AFTER the host sleep ended: calSecond + u >= hostSleepEndNs.
	if calSecond+u < hostSleepEndNs {
		return SleepBracketResult{}, fmt.Errorf(
			"%w: post-sleep kernel calibrated start %d ns (uncertainty %d ns) precedes host sleep end %d ns",
			ErrCausalStitchViolation, calSecond, u, hostSleepEndNs,
		)
	}
	if calSecond > hostSleepEndNs+maxLaunchTurnaround {
		return SleepBracketResult{}, fmt.Errorf(
			"%w: post-sleep kernel calibrated start %d ns exceeds host sleep end %d ns by %d ns (> %d ns)",
			ErrCausalStitchViolation, calSecond, hostSleepEndNs, calSecond-hostSleepEndNs, maxLaunchTurnaround,
		)
	}

	hostSleep := hostSleepEndNs - hostSleepStartNs
	devSpan := calSecond - calFirst
	if devSpan+2*u < hostSleep {
		return SleepBracketResult{}, fmt.Errorf(
			"%w: device span %d ns + 2*uncertainty (%d ns) < host sleep %d ns",
			ErrCausalStitchViolation, devSpan, 2*u, hostSleep,
		)
	}
	residual := absDiffU64(devSpan, hostSleep)
	firstErr := absDiffU64(hostSleepStartNs, calFirst)
	secondErr := absDiffU64(calSecond, hostSleepEndNs)

	return SleepBracketResult{
		HostSleepNs:         hostSleep,
		CalibratedFirstNs:   calFirst,
		CalibratedSecondNs:  calSecond,
		DeviceSpanNs:        devSpan,
		RecoveredSleepNs:    devSpan,
		ResidualNs:          residual,
		FirstEndpointErrNs:  firstErr,
		SecondEndpointErrNs: secondErr,
		SleepRecoveryErrNs:  residual,
		UncertaintyNs:       u,
	}, nil
}

func absDiffU64(a, b uint64) uint64 {
	if a >= b {
		return a - b
	}
	return b - a
}

// StitchedKernel is one device kernel execution joined to a scheduler step via
// CUPTI external correlation, together with its calibrated host timestamps and
// child IKET stage spans.
type StitchedKernel struct {
	Name            string        `json:"name"`
	Op              string        `json:"op,omitempty"`
	CorrelationID   uint32        `json:"correlation_id,omitempty"`
	ExternalID      uint64        `json:"external_id,omitempty"`
	HostLaunchStart uint64        `json:"host_launch_start_ns,omitempty"`
	HostLaunchEnd   uint64        `json:"host_launch_end_ns,omitempty"`
	DeviceStartTick uint64        `json:"device_start_tick,omitempty"`
	DeviceEndTick   uint64        `json:"device_end_tick,omitempty"`
	DeviceStartNs   uint64        `json:"device_start_ns,omitempty"`
	DeviceEndNs     uint64        `json:"device_end_ns,omitempty"`
	CalibratedStart uint64        `json:"calibrated_start_ns"`
	CalibratedEnd   uint64        `json:"calibrated_end_ns"`
	StageCount      int           `json:"stage_count,omitempty"`
	MinStageStart   uint64        `json:"min_stage_start_ns,omitempty"`
	MaxStageEnd     uint64        `json:"max_stage_end_ns,omitempty"`
	LaunchGap       HostDeviceGap `json:"launch_gap"`
	Stages          []StageSpan   `json:"stages,omitempty"`
}

// CausalStepStitch joins one scheduler step (wave) -> CUPTI external
// correlation ID -> device kernel records -> intra-kernel IKET stages onto a
// calibrated host CLOCK_MONOTONIC timeline.
type CausalStepStitch struct {
	StepID                string   `json:"step_id"`
	WaveID                uint64   `json:"wave_id,omitempty"`
	RequestIDs            []string `json:"request_ids,omitempty"`
	ExternalCorrelationID uint64   `json:"external_correlation_id"`
	StepExternalID        uint64   `json:"step_external_id,omitempty"`
	HostStartNs           uint64   `json:"host_start_ns"`
	HostLaunchEndNs       uint64   `json:"host_launch_end_ns,omitempty"`
	HostEndNs             uint64   `json:"host_end_ns"`
	// HostEndRawNs, when set, is a CLOCK_MONOTONIC_RAW reading taken
	// within HostEndRawErrNs of HostEndNs (see [HostInstant]). It lets
	// Validate measure the host clock's slew with
	// [ClockCalibration.UncertaintyFrom].
	HostEndRawNs                uint64           `json:"host_end_raw_ns,omitempty"`
	HostEndRawErrNs             uint64           `json:"host_end_raw_err_ns,omitempty"`
	Calibration                 ClockCalibration `json:"calibration"`
	Kernels                     []StitchedKernel `json:"kernels"`
	ExternalCorrelationCoverage float64          `json:"external_correlation_coverage"`
	UnmatchedKernels            []string         `json:"unmatched_kernels,omitempty"`
	HostToDeviceGap             HostDeviceGap    `json:"host_to_device_gap"`
	DeviceToHostGap             HostDeviceGap    `json:"device_to_host_gap"`
}

// Validate populates calibrated kernel timestamps, host-device gaps, and
// external correlation coverage on s, and verifies causal stitch invariants:
//   - Every kernel's calibrated start is not preceded by the end of the host
//     launch span that dispatched it (beyond the uncertainty at that host
//     time).
//   - Every kernel's calibrated end does not exceed the host step completion
//     timestamp (beyond the uncertainty at that host time).
//
// The uncertainty at host time t is Calibration.UncertaintyAtNs(t), or, when
// HostEndRawNs is set, Calibration.UncertaintyFrom at HostEndNs plus
// DriftBoundPPM of |t - HostEndNs|.
//   - Every child IKET stage span lies within its parent kernel's calibrated
//     interval (within Calibration.UncertaintyNs).
func (s *CausalStepStitch) Validate() error {
	if s == nil {
		return errors.New("iket: nil causal step stitch")
	}
	if err := s.Calibration.Validate(); err != nil {
		return err
	}
	if s.ExternalCorrelationID == 0 && s.StepExternalID != 0 {
		s.ExternalCorrelationID = s.StepExternalID
	}
	if s.StepExternalID == 0 && s.ExternalCorrelationID != 0 {
		s.StepExternalID = s.ExternalCorrelationID
	}
	if s.HostEndNs > 0 && s.HostStartNs > 0 && s.HostEndNs < s.HostStartNs {
		return fmt.Errorf("%w: step %q host end %d < host start %d", ErrCausalStitchViolation, s.StepID, s.HostEndNs, s.HostStartNs)
	}
	if s.HostLaunchEndNs > 0 {
		if s.HostStartNs > 0 && s.HostLaunchEndNs < s.HostStartNs {
			return fmt.Errorf("%w: step %q host launch end %d < host start %d", ErrCausalStitchViolation, s.StepID, s.HostLaunchEndNs, s.HostStartNs)
		}
		if s.HostEndNs > 0 && s.HostLaunchEndNs > s.HostEndNs {
			return fmt.Errorf("%w: step %q host launch end %d > host end %d", ErrCausalStitchViolation, s.StepID, s.HostLaunchEndNs, s.HostEndNs)
		}
	}

	u := s.Calibration.UncertaintyNs
	uAt := s.Calibration.UncertaintyAtNs
	if s.HostEndRawNs != 0 && s.HostEndNs != 0 {
		uEnd := s.Calibration.UncertaintyFrom(HostInstant{MonoNs: s.HostEndNs, RawNs: s.HostEndRawNs, ErrNs: s.HostEndRawErrNs})
		uAt = func(t uint64) uint64 {
			return uEnd + uint64(math.Ceil(float64(absDiffU64(t, s.HostEndNs))*s.Calibration.DriftBoundPPM/1e6))
		}
	}
	var matched int
	s.UnmatchedKernels = nil
	var minCalStart, maxCalEnd uint64

	for i := range s.Kernels {
		k := &s.Kernels[i]
		if k.DeviceStartTick != 0 || k.DeviceEndTick != 0 {
			if k.DeviceEndTick < k.DeviceStartTick {
				return fmt.Errorf("%w: kernel %q device end tick %d < start tick %d", ErrCausalStitchViolation, k.Name, k.DeviceEndTick, k.DeviceStartTick)
			}
			k.CalibratedStart = s.Calibration.MapTimestamp(k.DeviceStartTick)
			k.CalibratedEnd = s.Calibration.MapTimestamp(k.DeviceEndTick)
		} else if k.CalibratedStart == 0 && k.CalibratedEnd == 0 {
			k.CalibratedStart = k.DeviceStartNs
			k.CalibratedEnd = k.DeviceEndNs
		}
		if k.DeviceStartNs == 0 {
			k.DeviceStartNs = k.CalibratedStart
		}
		if k.DeviceEndNs == 0 {
			k.DeviceEndNs = k.CalibratedEnd
		}
		if k.CalibratedEnd < k.CalibratedStart {
			return fmt.Errorf("%w: kernel %q calibrated end %d < start %d", ErrCausalStitchViolation, k.Name, k.CalibratedEnd, k.CalibratedStart)
		}

		if i == 0 || k.CalibratedStart < minCalStart {
			minCalStart = k.CalibratedStart
		}
		if i == 0 || k.CalibratedEnd > maxCalEnd {
			maxCalEnd = k.CalibratedEnd
		}

		if k.ExternalID != 0 {
			matched++
		} else {
			s.UnmatchedKernels = append(s.UnmatchedKernels, k.Name)
		}

		launchRef := k.HostLaunchEnd
		if launchRef == 0 {
			launchRef = k.HostLaunchStart
		}
		if launchRef == 0 && len(s.Kernels) == 1 && s.HostLaunchEndNs > 0 {
			launchRef = s.HostLaunchEndNs
		}
		if launchRef == 0 {
			launchRef = s.HostStartNs
		}
		if launchRef > 0 {
			uLaunch := uAt(launchRef)
			k.LaunchGap = s.Calibration.resolveHostToDeviceGap(launchRef, k.CalibratedStart, uLaunch)
			if k.CalibratedStart+uLaunch < launchRef {
				return fmt.Errorf(
					"%w: step %q kernel %q calibrated start %d ns (uncertainty %d ns) precedes host launch %d ns (host span ends after launched kernel starts)",
					ErrCausalStitchViolation, s.StepID, k.Name, k.CalibratedStart, uLaunch, launchRef,
				)
			}
		}
		if s.HostEndNs > 0 {
			if uEnd := uAt(s.HostEndNs); k.CalibratedEnd > s.HostEndNs+uEnd {
				return fmt.Errorf(
					"%w: step %q kernel %q calibrated end %d ns (uncertainty %d ns) exceeds host step end %d ns",
					ErrCausalStitchViolation, s.StepID, k.Name, k.CalibratedEnd, uEnd, s.HostEndNs,
				)
			}
		}

		if k.StageCount > 0 && k.MinStageStart > 0 && k.MaxStageEnd > 0 {
			if k.MaxStageEnd < k.MinStageStart {
				return fmt.Errorf("%w: kernel %q stage bounds %d..%d inverted", ErrCausalStitchViolation, k.Name, k.MinStageStart, k.MaxStageEnd)
			}
			if k.MinStageStart+u < k.CalibratedStart || k.MaxStageEnd > k.CalibratedEnd+u {
				return fmt.Errorf(
					"%w: kernel %q stage bounds [%d, %d] lie outside parent kernel [%d, %d] (uncertainty %d ns)",
					ErrCausalStitchViolation, k.Name, k.MinStageStart, k.MaxStageEnd, k.CalibratedStart, k.CalibratedEnd, u,
				)
			}
		}

		for j := range k.Stages {
			st := &k.Stages[j]
			if st.StartNs == 0 && st.StartTick != 0 {
				st.StartNs = s.Calibration.MapTimestamp(st.StartTick)
			}
			if st.EndNs == 0 && st.EndTick != 0 {
				st.EndNs = s.Calibration.MapTimestamp(st.EndTick)
			}
			if st.EndNs < st.StartNs {
				return fmt.Errorf("%w: kernel %q stage %q end %d < start %d", ErrCausalStitchViolation, k.Name, st.StageName, st.EndNs, st.StartNs)
			}
			if st.StartNs+u < k.CalibratedStart || st.EndNs > k.CalibratedEnd+u {
				return fmt.Errorf(
					"%w: kernel %q stage %q [%d, %d] lies outside parent kernel [%d, %d] (uncertainty %d ns)",
					ErrCausalStitchViolation, k.Name, st.StageName, st.StartNs, st.EndNs, k.CalibratedStart, k.CalibratedEnd, u,
				)
			}
		}
	}

	if len(s.Kernels) > 0 {
		s.ExternalCorrelationCoverage = float64(matched) / float64(len(s.Kernels))
		launchStartRef := s.HostStartNs
		if len(s.Kernels) == 1 && s.HostLaunchEndNs > 0 {
			launchStartRef = s.HostLaunchEndNs
		}
		if launchStartRef > 0 {
			s.HostToDeviceGap = s.Calibration.resolveHostToDeviceGap(launchStartRef, minCalStart, uAt(launchStartRef))
		}
		if s.HostEndNs > 0 {
			s.DeviceToHostGap = s.Calibration.resolveDeviceToHostGap(maxCalEnd, s.HostEndNs, uAt(s.HostEndNs))
		}
	}
	return nil
}

// CalibrateTrace validates trace and cal, deep-copies trace, and maps all
// range, marker, warp-lifetime, and internal-event timestamps via cal.MapTimestamp.
func CalibrateTrace(trace *Trace, cal ClockCalibration) (*Trace, error) {
	if err := trace.Validate(); err != nil {
		return nil, err
	}
	if err := cal.Validate(); err != nil {
		return nil, err
	}
	out := &Trace{
		StringTable:       slices.Clone(trace.StringTable),
		LocationTable:     slices.Clone(trace.LocationTable),
		Launches:          make([]Launch, len(trace.Launches)),
		TimerResolutionNs: trace.TimerResolutionNs,
	}
	if len(trace.GraphLaunches) > 0 {
		out.GraphLaunches = make(map[string][]Launch, len(trace.GraphLaunches))
	}
	mapLaunch := func(l Launch) Launch {
		cp := Launch{
			ContextID:     l.ContextID,
			GridID:        l.GridID,
			KernelName:    l.KernelName,
			GridDimX:      l.GridDimX,
			GridDimY:      l.GridDimY,
			GridDimZ:      l.GridDimZ,
			BlockDimX:     l.BlockDimX,
			BlockDimY:     l.BlockDimY,
			BlockDimZ:     l.BlockDimZ,
			Ranges:        slices.Clone(l.Ranges),
			Markers:       slices.Clone(l.Markers),
			WarpLifetimes: slices.Clone(l.WarpLifetimes),
		}
		for i := range cp.Ranges {
			cp.Ranges[i].StartTs = cal.MapTimestamp(cp.Ranges[i].StartTs)
			cp.Ranges[i].EndTs = cal.MapTimestamp(cp.Ranges[i].EndTs)
			cp.Ranges[i].WarpLocIdxs = slices.Clone(cp.Ranges[i].WarpLocIdxs)
			cp.Ranges[i].InternalEvents = slices.Clone(cp.Ranges[i].InternalEvents)
			for j := range cp.Ranges[i].InternalEvents {
				cp.Ranges[i].InternalEvents[j].Timestamp = cal.MapTimestamp(cp.Ranges[i].InternalEvents[j].Timestamp)
			}
		}
		for i := range cp.Markers {
			cp.Markers[i].Timestamp = cal.MapTimestamp(cp.Markers[i].Timestamp)
		}
		for i := range cp.WarpLifetimes {
			cp.WarpLifetimes[i].StartTs = cal.MapTimestamp(cp.WarpLifetimes[i].StartTs)
			cp.WarpLifetimes[i].EndTs = cal.MapTimestamp(cp.WarpLifetimes[i].EndTs)
		}
		return cp
	}
	for i, l := range trace.Launches {
		out.Launches[i] = mapLaunch(l)
	}
	for k, gls := range trace.GraphLaunches {
		mapped := make([]Launch, len(gls))
		for li, l := range gls {
			mapped[li] = mapLaunch(l)
		}
		out.GraphLaunches[k] = mapped
	}
	return out, nil
}

// MergeMultiRankTraces calibrates each rank's trace and merges them into a
// single unified [Trace] in deterministic rank order, setting each rank's
// [Location.Rank] without altering [Location.CTAID] so 3-D grid
// coordinates are preserved across ranks.
func MergeMultiRankTraces(traces map[int]*Trace, cals map[int]ClockCalibration) (*Trace, error) {
	if len(traces) == 0 {
		return nil, errors.New("iket: empty multi-rank trace map")
	}
	ranks := make([]int, 0, len(traces))
	for r := range traces {
		if r < 0 {
			return nil, fmt.Errorf("iket: negative rank %d", r)
		}
		ranks = append(ranks, r)
	}
	slices.Sort(ranks)

	out := &Trace{
		StringTable:   []string{},
		LocationTable: []Location{},
		Launches:      []Launch{},
	}
	stringIdx := make(map[string]int)
	internString := func(s string) int {
		if idx, ok := stringIdx[s]; ok {
			return idx
		}
		idx := len(out.StringTable)
		out.StringTable = append(out.StringTable, s)
		stringIdx[s] = idx
		return idx
	}
	locIdxMap := make(map[Location]int)
	internLoc := func(loc Location) int {
		if idx, ok := locIdxMap[loc]; ok {
			return idx
		}
		idx := len(out.LocationTable)
		out.LocationTable = append(out.LocationTable, loc)
		locIdxMap[loc] = idx
		return idx
	}

	for _, rank := range ranks {
		tr := traces[rank]
		if tr == nil {
			return nil, fmt.Errorf("iket: nil trace for rank %d", rank)
		}
		cal := ClockCalibration{Rank: rank, Scale: 1.0}
		if cals != nil {
			if c, ok := cals[rank]; ok {
				if c.Rank == 0 && rank != 0 {
					c.Rank = rank
				}
				cal = c
			}
		}
		calibrated, err := CalibrateTrace(tr, cal)
		if err != nil {
			return nil, fmt.Errorf("iket: rank %d: %w", rank, err)
		}

		strRemap := make([]int, len(calibrated.StringTable))
		for i, s := range calibrated.StringTable {
			strRemap[i] = internString(s)
		}
		locRemap := make([]int, len(calibrated.LocationTable))
		for i, loc := range calibrated.LocationTable {
			loc.Rank = rank
			locRemap[i] = internLoc(loc)
		}

		remapLaunch := func(l Launch) Launch {
			cp := Launch{
				ContextID:     l.ContextID,
				GridID:        l.GridID,
				KernelName:    l.KernelName,
				GridDimX:      l.GridDimX,
				GridDimY:      l.GridDimY,
				GridDimZ:      l.GridDimZ,
				BlockDimX:     l.BlockDimX,
				BlockDimY:     l.BlockDimY,
				BlockDimZ:     l.BlockDimZ,
				Ranges:        make([]Range, len(l.Ranges)),
				Markers:       make([]Marker, len(l.Markers)),
				WarpLifetimes: make([]WarpLifetime, len(l.WarpLifetimes)),
			}
			for i, r := range l.Ranges {
				r.RangeID = i
				r.RangeNameIdx = strRemap[r.RangeNameIdx]
				r.WarpLocIdxs = slices.Clone(r.WarpLocIdxs)
				for k, idx := range r.WarpLocIdxs {
					r.WarpLocIdxs[k] = locRemap[idx]
				}
				r.InternalEvents = slices.Clone(r.InternalEvents)
				cp.Ranges[i] = r
			}
			for i, m := range l.Markers {
				m.LocIdx = locRemap[m.LocIdx]
				m.MarkerNameIdx = strRemap[m.MarkerNameIdx]
				cp.Markers[i] = m
			}
			for i, wl := range l.WarpLifetimes {
				wl.LocIdx = locRemap[wl.LocIdx]
				cp.WarpLifetimes[i] = wl
			}
			return cp
		}

		for _, l := range calibrated.Launches {
			out.Launches = append(out.Launches, remapLaunch(l))
		}
		if len(calibrated.GraphLaunches) > 0 {
			if out.GraphLaunches == nil {
				out.GraphLaunches = make(map[string][]Launch)
			}
			keys := make([]string, 0, len(calibrated.GraphLaunches))
			for k := range calibrated.GraphLaunches {
				keys = append(keys, k)
			}
			slices.Sort(keys)
			for _, k := range keys {
				for _, l := range calibrated.GraphLaunches[k] {
					out.GraphLaunches[k] = append(out.GraphLaunches[k], remapLaunch(l))
				}
			}
		}
	}
	return out, nil
}

// WritePerfettoFlowJSON writes trace and optional dag causal dependency edges
// as Chrome/Perfetto Trace Event JSON to w.
//
// Range events are emitted as complete events ("ph":"X") with payload metadata
// in args, markers are emitted as thread-scoped instant events ("ph":"i","s":"t"),
// and when dag is non-nil, satisfied (Source, Target) occurrences on the same
// location are connected with Perfetto flow events ("ph":"s" at Source.EndTs
// and "ph":"f","bp":"e" at Target.StartTs) under category "iket_flow".
func WritePerfettoFlowJSON(w io.Writer, trace *Trace, dag *DAG) error {
	if w == nil {
		return errors.New("iket: nil writer")
	}
	if err := trace.Validate(); err != nil {
		return err
	}
	if dag != nil {
		if err := dag.Validate(); err != nil {
			return err
		}
	}

	allLaunches := trace.orderedAllLaunches()

	var origin uint64
	hasOrigin := false
	noteTs := func(ts uint64) {
		if !hasOrigin || ts < origin {
			origin = ts
			hasOrigin = true
		}
	}
	for _, l := range allLaunches {
		for _, r := range l.Ranges {
			noteTs(r.StartTs)
		}
		for _, m := range l.Markers {
			noteTs(m.Timestamp)
		}
	}

	bw := bufio.NewWriter(w)
	fmt.Fprintf(bw, `{"displayTimeUnit":"ns","otherData":{"clock":"globaltimer","origin_ns":"%d"},"traceEvents":[`, origin)
	sep := "\n"
	emit := func(format string, args ...any) {
		bw.WriteString(sep)
		fmt.Fprintf(bw, format, args...)
		sep = ",\n"
	}

	seenPids := make(map[int]bool)
	for locIdx, loc := range trace.LocationTable {
		pid := loc.Rank
		if !seenPids[pid] {
			seenPids[pid] = true
			emit(`{"ph":"M","name":"process_name","pid":%d,"args":{"name":"Rank %d"}}`, pid, pid)
		}
		emit(`{"ph":"M","name":"thread_name","pid":%d,"tid":%d,"args":{"name":"rank %d block (%d,%d,%d) warp %d"}}`,
			pid, locIdx, loc.Rank, loc.CTAID[0], loc.CTAID[1], loc.CTAID[2], loc.WarpID)
	}

	var nextFlowID uint64 = 1
	for _, l := range allLaunches {
		for _, r := range l.Ranges {
			locIdx := r.PrimaryLocIdx()
			loc := trace.LocationTable[locIdx]
			name := quote(trace.StringTable[r.RangeNameIdx])
			pVal := "0"
			if !r.PayloadVal.IsZero() {
				if b, err := r.PayloadVal.MarshalJSON(); err == nil {
					pVal = string(b)
				}
			}
			emit(`{"ph":"X","name":%s,"cat":"iket","pid":%d,"tid":%d,"ts":%s,"dur":%s,"args":{"locIdx":%d,"rank":%d,"payloadType":%d,"payloadVal":%s}}`,
				name, loc.Rank, locIdx, micros(r.StartTs-origin), micros(r.EndTs-r.StartTs),
				locIdx, loc.Rank, r.PayloadType, pVal)
		}
		for _, m := range l.Markers {
			loc := trace.LocationTable[m.LocIdx]
			name := quote(trace.StringTable[m.MarkerNameIdx])
			pVal := "0"
			if !m.PayloadVal.IsZero() {
				if b, err := m.PayloadVal.MarshalJSON(); err == nil {
					pVal = string(b)
				}
			}
			emit(`{"ph":"i","s":"t","name":%s,"cat":"iket","pid":%d,"tid":%d,"ts":%s,"args":{"locIdx":%d,"rank":%d,"payloadType":%d,"payloadVal":%s}}`,
				name, loc.Rank, m.LocIdx, micros(m.Timestamp-origin),
				m.LocIdx, loc.Rank, m.PayloadType, pVal)
		}

		if dag == nil {
			continue
		}

		byLocAndName := make(map[int]map[string][]Range)
		var locIdxs []int
		for _, r := range l.Ranges {
			locIdx := r.PrimaryLocIdx()
			byName, ok := byLocAndName[locIdx]
			if !ok {
				byName = make(map[string][]Range)
				byLocAndName[locIdx] = byName
				locIdxs = append(locIdxs, locIdx)
			}
			name := trace.StringTable[r.RangeNameIdx]
			byName[name] = append(byName[name], r)
		}
		slices.Sort(locIdxs)
		for _, locIdx := range locIdxs {
			byName := byLocAndName[locIdx]
			for name := range byName {
				slices.SortFunc(byName[name], func(a, b Range) int {
					if a.StartTs != b.StartTs {
						return cmp.Compare(a.StartTs, b.StartTs)
					}
					return cmp.Compare(a.EndTs, b.EndTs)
				})
			}
		}

		for _, edge := range dag.Edges {
			flowName := edge.Label
			if flowName == "" {
				flowName = edge.Source + "->" + edge.Target
			}
			quotedFlowName := quote(flowName)
			for _, locIdx := range locIdxs {
				byName := byLocAndName[locIdx]
				srcs := byName[edge.Source]
				dsts := byName[edge.Target]
				n := min(len(srcs), len(dsts))
				loc := trace.LocationTable[locIdx]
				for k := 0; k < n; k++ {
					if dsts[k].StartTs < srcs[k].EndTs {
						continue
					}
					id := nextFlowID
					nextFlowID++
					emit(`{"ph":"s","name":%s,"cat":"iket_flow","id":%d,"pid":%d,"tid":%d,"ts":%s}`,
						quotedFlowName, id, loc.Rank, locIdx, micros(srcs[k].EndTs-origin))
					emit(`{"ph":"f","bp":"e","name":%s,"cat":"iket_flow","id":%d,"pid":%d,"tid":%d,"ts":%s}`,
						quotedFlowName, id, loc.Rank, locIdx, micros(dsts[k].StartTs-origin))
				}
			}
		}
	}

	bw.WriteString("\n]}\n")
	return bw.Flush()
}
