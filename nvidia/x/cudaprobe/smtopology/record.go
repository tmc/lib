package smtopology

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"slices"
	"strings"
	"time"
)

// RecordVersion is the version of the encoded [Record]. Decoding refuses
// any other version.
const RecordVersion = 1

// MachineScope is the statement every [Record] carries, and Scope the
// statement every [DeviceRecord] in it carries.
const (
	MachineScope = "valid only for the machine it was measured on"
	Scope        = "valid only for the device it was measured on"
)

// Names of the resources, for [Resource.Name].
const (
	ICache = "instruction cache"
	L2     = "l2"
)

// A Record is what was measured on one machine: an envelope with one
// [DeviceRecord] per device that was probed. It holds measurements only,
// and nothing in it stands for a device that is not listed. A machine
// with one device has a list of one.
type Record struct {
	Version    int            `json:"version"`
	Scope      string         `json:"scope"` // always [MachineScope]
	Conditions Conditions     `json:"conditions"`
	Devices    []DeviceRecord `json:"devices"`
}

// A DeviceRecord is the SM coupling topology measured on one device. A
// resource, level or limit that was not measured is absent, and
// NotMeasured names what the probe left out.
type DeviceRecord struct {
	Index     int        `json:"index"` // the driver's ordinal of the device on this machine
	Scope     string     `json:"scope"` // always [Scope]
	Device    Device     `json:"device"`
	Placement *Placement `json:"placement,omitempty"`
	Green     *Green     `json:"green,omitempty"`

	// Resources are coupling relations between units; Values are
	// scalars per unit. A device has at least one of the two.
	Resources   []Resource   `json:"resources,omitempty"`
	Values      []UnitValues `json:"values,omitempty"`
	NotMeasured []string     `json:"not_measured,omitempty"`
}

// Green is what the driver reports about splitting the device's SMs into
// green contexts, and, where a probe ran in each, the SMs every smallest
// group held.
type Green struct {
	MinPartition int        `json:"min_sm_partition_size"`
	Alignment    int        `json:"sm_coscheduled_alignment"`
	Groups       [][]int    `json:"groups,omitempty"` // SM numbers a probe saw in each group
	Provenance   Provenance `json:"provenance"`
}

// UnitValues is one measured number per unit, such as the time of an L2
// hit on each SM. It says nothing about pairs.
type UnitValues struct {
	Name       string      `json:"name"`
	Unit       string      `json:"unit"`       // what Values index: "sm"
	ValueUnit  string      `json:"value_unit"` // such as "device ns per load"
	Method     string      `json:"method"`
	Values     []UnitValue `json:"values"`
	Provenance Provenance  `json:"provenance"`
}

// A UnitValue is the median and range of N measurements on one unit.
type UnitValue struct {
	Unit int `json:"unit"`
	N    int `json:"n"`
	Spread
}

// Device names the device as the driver reports it.
type Device struct {
	Name              string     `json:"name"`               // cuDeviceGetName
	ComputeCapability string     `json:"compute_capability"` // "major.minor"
	Architecture      string     `json:"architecture"`       // "sm_" + major + minor
	SMs               int        `json:"sms"`                // CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT
	L2Bytes           int        `json:"l2_bytes,omitempty"` // CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE
	Provenance        Provenance `json:"provenance"`
}

// Placement is where the blocks of a launch of one block per SM ran:
// Order[b] is the SM block b started on. Same of Launches launches placed
// their blocks in that order; the others placed them some other way.
type Placement struct {
	Order      []int      `json:"block_order"`
	Launches   int        `json:"launches"`
	Same       int        `json:"launches_same"`
	Provenance Provenance `json:"provenance"`
}

// Conditions records what the measurement was taken with.
type Conditions struct {
	CUDADriver   int    `json:"cuda_driver"`             // cuDriverGetVersion, such as 13050
	KernelDriver string `json:"kernel_driver,omitempty"` // NVIDIA kernel module version
	NVRTC        string `json:"nvrtc"`                   // "major.minor" of the compiler of the kernels
	Platform     string `json:"platform"`                // GOOS/GOARCH of the measuring process
	Processes    int    `json:"processes"`               // fresh processes per pair
}

// Provenance says where a value came from. Source is "driver" for what
// the driver reported and "measured" for what this probe timed; a
// measured value names the revision of the probe and the raw sample file.
type Provenance struct {
	Source     string    `json:"source"`
	Instrument string    `json:"instrument"` // the driver call, or the kernel and arms
	Date       time.Time `json:"date"`
	Commit     string    `json:"commit,omitempty"`
	Raw        string    `json:"raw,omitempty"`
}

// A Resource is what was found for one shared resource.
type Resource struct {
	Name   string  `json:"name"`
	Unit   string  `json:"unit"` // what the sets' members index: "sm"
	Method string  `json:"method"`
	Levels []Level `json:"levels"`
	Limits []Limit `json:"limits,omitempty"`
}

// A Level is the coupling found with one footprint of victim and
// interferer.
type Level struct {
	Level     string `json:"level"`
	Footprint int    `json:"footprint_bytes"`
	Unit      string `json:"unit"` // of VictimNS

	// Sets are the sets of units coupled pairs connect, as connected
	// components; Nested the pairs within them coupled more strongly than
	// the rest of their set. A unit in no set was not seen coupled to
	// anything.
	Sets   [][]int `json:"sets"`
	Nested [][]int `json:"nested,omitempty"`

	Threshold     float64 `json:"threshold"`
	NullSpread    float64 `json:"null_spread"`
	ThresholdRule string  `json:"threshold_rule"`

	Pairs      int `json:"pairs"`       // ordered pairs measured, controls excluded
	PairsTotal int `json:"pairs_total"` // ordered pairs the device has
	Coupled    int `json:"coupled"`     // of Pairs
	InSetsNot  int `json:"in_sets_not"` // pairs measured inside one set and not coupled

	// SetsNotClique counts the sets that are chains: some two members
	// were measured, one way or both, and are coupled neither way.
	// InSetsUnmeasured counts the ordered pairs inside sets that were not
	// measured, which SetsNotClique says nothing about.
	SetsNotClique    int `json:"sets_not_clique"`
	InSetsUnmeasured int `json:"in_sets_unmeasured"`

	OneWay      int `json:"one_way"`      // pairs coupled one way and measured uncoupled the other
	Controls    int `json:"controls"`     // positive controls measured
	ControlsHit int `json:"controls_hit"` // of those, above the threshold

	CoupledRatio   *Spread `json:"coupled_ratio,omitempty"`   // of the coupled pairs' medians
	UncoupledRatio *Spread `json:"uncoupled_ratio,omitempty"` // of the others'
	ControlRatio   *Spread `json:"control_ratio,omitempty"`
	VictimNS       *Spread `json:"victim_ns,omitempty"`     // null arm, over pairs
	InterferedNS   *Spread `json:"interfered_ns,omitempty"` // interfered arm of coupled pairs

	Launches       int            `json:"launches"`
	Discards       int            `json:"discards"`
	DiscardReasons map[string]int `json:"discard_reasons,omitempty"`

	Provenance Provenance `json:"provenance"`
}

// A Limit brackets the footprint at which one pair becomes coupled:
// uncoupled at Below, coupled at Above, each 0 if no such level was
// measured.
type Limit struct {
	Pair       Pair       `json:"pair"`
	What       string     `json:"what"` // how the pair was chosen
	Below      int        `json:"uncoupled_at_bytes"`
	Above      int        `json:"coupled_at_bytes"`
	Ratios     []Point    `json:"ratios"`
	Provenance Provenance `json:"provenance"`
}

// A Point is one pair's ratio at one footprint.
type Point struct {
	Footprint int     `json:"footprint_bytes"`
	Kernel    int     `json:"kernel_bytes,omitempty"` // the whole kernel's code, where the caller knows it
	Ratio     float64 `json:"ratio"`
	Threshold float64 `json:"threshold"`
}

// Summarize returns the level m describes. The caller fills in Level,
// Footprint, Unit and Provenance.
func Summarize(m Matrix) Level {
	spreadN, thr := m.Threshold()
	l := Level{
		Threshold: thr, NullSpread: spreadN, ThresholdRule: ThresholdRule,
		PairsTotal: m.Units * (m.Units - 1), Launches: m.Launches,
	}
	coupled := m.Coupled(thr)
	l.Sets = Sets(m.Units, coupled)
	if l.Sets == nil {
		l.Sets = [][]int{}
	}
	l.Nested = Nested(m, thr)
	l.Coupled = len(coupled)
	set := make([]int, m.Units)
	for k, s := range l.Sets {
		for _, sm := range s {
			set[sm] = k + 1
		}
	}
	var hit, miss, ctl, ns, xns []float64
	for _, p := range m.Pairs() {
		c := m.Cells[p]
		ns = append(ns, c.NullNS)
		switch on := c.Ratio.Median > thr; {
		case p.Control():
			l.Controls++
			ctl = append(ctl, c.Ratio.Median)
			if on {
				l.ControlsHit++
			}
		case on:
			l.Pairs++
			hit = append(hit, c.Ratio.Median)
			xns = append(xns, c.InterferedNS)
			if back, ok := m.Cells[Pair{p.Interferer, p.Victim}]; ok && back.Ratio.Median <= thr {
				l.OneWay++
			}
		default:
			l.Pairs++
			miss = append(miss, c.Ratio.Median)
			if set[p.Victim] != 0 && set[p.Victim] == set[p.Interferer] {
				l.InSetsNot++
			}
		}
	}
	for _, s := range l.Sets {
		chain := false
		for _, i := range s {
			for _, j := range s {
				if i == j {
					continue
				}
				a, ok := m.Cells[Pair{i, j}]
				if !ok {
					l.InSetsUnmeasured++
					continue
				}
				b, back := m.Cells[Pair{j, i}]
				if a.Ratio.Median <= thr && !(back && b.Ratio.Median > thr) {
					chain = true
				}
			}
		}
		if chain {
			l.SetsNotClique++
		}
	}
	opt := func(v []float64) *Spread {
		if len(v) == 0 {
			return nil
		}
		s := spread(v)
		return &s
	}
	l.CoupledRatio, l.UncoupledRatio, l.ControlRatio = opt(hit), opt(miss), opt(ctl)
	l.VictimNS, l.InterferedNS = opt(ns), opt(xns)
	for reason, n := range m.Discards {
		if l.DiscardReasons == nil {
			l.DiscardReasons = make(map[string]int)
		}
		l.DiscardReasons[reason] = n
		l.Discards += n
	}
	return l
}

// FindLimit brackets where p becomes coupled among matrices measured at
// the given footprints: the smallest footprint at which it is coupled,
// and the largest smaller one at which it is not.
func FindLimit(p Pair, footprints []int, ms []Matrix) Limit {
	l := Limit{Pair: p}
	for i, m := range ms {
		c, ok := m.Cells[p]
		if !ok {
			continue
		}
		_, thr := m.Threshold()
		l.Ratios = append(l.Ratios, Point{Footprint: footprints[i], Ratio: c.Ratio.Median, Threshold: thr})
	}
	slices.SortFunc(l.Ratios, func(a, b Point) int { return a.Footprint - b.Footprint })
	for _, pt := range l.Ratios {
		if pt.Ratio > pt.Threshold {
			l.Above = pt.Footprint
			break
		}
		l.Below = pt.Footprint
	}
	return l
}

// Validate reports whether r is a complete, self-consistent record of
// this version.
func (r Record) Validate() error {
	fail := func(format string, args ...any) error {
		return fmt.Errorf("smtopology: record: "+format, args...)
	}
	if r.Version != RecordVersion {
		return fail("version %d, want %d", r.Version, RecordVersion)
	}
	if r.Scope != MachineScope {
		return fail("scope %q, want %q", r.Scope, MachineScope)
	}
	if r.Conditions.CUDADriver <= 0 || r.Conditions.NVRTC == "" || r.Conditions.Platform == "" || r.Conditions.Processes <= 0 {
		return fail("conditions lack the driver version, NVRTC version, platform or process count")
	}
	if len(r.Devices) == 0 {
		return fail("no device")
	}
	seen := make(map[int]bool)
	for _, d := range r.Devices {
		if d.Index < 0 || seen[d.Index] {
			return fail("device index %d is negative or listed twice", d.Index)
		}
		seen[d.Index] = true
		if err := d.validate(); err != nil {
			return fail("device %d: %v", d.Index, err)
		}
	}
	return nil
}

func (r DeviceRecord) validate() error {
	fail := fmt.Errorf
	if r.Scope != Scope {
		return fail("scope %q, want %q", r.Scope, Scope)
	}
	d := r.Device
	if strings.TrimSpace(d.Name) == "" || d.ComputeCapability == "" || d.Architecture == "" {
		return fail("no device name, compute capability or architecture")
	}
	if d.SMs < 2 {
		return fail("%d SMs", d.SMs)
	}
	if err := d.Provenance.validate("driver"); err != nil {
		return fail("device: %v", err)
	}
	if p := r.Placement; p != nil {
		if err := p.Provenance.validate("measured"); err != nil {
			return fail("placement: %v", err)
		}
		if len(p.Order) != d.SMs || p.Launches <= 0 || p.Same <= 0 || p.Same > p.Launches {
			return fail("placement of %d blocks on %d SMs, %d of %d launches the same", len(p.Order), d.SMs, p.Same, p.Launches)
		}
		for _, sm := range p.Order {
			if sm < 0 || sm >= d.SMs {
				return fail("placement on SM %d of %d", sm, d.SMs)
			}
		}
	}
	if g := r.Green; g != nil {
		if err := g.Provenance.validate(g.Provenance.Source); err != nil || g.MinPartition <= 0 || g.Alignment <= 0 {
			return fail("green: min partition %d, alignment %d: %v", g.MinPartition, g.Alignment, err)
		}
	}
	if len(r.Resources) == 0 && len(r.Values) == 0 {
		return fail("no resource and no values")
	}
	for _, v := range r.Values {
		if v.Name == "" || v.Unit == "" || v.ValueUnit == "" || v.Method == "" || len(v.Values) == 0 {
			return fail("values %q lack a name, a unit, a value unit, a method or values", v.Name)
		}
		if err := v.Provenance.validate("measured"); err != nil {
			return fail("values %s: %v", v.Name, err)
		}
		seen := make(map[int]bool)
		for _, x := range v.Values {
			if x.Unit < 0 || x.Unit >= d.SMs || seen[x.Unit] || x.N <= 0 || !(x.Min > 0) || x.Min > x.Median || x.Median > x.Max {
				return fail("values %s: unit %d of %d: %+v", v.Name, x.Unit, d.SMs, x)
			}
			seen[x.Unit] = true
		}
	}
	for _, res := range r.Resources {
		if res.Name == "" || res.Unit == "" || res.Method == "" || len(res.Levels) == 0 {
			return fail("resource %q lacks a name, a unit, a method or a level", res.Name)
		}
		for _, l := range res.Levels {
			if err := l.validate(d.SMs); err != nil {
				return fail("%s %s: %v", res.Name, l.Level, err)
			}
		}
		for _, l := range res.Limits {
			if err := l.Provenance.validate("measured"); err != nil {
				return fail("%s limit: %v", res.Name, err)
			}
			if len(l.Ratios) == 0 || (l.Above != 0 && l.Below >= l.Above) {
				return fail("%s limit of %v: uncoupled at %d, coupled at %d, %d points", res.Name, l.Pair, l.Below, l.Above, len(l.Ratios))
			}
		}
	}
	return nil
}

func (l Level) validate(units int) error {
	if l.Level == "" || l.Unit == "" || l.Footprint <= 0 {
		return errors.New("no level name, unit or footprint")
	}
	if err := l.Provenance.validate("measured"); err != nil {
		return err
	}
	if l.Sets == nil {
		return errors.New("no sets: a level with nothing coupled has an empty list")
	}
	if !(l.Threshold >= 1) || l.NullSpread < 0 || l.ThresholdRule == "" {
		return fmt.Errorf("threshold %v from null spread %v", l.Threshold, l.NullSpread)
	}
	if l.Pairs <= 0 || l.Pairs > l.PairsTotal || l.PairsTotal != units*(units-1) || l.Coupled > l.Pairs {
		return fmt.Errorf("%d pairs of %d measured, %d coupled", l.Pairs, l.PairsTotal, l.Coupled)
	}
	if l.Launches <= 0 || l.Discards < 0 || l.Discards > l.Launches {
		return fmt.Errorf("%d launches, %d discarded", l.Launches, l.Discards)
	}
	seen := make([]bool, units)
	for _, s := range l.Sets {
		if len(s) < 2 {
			return fmt.Errorf("set %v has fewer than two units", s)
		}
		for _, sm := range s {
			if sm < 0 || sm >= units || seen[sm] {
				return fmt.Errorf("unit %d is in two sets or is not one of %d", sm, units)
			}
			seen[sm] = true
		}
	}
	if (len(l.Sets) == 0) != (l.Coupled == 0) {
		return fmt.Errorf("%d sets from %d coupled pairs", len(l.Sets), l.Coupled)
	}
	return nil
}

func (p Provenance) validate(source string) error {
	if p.Source != source || p.Instrument == "" || p.Date.IsZero() {
		return fmt.Errorf("provenance %+v: want source %q, an instrument and a date", p, source)
	}
	if source == "measured" && (p.Commit == "" || p.Raw == "") {
		return errors.New("a measured value needs the commit and raw file it came from")
	}
	return nil
}

// Encode returns r as indented JSON with a trailing newline. It refuses a
// record that does not validate.
func (r Record) Encode() ([]byte, error) {
	if err := r.Validate(); err != nil {
		return nil, err
	}
	b, err := json.MarshalIndent(r, "", "\t")
	if err != nil {
		return nil, fmt.Errorf("smtopology: encode record: %w", err)
	}
	return append(b, '\n'), nil
}

// DecodeRecord decodes and validates one record. An unknown field is an
// error, since a field this version does not know may change what the
// others mean.
func DecodeRecord(data []byte) (Record, error) {
	var r Record
	dec := json.NewDecoder(bytes.NewReader(data))
	dec.DisallowUnknownFields()
	if err := dec.Decode(&r); err != nil {
		return Record{}, fmt.Errorf("smtopology: decode record: %w", err)
	}
	if dec.More() {
		return Record{}, errors.New("smtopology: decode record: data after the record")
	}
	if err := r.Validate(); err != nil {
		return Record{}, err
	}
	return r, nil
}
