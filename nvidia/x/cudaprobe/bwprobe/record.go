package bwprobe

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"regexp"
	"slices"
	"strings"
	"time"
)

// RecordVersion is the version of the encoded [Record]. Decoding refuses
// any other version.
const RecordVersion = 1

// Scope is the statement every [Record] carries.
const Scope = "one device's measurement: valid only for the device, driver and probe revision it names"

// A Record is what the probe measured on one device: how the throughput
// of a DRAM-bound copy grows with the SMs it runs on, and how it and a
// second launch on a disjoint set of SMs divide the device when both run
// at once.
type Record struct {
	Version    int        `json:"version"`
	Scope      string     `json:"scope"` // always [Scope]
	Device     Device     `json:"device"`
	Conditions Conditions `json:"conditions"`
	Green      Green      `json:"green"`
	Method     string     `json:"method"`
	Works      []WorkSpec `json:"works"`
	Alone      []Alone    `json:"alone"`
	Pairs      []Pair     `json:"pairs"`
	Streams    []Streams  `json:"streams"`
	AA         AA         `json:"aa"`

	// NotMeasured names what a reader might expect here and the probe
	// left out.
	NotMeasured []string   `json:"not_measured"`
	Provenance  Provenance `json:"provenance"`
}

// Device names the device as the driver reports it.
type Device struct {
	Name              string `json:"name"`               // cuDeviceGetName
	ComputeCapability string `json:"compute_capability"` // "major.minor"
	SMs               int    `json:"sms"`                // CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT
	L2Bytes           int    `json:"l2_bytes"`           // CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE
}

// Conditions records what the measurement was taken with and under.
type Conditions struct {
	CUDADriver   int    `json:"cuda_driver"`             // cuDriverGetVersion, such as 13050
	KernelDriver string `json:"kernel_driver,omitempty"` // NVIDIA kernel module version
	NVRTC        string `json:"nvrtc"`                   // "major.minor" of the compiler of the kernels
	Platform     string `json:"platform"`                // GOOS/GOARCH of the measuring processes
	Processes    int    `json:"processes"`               // fresh processes, each running every arm
	Reps         int    `json:"reps"`                    // runs of each arm per process
	LeadNS       int64  `json:"lead_ns"`                 // device time from the first block's start to the window
	WindowNS     int64  `json:"window_ns"`               // the timed window of every launch

	// OtherComputeProcesses is the most compute processes of other
	// programs the driver listed on the device before and after the
	// run, or -1 if it could not be asked.
	OtherComputeProcesses int `json:"other_compute_processes"`
}

// Green is how the probe split the device's SMs for its green contexts.
// The driver splits them into Groups groups of Granule SMs; the probe
// builds every pool from whole units of Unit SMs, each a run of whole
// groups, so that it has few pool sizes to sweep.
type Green struct {
	Granule            int  `json:"granule"`  // SMs per group the driver makes
	Groups             int  `json:"groups"`   // groups the driver makes
	Unit               int  `json:"unit_sms"` // SMs per pool unit: a multiple of Granule
	IgnoreCoscheduling bool `json:"ignore_coscheduling"`

	// Pools says how the green contexts' SMs were chosen, so that a
	// reader knows what they were not drawn along.
	Pools string `json:"pools"`
}

// A WorkSpec describes one kind of work the arms run.
type WorkSpec struct {
	Work            string `json:"work"`
	Kernel          string `json:"kernel"`
	RateUnit        string `json:"rate_unit"`
	WorkingSetBytes int64  `json:"working_set_bytes"` // read plus written; 0 for none
	CodeBytes       int    `json:"code_bytes"`        // the kernel's .text section in the CUBIN
	Method          string `json:"method"`
}

// Alone is one launch's rate with nothing else running.
type Alone struct {
	Work     string `json:"work"`
	Restrict string `json:"restrict"`
	SMs      int    `json:"sms"`
	N        int    `json:"n"` // processes
	Rate     Spread `json:"rate"`
	Discards int    `json:"discards"`
	SMsSeen  []int  `json:"sms_seen"` // %smid of the blocks of every counted run, ascending
}

// A Side is one launch of a pair: its rate, and its rate over the same
// work alone on as many SMs, per process.
type Side struct {
	Work    string `json:"work"`
	SMs     int    `json:"sms"`
	Rate    Spread `json:"rate"`
	OfAlone Spread `json:"of_alone"`
	SMsSeen []int  `json:"sms_seen"` // %smid of the blocks of every counted run, ascending
}

// A Pair is two launches in green contexts on disjoint SMs, timed over
// one window.
type Pair struct {
	A        Side    `json:"a"`
	B        Side    `json:"b"` // always the DRAM copy
	N        int     `json:"n"`
	Sum      *Spread `json:"sum,omitempty"`      // both in bytes: the two rates added
	OfUnion  *Spread `json:"of_union,omitempty"` // same work: the sum over that work alone on both shares
	Overlap  Spread  `json:"overlap"`            // share of the window both were counting
	Discards int     `json:"discards"`
}

// Streams is n DRAM copies at once, each in its own green context, the
// contexts together holding every group the driver makes.
type Streams struct {
	Launches int    `json:"launches"` // n
	Equal    bool   `json:"equal"`    // every share holds as many SMs
	Shares   []Side `json:"shares"`
	Total    Spread `json:"total"` // bytes per second: the shares' rates added, per process
	N        int    `json:"n"`     // processes
	Overlap  Spread `json:"overlap"`
	Discards int    `json:"discards"`
}

// AA is the control: an alone arm run again under another name, as the
// ratio of the two per process.
type AA struct {
	Arm   string `json:"arm"`
	Of    string `json:"of"`
	N     int    `json:"n"`
	Ratio Spread `json:"ratio"`
}

// Provenance says what produced the record: the probe's revision in the
// repository, the date, the raw sample file by base name and digest, and
// the kernel source and binary by digest.
type Provenance struct {
	Commit       string    `json:"commit"`
	Date         time.Time `json:"date"`
	Raw          string    `json:"raw"`
	RawSHA256    string    `json:"raw_sha256"`
	SourceSHA256 string    `json:"source_sha256"`
	CubinSHA256  string    `json:"cubin_sha256"`
}

var (
	hexCommit = regexp.MustCompile(`^[0-9a-f]{7,40}$`)
	hexSHA256 = regexp.MustCompile(`^[0-9a-f]{64}$`)
)

func (s Spread) valid() bool {
	ok := func(x float64) bool { return x > 0 && !math.IsInf(x, 0) }
	return ok(s.Min) && ok(s.Max) && s.Min <= s.Median && s.Median <= s.Max
}

// Validate reports whether r is a complete, self-consistent record of
// this version.
func (r Record) Validate() error {
	fail := func(format string, args ...any) error {
		return fmt.Errorf("bwprobe: record: "+format, args...)
	}
	if r.Version != RecordVersion {
		return fail("version %d, want %d", r.Version, RecordVersion)
	}
	if err := r.validateEnvelope(); err != nil {
		return fail("%v", err)
	}
	d, c, g := r.Device, r.Conditions, r.Green
	pooled := g.Unit * g.units() // SMs the pools can hold
	if r.Method == "" {
		return fail("no method")
	}
	works := make(map[string]bool)
	for _, w := range r.Works {
		per, unit := PerUnit(w.Work)
		if !slices.Contains([]string{WorkDRAM, WorkL2, WorkFMA}, w.Work) || works[w.Work] || per <= 0 || w.RateUnit != unit || w.Kernel == "" || w.Method == "" || w.WorkingSetBytes < 0 || w.CodeBytes <= 0 {
			return fail("work %+v unknown, repeated or incomplete", w)
		}
		works[w.Work] = true
	}
	if !works[WorkDRAM] {
		return fail("no DRAM work")
	}
	if len(r.Alone) == 0 || len(r.Pairs) == 0 {
		return fail("%d alone arms and %d pairs; want both", len(r.Alone), len(r.Pairs))
	}
	seen := make(map[string]bool)
	for _, a := range r.Alone {
		name := AloneName(Part{Work: a.Work, Restrict: a.Restrict, SMs: a.SMs})
		if !works[a.Work] || (a.Restrict != ByGrid && a.Restrict != ByGreen) || a.SMs < 1 || a.SMs > d.SMs || seen[name] {
			return fail("alone %s: unknown, repeated or off the device", name)
		}
		if a.Restrict == ByGreen && (a.SMs%g.Unit != 0 || a.SMs > pooled) {
			return fail("alone %s: not whole units of %d", name, g.Unit)
		}
		if a.N <= 0 || a.N > c.Processes || a.Discards < 0 || !a.Rate.valid() {
			return fail("alone %s: n %d of %d, rate %+v", name, a.N, c.Processes, a.Rate)
		}
		if err := checkSMs(a.SMsSeen, a.SMs, d.SMs); err != nil {
			return fail("alone %s: %v", name, err)
		}
		seen[name] = true
	}
	for _, p := range r.Pairs {
		name := PairName(Part{Work: p.A.Work, SMs: p.A.SMs}, Part{Work: p.B.Work, SMs: p.B.SMs})
		if seen[name] {
			return fail("%s repeated", name)
		}
		seen[name] = true
		for _, s := range []Side{p.A, p.B} {
			if !works[s.Work] || s.SMs < g.Unit || s.SMs%g.Unit != 0 || !s.Rate.valid() || !s.OfAlone.valid() {
				return fail("%s: side %+v", name, s)
			}
			if err := checkSMs(s.SMsSeen, s.SMs, d.SMs); err != nil {
				return fail("%s: side %s: %v", name, s.Work, err)
			}
		}
		for _, sm := range p.A.SMsSeen {
			if _, ok := slices.BinarySearch(p.B.SMsSeen, sm); ok {
				return fail("%s: SM %d ran blocks of both sides", name, sm)
			}
		}
		if p.B.Work != WorkDRAM || p.A.SMs+p.B.SMs > pooled {
			return fail("%s: the second side must be the DRAM copy and the two must fit %d SMs", name, pooled)
		}
		if p.N <= 0 || p.N > c.Processes || p.Discards < 0 || !p.Overlap.valid() || p.Overlap.Max > 1 {
			return fail("%s: n %d, overlap %+v", name, p.N, p.Overlap)
		}
		_, ua := PerUnit(p.A.Work)
		_, ub := PerUnit(p.B.Work)
		if (p.Sum != nil) != (ua == ub) || (p.Sum != nil && !p.Sum.valid()) {
			return fail("%s: a sum is present exactly when both rates are in one unit", name)
		}
		if (p.OfUnion != nil) != (p.A.Work == p.B.Work) || (p.OfUnion != nil && !p.OfUnion.valid()) {
			return fail("%s: a ratio to the union is present exactly when both sides do one work", name)
		}
	}
	launches := make(map[int]bool)
	for _, x := range r.Streams {
		parts := make([]Part, len(x.Shares))
		for i, sh := range x.Shares {
			parts[i] = Part{SMs: sh.SMs}
		}
		name := StreamsName(parts)
		if seen[name] {
			return fail("%s repeated", name)
		}
		seen[name] = true
		if x.Launches < 1 || x.Launches != len(x.Shares) {
			return fail("%s: %d launches, %d shares", name, x.Launches, len(x.Shares))
		}
		total, equal := 0, true
		for i, sh := range x.Shares {
			if sh.Work != WorkDRAM || sh.SMs < g.Unit || sh.SMs%g.Unit != 0 || !sh.Rate.valid() || !sh.OfAlone.valid() {
				return fail("%s: share %+v", name, sh)
			}
			if err := checkSMs(sh.SMsSeen, sh.SMs, d.SMs); err != nil {
				return fail("%s: share %d: %v", name, i, err)
			}
			for _, other := range x.Shares[:i] {
				for _, sm := range sh.SMsSeen {
					if _, ok := slices.BinarySearch(other.SMsSeen, sm); ok {
						return fail("%s: SM %d ran blocks of two shares", name, sm)
					}
				}
			}
			total += sh.SMs
			equal = equal && sh.SMs == x.Shares[0].SMs
		}
		if total != pooled || equal != x.Equal {
			return fail("%s: shares hold %d SMs of %d in units, equal %v", name, total, pooled, x.Equal)
		}
		if x.N <= 0 || x.N > c.Processes || x.Discards < 0 || !x.Total.valid() || !x.Overlap.valid() || x.Overlap.Max > 1 {
			return fail("%s: n %d, total %+v, overlap %+v", name, x.N, x.Total, x.Overlap)
		}
		launches[x.Launches] = true
	}
	if !launches[1] || !launches[2] {
		return fail("streams of 1 and 2 launches are required, have %v", launches)
	}
	if r.AA.Arm == "" || !seen[r.AA.Of] || r.AA.N <= 0 || r.AA.N > c.Processes || !r.AA.Ratio.valid() {
		return fail("A/A control %+v", r.AA)
	}
	if err := r.Provenance.validate(); err != nil {
		return fail("%v", err)
	}
	return nil
}

// units returns how many pool units the driver's groups make.
func (g Green) units() int {
	if g.Unit <= 0 {
		return 0
	}
	return g.Granule * g.Groups / g.Unit
}

// validateEnvelope checks the scope, device, conditions and split, which
// a [Check] shares.
func (r Record) validateEnvelope() error {
	if r.Scope != Scope {
		return fmt.Errorf("scope %q, want %q", r.Scope, Scope)
	}
	d := r.Device
	if strings.TrimSpace(d.Name) == "" || d.ComputeCapability == "" || d.SMs < 2 || d.L2Bytes <= 0 {
		return fmt.Errorf("device %+v lacks a name, compute capability, SMs or L2 size", d)
	}
	c := r.Conditions
	if c.CUDADriver <= 0 || c.NVRTC == "" || c.Platform == "" || c.Processes <= 0 || c.Reps <= 0 || c.LeadNS <= 0 || c.WindowNS <= 0 || c.OtherComputeProcesses < -1 {
		return fmt.Errorf("conditions %+v incomplete", c)
	}
	g := r.Green
	if g.Granule <= 0 || g.Groups < 2 || g.Granule*g.Groups > d.SMs || g.Pools == "" ||
		g.Unit < g.Granule || g.Unit%g.Granule != 0 || g.units() < 2 {
		return fmt.Errorf("green split of %d groups of %d on %d SMs in units of %d", g.Groups, g.Granule, d.SMs, g.Unit)
	}
	return nil
}

func (pv Provenance) validate() error {
	if !hexCommit.MatchString(pv.Commit) || pv.Date.IsZero() {
		return fmt.Errorf("provenance needs the probe's commit in the repository and a date, have %q", pv.Commit)
	}
	if pv.Raw == "" || strings.ContainsAny(pv.Raw, `/\`) {
		return fmt.Errorf("raw file %q: want a base name", pv.Raw)
	}
	for _, h := range []string{pv.RawSHA256, pv.SourceSHA256, pv.CubinSHA256} {
		if !hexSHA256.MatchString(h) {
			return fmt.Errorf("digest %q is not a hex SHA-256", h)
		}
	}
	return nil
}

// checkSMs reports whether seen is an ascending list of distinct SMs of
// the device, at least as many as the launch had blocks.
func checkSMs(seen []int, blocks, sms int) error {
	if len(seen) < blocks || len(seen) > sms {
		return fmt.Errorf("%d SMs seen for %d blocks on %d SMs", len(seen), blocks, sms)
	}
	for i, sm := range seen {
		if sm < 0 || sm >= sms || (i > 0 && sm <= seen[i-1]) {
			return fmt.Errorf("SMs seen %v: not ascending distinct SMs of %d", seen, sms)
		}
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
		return nil, fmt.Errorf("bwprobe: encode record: %w", err)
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
		return Record{}, fmt.Errorf("bwprobe: decode record: %w", err)
	}
	if dec.More() {
		return Record{}, errors.New("bwprobe: decode record: data after the record")
	}
	if err := r.Validate(); err != nil {
		return Record{}, err
	}
	return r, nil
}

// Lookup returns the alone arm of the given work and restriction on sms
// SMs.
func (r Record) Lookup(work, restrict string, sms int) (Alone, bool) {
	for _, a := range r.Alone {
		if a.Work == work && a.Restrict == restrict && a.SMs == sms {
			return a, true
		}
	}
	return Alone{}, false
}
