package bwprobe

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"slices"
	"strconv"
	"strings"
)

// CheckVersion is the version of the encoded [Check]. Decoding refuses any
// other version.
const CheckVersion = 1

// What a check arm's buffers hold, for [Arm.Fill].
const (
	FillConstant = "constant" // every 32-bit word 1, as the first record's runs
	FillRandom   = "random"   // pseudo-random words written from the host before timing
)

// Kinds of check arm, the first element of its name.
const (
	CheckFill  = "fill"  // constant against random buffers
	CheckTimer = "timer" // a long window timed by the device and by the host
	CheckPlace = "place" // one pool size on different units
)

// CheckName returns the name of a check arm.
func CheckName(kind, fill string, pool []int) string {
	s := make([]string, len(pool))
	for i, u := range pool {
		s[i] = strconv.Itoa(u)
	}
	return kind + "/" + fill + "/" + strings.Join(s, ",")
}

// CheckPlan returns the arms that test where the DRAM copy's rate alone
// depends on what the buffers hold, on the clock that times it, and on
// which units of unit SMs its pool holds, on a device of units units.
// Every arm is the DRAM copy alone in a green context made of the named
// units. long is the window of the timer arms.
//
//   - fill: constant and random buffers on pools of the first 1, 2, 3
//     and all units;
//   - timer: the same pools, constant buffers, over a window of long ns;
//   - place: two units adjacent at every even offset and three pairs not
//     adjacent, and each single unit.
func CheckPlan(unit, units int, long uint64) ([]Arm, error) {
	if unit < 1 || units < 6 || long == 0 {
		return nil, fmt.Errorf("check plan: %d units of %d SMs, window %d", units, unit, long)
	}
	var arms []Arm
	add := func(kind, fill string, pool []int, window uint64) {
		arms = append(arms, Arm{Name: CheckName(kind, fill, pool), Kind: KindAlone, Fill: fill, Pool: pool, WindowNS: window,
			Parts: []Part{{Work: WorkDRAM, Restrict: ByGreen, SMs: unit * len(pool), Units: len(pool)}}})
	}
	first := func(k int) []int {
		p := make([]int, k)
		for i := range p {
			p[i] = i
		}
		return p
	}
	sizes := []int{1, 2, 3, units}
	for _, fill := range []string{FillConstant, FillRandom} {
		for _, k := range sizes {
			add(CheckFill, fill, first(k), 0)
		}
	}
	for _, k := range sizes {
		add(CheckTimer, FillConstant, first(k), long)
	}
	for u := 0; u+1 < units; u += 2 {
		add(CheckPlace, FillConstant, []int{u, u + 1}, 0)
	}
	for _, p := range [][]int{{0, 2}, {0, units - 1}, {1, units - 2}} {
		add(CheckPlace, FillConstant, p, 0)
	}
	for u := range units {
		add(CheckPlace, FillConstant, []int{u}, 0)
	}
	return arms, nil
}

// A Check is the record of the check arms on one device.
type Check struct {
	Version    int        `json:"version"`
	Scope      string     `json:"scope"` // always [Scope]
	Device     Device     `json:"device"`
	Conditions Conditions `json:"conditions"` // WindowNS is the short window
	Green      Green      `json:"green"`

	// Preregistered is the SHA-256 of the note, committed before the run,
	// that says what each hypothesis predicts; PreregisteredAt names it.
	Preregistered   string `json:"preregistered_sha256"`
	PreregisteredAt string `json:"preregistered_at"`

	Method string     `json:"method"`
	Rows   []CheckRow `json:"rows"`
	AA     AA         `json:"aa"`

	// Supersedes lists the alone arms of the first record whose values
	// this record replaces; empty if it replaces none.
	Supersedes  []string `json:"supersedes"`
	NotMeasured []string `json:"not_measured"`

	// Deviations lists departures from the preregistration and findings
	// it did not anticipate; empty if there are none.
	Deviations []string   `json:"deviations"`
	Provenance Provenance `json:"provenance"`
}

// A CheckRow is one check arm: the DRAM copy alone in one green context.
type CheckRow struct {
	Arm      string `json:"arm"`
	Fill     string `json:"fill"`
	Pool     []int  `json:"pool"` // units by index
	SMs      int    `json:"sms"`
	WindowNS int64  `json:"window_ns"`
	N        int    `json:"n"`
	Rate     Spread `json:"rate"` // bytes per second, timed by %globaltimer
	Discards int    `json:"discards"`
	SMsSeen  []int  `json:"sms_seen"`

	// TimerRatio is, for timer arms, the device span of the launch over
	// the host's wall time from launch to the end of the wait, per
	// process: below 1 by the launch and wait overhead if the two clocks
	// agree.
	TimerRatio *Spread `json:"timer_ratio,omitempty"`
}

// ReduceCheck turns the samples of check arms into rows and the A/A
// control of aa against of, as [Reduce] does for the record's arms.
func ReduceCheck(samples []Sample, aa, of string) ([]CheckRow, AA) {
	pp, arms, names := byArm(samples)
	meta := make(map[string]Sample)
	ratios := make(map[string]map[int][]float64)
	for _, s := range samples {
		if _, ok := meta[s.Arm]; !ok {
			meta[s.Arm] = s
		}
		if s.Discard != "" || s.HostNS <= 0 || !strings.HasPrefix(s.Arm, CheckTimer+"/") {
			continue
		}
		if ratios[s.Arm] == nil {
			ratios[s.Arm] = make(map[int][]float64)
		}
		ratios[s.Arm][s.Process] = append(ratios[s.Arm][s.Process], float64(s.DeviceNS)/float64(s.HostNS))
	}
	var rows []CheckRow
	for _, name := range names {
		p := pp[name]
		if len(p.rates) == 0 {
			continue
		}
		m := meta[name]
		var rates []float64
		for _, r := range p.rates {
			rates = append(rates, r[0])
		}
		row := CheckRow{Arm: name, Fill: m.Fill, Pool: m.Pool, SMs: arms[name].Parts[0].SMs, WindowNS: int64(m.WindowNS),
			N: len(p.rates), Rate: spread(rates), Discards: p.discards, SMsSeen: p.sms[0]}
		if rs := ratios[name]; len(rs) > 0 {
			var v []float64
			for _, x := range rs {
				sum := 0.0
				for _, r := range x {
					sum += r
				}
				v = append(v, sum/float64(len(x)))
			}
			s := spread(v)
			row.TimerRatio = &s
		}
		rows = append(rows, row)
	}
	var c AA
	if a, b := pp[aa], pp[of]; a != nil && b != nil {
		var v []float64
		for proc, r := range a.rates {
			if d, ok := b.rates[proc]; ok && d[0] > 0 {
				v = append(v, r[0]/d[0])
			}
		}
		if len(v) > 0 {
			c = AA{Arm: aa, Of: of, N: len(v), Ratio: spread(v)}
		}
	}
	return rows, c
}

// Validate reports whether c is a complete, self-consistent check record
// of this version.
func (c Check) Validate() error {
	fail := func(format string, args ...any) error {
		return fmt.Errorf("bwprobe: check: "+format, args...)
	}
	if c.Version != CheckVersion {
		return fail("version %d, want %d", c.Version, CheckVersion)
	}
	// The envelope shares its checks with Record's.
	r := Record{Version: RecordVersion, Scope: c.Scope, Device: c.Device, Conditions: c.Conditions, Green: c.Green}
	if err := r.validateEnvelope(); err != nil {
		return fail("%v", err)
	}
	if !hexSHA256.MatchString(c.Preregistered) || c.PreregisteredAt == "" || strings.ContainsAny(c.PreregisteredAt, `\`) || strings.HasPrefix(c.PreregisteredAt, "/") {
		return fail("preregistration %q at %q: want its SHA-256 and a repository path", c.Preregistered, c.PreregisteredAt)
	}
	if c.Method == "" || len(c.Rows) == 0 {
		return fail("no method or no rows")
	}
	units := c.Green.units()
	seen := make(map[string]bool)
	timer := false
	for _, row := range c.Rows {
		kind, _, _ := strings.Cut(row.Arm, "/")
		if row.Arm != CheckName(kind, row.Fill, row.Pool) || !slices.Contains([]string{CheckFill, CheckTimer, CheckPlace}, kind) || seen[row.Arm] {
			return fail("row %q: name, kind or fill does not match, or repeated", row.Arm)
		}
		seen[row.Arm] = true
		if row.Fill != FillConstant && row.Fill != FillRandom {
			return fail("%s: fill %q", row.Arm, row.Fill)
		}
		if len(row.Pool) == 0 || row.SMs != len(row.Pool)*c.Green.Unit {
			return fail("%s: %d SMs from %d units of %d", row.Arm, row.SMs, len(row.Pool), c.Green.Unit)
		}
		for i, u := range row.Pool {
			if u < 0 || u >= units || (i > 0 && u <= row.Pool[i-1]) {
				return fail("%s: pool %v is not ascending units of %d", row.Arm, row.Pool, units)
			}
		}
		if row.WindowNS <= 0 || row.N <= 0 || row.N > c.Conditions.Processes || row.Discards < 0 || !row.Rate.valid() {
			return fail("%s: window %d, n %d, rate %+v", row.Arm, row.WindowNS, row.N, row.Rate)
		}
		if err := checkSMs(row.SMsSeen, row.SMs, c.Device.SMs); err != nil {
			return fail("%s: %v", row.Arm, err)
		}
		if (row.TimerRatio != nil) != (kind == CheckTimer) {
			return fail("%s: a timer ratio is present exactly on timer arms", row.Arm)
		}
		if row.TimerRatio != nil {
			// No bound beyond a valid spread: a clock that runs fast is
			// what the timer arms look for.
			if !row.TimerRatio.valid() {
				return fail("%s: timer ratio %+v", row.Arm, *row.TimerRatio)
			}
			timer = true
		}
	}
	if !timer {
		return fail("no timer arm")
	}
	if !seen[c.AA.Arm] || !seen[c.AA.Of] || c.AA.Arm == c.AA.Of || c.AA.N <= 0 || !c.AA.Ratio.valid() {
		return fail("A/A control %+v", c.AA)
	}
	if c.Supersedes == nil {
		return fail("supersedes must be a list, empty if nothing is superseded")
	}
	for _, s := range c.Supersedes {
		if !strings.HasPrefix(s, KindAlone+"/") {
			return fail("supersedes %q: not an alone arm", s)
		}
	}
	if c.Deviations == nil || slices.Contains(c.Deviations, "") {
		return fail("deviations must be a list of statements, empty if there are none")
	}
	if err := c.Provenance.validate(); err != nil {
		return fail("%v", err)
	}
	return nil
}

// Encode returns c as indented JSON with a trailing newline. It refuses a
// record that does not validate.
func (c Check) Encode() ([]byte, error) {
	if err := c.Validate(); err != nil {
		return nil, err
	}
	b, err := json.MarshalIndent(c, "", "\t")
	if err != nil {
		return nil, fmt.Errorf("bwprobe: encode check: %w", err)
	}
	return append(b, '\n'), nil
}

// DecodeCheck decodes and validates one check record, refusing unknown
// fields as [DecodeRecord] does.
func DecodeCheck(data []byte) (Check, error) {
	var c Check
	dec := json.NewDecoder(bytes.NewReader(data))
	dec.DisallowUnknownFields()
	if err := dec.Decode(&c); err != nil {
		return Check{}, fmt.Errorf("bwprobe: decode check: %w", err)
	}
	if dec.More() {
		return Check{}, errors.New("bwprobe: decode check: data after the record")
	}
	if err := c.Validate(); err != nil {
		return Check{}, err
	}
	return c, nil
}
