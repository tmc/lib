package bwprobe

import (
	"bytes"
	"crypto/sha256"
	_ "embed"
	"encoding/json"
	"errors"
	"fmt"
	"slices"
	"strconv"
	"strings"
)

//go:embed owned.cu
var ownedSource string

// OwnedSource returns the CUDA source of bw_owned and bw_owned_fill. It is
// apart from [Source], so that the records of bw_copy keep naming the
// source and binary they measured.
func OwnedSource() string { return ownedSource }

// OwnedSourceSHA256 returns the hex SHA-256 of [OwnedSource].
func OwnedSourceSHA256() string { return fmt.Sprintf("%x", sha256.Sum256([]byte(ownedSource))) }

// Names of the kernels in [OwnedSource]. bw_owned takes (src, dst, slice,
// passes, ctl, lead_ns, window_ns, out) and is launched with [Threads]
// threads per block; bw_owned_fill takes (p, words, seed).
const (
	OwnedKernel     = "bw_owned"
	OwnedFillKernel = "bw_owned_fill"
)

// WorkOwned is bw_owned: each block copies chunks of a slice of the
// buffers it alone touches. A chunk is worth what one of [WorkDRAM] is.
const WorkOwned = "owned"

// OwnedVersion is the version of the encoded [Owned]. Decoding refuses any
// other version.
const OwnedVersion = 1

// Roles of an owned arm, the second element of its name.
const (
	OwnedAlone  = "alone"  // one launch, slices larger than L2, until the deadline
	OwnedOnce   = "once"   // one launch, each block copies its slice once: every counted chunk is a new address
	OwnedCached = "cached" // one launch over slices that together fit in L2 many times over
	OwnedPair   = "pair"   // two launches on disjoint pools, slices larger than L2, one deadline
	OwnedAA     = "aa"     // an alone arm again, under another name
)

// OwnedName returns the name of an owned arm of the given role and window,
// with the SMs of each launch.
func OwnedName(role string, windowNS uint64, sms ...int) string {
	s := make([]string, len(sms))
	for i, n := range sms {
		s[i] = strconv.Itoa(n)
	}
	w := "once"
	if role != OwnedOnce {
		w = strconv.FormatUint(windowNS/1_000_000, 10) + "ms"
	}
	return WorkOwned + "/" + role + "/" + w + "/" + strings.Join(s, "+")
}

// OwnedPlan returns the arms that measure bw_owned on a device of units
// units of unit SMs: alone on the first 1, 2, 3 and all units over the
// short and the long window and once; cached on the first 1 and 2 units
// over the short window; each pair that divides the units into the first
// k and the rest, for k of 1 to half the units, over the short window;
// and an A/A arm of alone on 2 units. Launches of a pair take the first
// units and the rest, in order. slice is the chunks of each block's slice
// for every role but cached, which takes small. Once arms carry a window
// of onceNS, longer than any block's single pass.
func OwnedPlan(unit, units int, slice, small, short, long, onceNS uint64) ([]Arm, error) {
	if unit < 1 || units < 6 || slice == 0 || small == 0 || short == 0 || long <= short || onceNS == 0 {
		return nil, fmt.Errorf("owned plan: %d units of %d SMs, slices %d and %d, windows %d %d %d", units, unit, slice, small, short, long, onceNS)
	}
	part := func(k int) Part { return Part{Work: WorkOwned, Restrict: ByGreen, SMs: k * unit, Units: k} }
	var arms []Arm
	one := func(role string, k int, window, chunks, passes uint64) {
		arms = append(arms, Arm{Name: OwnedName(role, window, k*unit), Kind: KindAlone, Parts: []Part{part(k)},
			WindowNS: window, SliceChunks: chunks, Passes: passes})
	}
	sizes := []int{1, 2, 3, units}
	for _, k := range sizes {
		one(OwnedAlone, k, short, slice, 0)
	}
	for _, k := range sizes {
		one(OwnedAlone, k, long, slice, 0)
	}
	for _, k := range sizes {
		one(OwnedOnce, k, onceNS, slice, 1)
	}
	for _, k := range sizes[:2] {
		one(OwnedCached, k, short, small, 0)
	}
	for k := 1; 2*k <= units; k++ {
		arms = append(arms, Arm{Name: OwnedName(OwnedPair, short, k*unit, (units-k)*unit), Kind: KindPair,
			Parts: []Part{part(k), part(units - k)}, WindowNS: short, SliceChunks: slice})
	}
	one(OwnedAA, 2, short, slice, 0)
	return arms, nil
}

// An Owned is the record of the owned arms on one device.
type Owned struct {
	Version    int        `json:"version"`
	Scope      string     `json:"scope"` // always [Scope]
	Device     Device     `json:"device"`
	Conditions Conditions `json:"conditions"` // WindowNS is the short window
	Green      Green      `json:"green"`

	// Preregistered is the SHA-256 of the note, committed before the run,
	// that says what each arm predicts; PreregisteredAt names it.
	Preregistered   string `json:"preregistered_sha256"`
	PreregisteredAt string `json:"preregistered_at"`

	Method string `json:"method"`
	// SliceBytes is the bytes of src each block of a launch owns, and
	// again of dst, in every role but cached; CachedSliceBytes in cached.
	SliceBytes       int64      `json:"slice_bytes"`
	CachedSliceBytes int64      `json:"cached_slice_bytes"`
	Rows             []OwnedRow `json:"rows"`
	AA               AA         `json:"aa"`

	// Supersedes lists the arms of the first record whose values this
	// record replaces; empty if it replaces none.
	Supersedes  []string   `json:"supersedes"`
	NotMeasured []string   `json:"not_measured"`
	Deviations  []string   `json:"deviations"` // empty if there are none
	Provenance  Provenance `json:"provenance"` // source and binary of bw_owned
}

// An OwnedRow is one owned arm.
type OwnedRow struct {
	Arm      string `json:"arm"`
	Role     string `json:"role"`
	WindowNS int64  `json:"window_ns"`
	Parts    []Side `json:"parts"` // one, or two for a pair; OfAlone unused
	N        int    `json:"n"`
	// Sum is, for a pair, the two rates added per process; Overlap the
	// share of the window both were counting.
	Sum      *Spread `json:"sum,omitempty"`
	Overlap  *Spread `json:"overlap,omitempty"`
	Discards int     `json:"discards"`
}

// ReduceOwned turns the samples of owned arms into rows and the A/A
// control of aa against of. A value is a median over processes of each
// process's mean over its counted samples.
func ReduceOwned(samples []Sample) ([]OwnedRow, AA) {
	pp, arms, names := byArm(samples)
	windows := make(map[string]uint64)
	for _, s := range samples {
		if _, ok := windows[s.Arm]; !ok {
			windows[s.Arm] = s.WindowNS
		}
	}
	var rows []OwnedRow
	var aa, of string
	for _, name := range names {
		p := pp[name]
		if len(p.rates) == 0 {
			continue
		}
		a := arms[name]
		role := strings.Split(name, "/")[1]
		row := OwnedRow{Arm: name, Role: role, WindowNS: int64(windows[name]), N: len(p.rates), Discards: p.discards}
		for i, part := range a.Parts {
			var v []float64
			for _, r := range p.rates {
				v = append(v, r[i])
			}
			row.Parts = append(row.Parts, Side{Work: part.Work, SMs: part.SMs, Rate: spread(v), SMsSeen: p.sms[i]})
		}
		if role == OwnedPair {
			var sum, ov []float64
			for proc, r := range p.rates {
				sum = append(sum, r[0]+r[1])
				ov = append(ov, p.overlap[proc])
			}
			s, o := spread(sum), spread(ov)
			row.Sum, row.Overlap = &s, &o
		}
		if role == OwnedAA {
			aa, of = name, OwnedName(OwnedAlone, windows[name], a.Parts[0].SMs)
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

// Validate reports whether o is a complete, self-consistent owned record
// of this version. Beyond the shape it checks the premise of the design:
// a block's pass over its slice, read plus written, is at least four
// times the L2 size, and the cached arms' slices together fit in half of
// it.
func (o Owned) Validate() error {
	fail := func(format string, args ...any) error {
		return fmt.Errorf("bwprobe: owned: "+format, args...)
	}
	if o.Version != OwnedVersion {
		return fail("version %d, want %d", o.Version, OwnedVersion)
	}
	r := Record{Version: RecordVersion, Scope: o.Scope, Device: o.Device, Conditions: o.Conditions, Green: o.Green}
	if err := r.validateEnvelope(); err != nil {
		return fail("%v", err)
	}
	if !hexSHA256.MatchString(o.Preregistered) || o.PreregisteredAt == "" || strings.ContainsAny(o.PreregisteredAt, `\`) || strings.HasPrefix(o.PreregisteredAt, "/") {
		return fail("preregistration %q at %q: want its SHA-256 and a repository path", o.Preregistered, o.PreregisteredAt)
	}
	l2 := int64(o.Device.L2Bytes)
	if o.SliceBytes <= 0 || o.SliceBytes%ChunkBytes != 0 || 2*o.SliceBytes < 4*l2 {
		return fail("slice of %d bytes: a block's pass must read and write at least four times the L2 size of %d", o.SliceBytes, l2)
	}
	if o.CachedSliceBytes <= 0 || o.CachedSliceBytes%ChunkBytes != 0 {
		return fail("cached slice of %d bytes", o.CachedSliceBytes)
	}
	if o.Method == "" || len(o.Rows) == 0 {
		return fail("no method or no rows")
	}
	unit := o.Green.Unit
	roles := make(map[string]bool)
	seen := make(map[string]bool)
	for _, row := range o.Rows {
		if seen[row.Arm] {
			return fail("row %q repeated", row.Arm)
		}
		seen[row.Arm] = true
		roles[row.Role] = true
		var sms []int
		for _, p := range row.Parts {
			sms = append(sms, p.SMs)
		}
		want := 1
		switch row.Role {
		case OwnedPair:
			want = 2
		case OwnedAlone, OwnedOnce, OwnedCached, OwnedAA:
		default:
			return fail("%s: role %q", row.Arm, row.Role)
		}
		if row.WindowNS <= 0 || row.Arm != OwnedName(row.Role, uint64(row.WindowNS), sms...) || len(row.Parts) != want {
			return fail("%s: name, window %d or %d parts do not match role %s", row.Arm, row.WindowNS, len(row.Parts), row.Role)
		}
		if row.N <= 0 || row.N > o.Conditions.Processes || row.Discards < 0 {
			return fail("%s: n %d, discards %d", row.Arm, row.N, row.Discards)
		}
		total := 0
		for _, p := range row.Parts {
			if p.Work != WorkOwned || p.SMs <= 0 || p.SMs%unit != 0 || !p.Rate.valid() {
				return fail("%s: part %+v", row.Arm, p)
			}
			if err := checkSMs(p.SMsSeen, p.SMs, o.Device.SMs); err != nil {
				return fail("%s: %v", row.Arm, err)
			}
			total += p.SMs
		}
		if total > o.Device.SMs {
			return fail("%s: %d SMs on a device of %d", row.Arm, total, o.Device.SMs)
		}
		if row.Role == OwnedCached && 2*o.CachedSliceBytes*int64(total) > l2/2 {
			return fail("%s: cached slices of %d bytes on %d SMs do not fit in half the L2 of %d", row.Arm, o.CachedSliceBytes, total, l2)
		}
		if (row.Sum != nil) != (row.Role == OwnedPair) || (row.Overlap != nil) != (row.Role == OwnedPair) {
			return fail("%s: a sum and overlap are present exactly on pairs", row.Arm)
		}
		if row.Role == OwnedPair {
			if !row.Sum.valid() || !row.Overlap.valid() || row.Overlap.Max > 1 {
				return fail("%s: sum %+v, overlap %+v", row.Arm, *row.Sum, *row.Overlap)
			}
			for _, sm := range row.Parts[0].SMsSeen {
				if slices.Contains(row.Parts[1].SMsSeen, sm) {
					return fail("%s: SM %d in both launches", row.Arm, sm)
				}
			}
		}
	}
	for _, role := range []string{OwnedAlone, OwnedOnce, OwnedCached} {
		if !roles[role] {
			return fail("no %s arm", role)
		}
	}
	if !seen[o.AA.Arm] || !seen[o.AA.Of] || o.AA.Arm == o.AA.Of || o.AA.N <= 0 || !o.AA.Ratio.valid() {
		return fail("A/A control %+v", o.AA)
	}
	if o.Supersedes == nil {
		return fail("supersedes must be a list, empty if nothing is superseded")
	}
	for _, s := range o.Supersedes {
		if !strings.HasPrefix(s, KindAlone+"/") && !strings.HasPrefix(s, KindPair+"/") {
			return fail("supersedes %q: not an alone or pair arm", s)
		}
	}
	if o.Deviations == nil || slices.Contains(o.Deviations, "") {
		return fail("deviations must be a list of statements, empty if there are none")
	}
	if err := o.Provenance.validate(); err != nil {
		return fail("%v", err)
	}
	return nil
}

// Encode returns o as indented JSON with a trailing newline. It refuses a
// record that does not validate.
func (o Owned) Encode() ([]byte, error) {
	if err := o.Validate(); err != nil {
		return nil, err
	}
	b, err := json.MarshalIndent(o, "", "\t")
	if err != nil {
		return nil, fmt.Errorf("bwprobe: encode owned: %w", err)
	}
	return append(b, '\n'), nil
}

// DecodeOwned decodes and validates one owned record, refusing unknown
// fields as [DecodeRecord] does.
func DecodeOwned(data []byte) (Owned, error) {
	var o Owned
	dec := json.NewDecoder(bytes.NewReader(data))
	dec.DisallowUnknownFields()
	if err := dec.Decode(&o); err != nil {
		return Owned{}, fmt.Errorf("bwprobe: decode owned: %w", err)
	}
	if dec.More() {
		return Owned{}, errors.New("bwprobe: decode owned: data after the record")
	}
	if err := o.Validate(); err != nil {
		return Owned{}, err
	}
	return o, nil
}
