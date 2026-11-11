package cudadtype

import (
	"fmt"
	"maps"
	"math"
	"slices"
	"strings"
)

// A Rounding is the rule by which a value narrows to a DType.
// The zero Rounding is [RoundNearestEven].
type Rounding uint8

const (
	RoundNearestEven Rounding = iota // to nearest, ties to even, as cvt.rn
	RoundTowardZero                  // toward zero, as cvt.rz

	numRoundings
)

var roundingNames = [numRoundings]string{RoundNearestEven: "rn", RoundTowardZero: "rz"}

func (r Rounding) String() string {
	if r < numRoundings {
		return roundingNames[r]
	}
	return fmt.Sprintf("Rounding(%d)", uint8(r))
}

// MarshalText returns r's name, "rn" or "rz".
func (r Rounding) MarshalText() ([]byte, error) {
	if r >= numRoundings {
		return nil, fmt.Errorf("marshal rounding: invalid value %d", uint8(r))
	}
	return []byte(roundingNames[r]), nil
}

// UnmarshalText sets r to the Rounding named b.
func (r *Rounding) UnmarshalText(b []byte) error {
	i := slices.Index(roundingNames[:], string(b))
	if i < 0 {
		return fmt.Errorf("unknown rounding %q", b)
	}
	*r = Rounding(i)
	return nil
}

// A Site is the numerics of one rounding point in a computation: the
// format its result is stored in, the format it accumulates in before
// that, and the rule that narrows a value to either. A host reference and
// a kernel generator that read the same Site round at that point alike.
type Site struct {
	Store    DType    `json:"store"`
	Acc      DType    `json:"acc"`
	Rounding Rounding `json:"rounding,omitempty"`
}

// mantissa reports the explicit significand bits of the float DTypes a
// Site admits, or -1.
func mantissa(d DType) int {
	switch d {
	case F64:
		return 52
	case F32:
		return 23
	case F16:
		return 10
	case BF16:
		return 7
	case E4M3:
		return 3
	}
	return -1
}

// Validate reports whether s is a Site both a host and a device can honor.
// Store must be F64, F32, F16, BF16 or E4M3; E2M1 needs a block scale and
// belongs to a quantizer. Acc must be F64, F32, F16 or BF16, with at least
// Store's mantissa bits. RoundTowardZero needs a format narrower than F32,
// and every such format must be BF16.
func (s Site) Validate() error {
	if mantissa(s.Store) < 0 {
		return fmt.Errorf("store %v is not a float format a site can round to", s.Store)
	}
	if mantissa(s.Acc) < 0 || s.Acc == E4M3 {
		return fmt.Errorf("acc %v is not an accumulate format", s.Acc)
	}
	if mantissa(s.Acc) < mantissa(s.Store) {
		return fmt.Errorf("acc %v is narrower than store %v", s.Acc, s.Store)
	}
	switch s.Rounding {
	case RoundNearestEven:
	case RoundTowardZero:
		narrow := 0
		for _, d := range []DType{s.Store, s.Acc} {
			if mantissa(d) >= mantissa(F32) {
				continue
			}
			if d != BF16 {
				return fmt.Errorf("rounding rz is not defined for %v", d)
			}
			narrow++
		}
		if narrow == 0 {
			return fmt.Errorf("rounding rz with store %v and acc %v narrows nothing", s.Store, s.Acc)
		}
	default:
		return fmt.Errorf("invalid rounding %v", s.Rounding)
	}
	return nil
}

// Round returns f rounded to s.Store by s.Rounding, as the device
// conversion does. s must be valid.
func (s Site) Round(f float32) float32 { return s.round(s.Store, f) }

// Add returns acc + x accumulated in s.Acc: x and the sum are each
// rounded to Acc, as a kernel that holds x in an FP32 register, converts
// it to Acc, adds in FP32 and converts the sum to Acc does. For F64
// neither is rounded. The caller holds acc and x in float64; s must be
// valid.
func (s Site) Add(acc, x float64) float64 {
	if s.Acc == F64 {
		return acc + x
	}
	x = float64(s.round(s.Acc, float32(x)))
	return float64(s.round(s.Acc, float32(acc+x)))
}

func (s Site) round(d DType, f float32) float32 {
	if d == BF16 && s.Rounding == RoundTowardZero {
		u := math.Float32bits(f)
		if u&0x7fffffff > 0x7f800000 {
			return f
		}
		return math.Float32frombits(u &^ 0xffff)
	}
	return d.Round(f)
}

// A Plan maps site names to their numerics. A name is one or more
// dot-separated segments of lower-case letters, digits and underscores,
// each starting with a letter, such as "moe.routed".
type Plan map[string]Site

// Validate reports the first invalid name or Site of p, in name order.
func (p Plan) Validate() error {
	for _, name := range slices.Sorted(maps.Keys(p)) {
		if !validSiteName(name) {
			return fmt.Errorf("plan: invalid site name %q", name)
		}
		if err := p[name].Validate(); err != nil {
			return fmt.Errorf("plan: site %s: %w", name, err)
		}
	}
	return nil
}

// Site returns the Site named name. It is an error for p to lack it or for
// it to be invalid, so a consumer that resolves its sites through Site
// cannot round at a point the plan does not state.
func (p Plan) Site(name string) (Site, error) {
	s, ok := p[name]
	if !ok {
		return Site{}, fmt.Errorf("plan: no site %q", name)
	}
	if err := s.Validate(); err != nil {
		return Site{}, fmt.Errorf("plan: site %s: %w", name, err)
	}
	return s, nil
}

func validSiteName(name string) bool {
	if name == "" {
		return false
	}
	for seg := range strings.SplitSeq(name, ".") {
		if seg == "" || seg[0] < 'a' || seg[0] > 'z' {
			return false
		}
		for _, c := range seg {
			if !(c >= 'a' && c <= 'z' || c >= '0' && c <= '9' || c == '_') {
				return false
			}
		}
	}
	return true
}
