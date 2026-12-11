package cuda

import (
	"fmt"
	"strconv"
	"strings"
)

// SM identifies a CUDA streaming multiprocessor compute capability and optional
// instruction-set suffix ("" for base, "a" for architecture-accelerated, "f"
// for family-specific). The zero value is not a valid target.
type SM struct {
	Major, Minor int
	Suffix       string // "", "a", "f"
}

// ParseSM parses a CUDA compute capability or target string into an [SM].
// It accepts PTX/nvcc target spellings ("sm_90a", "compute_120", "sm_107f")
// and dotted compute capabilities ("12.1", "9.0a").
func ParseSM(s string) (SM, error) {
	raw := s
	norm := strings.ToLower(strings.TrimSpace(s))
	if norm == "" {
		return SM{}, fmt.Errorf("cuda: invalid SM %q", raw)
	}

	var prefix string
	switch {
	case strings.HasPrefix(norm, "sm_"):
		prefix = "sm_"
	case strings.HasPrefix(norm, "compute_"):
		prefix = "compute_"
	}

	if prefix != "" {
		rest := strings.TrimPrefix(norm, prefix)
		numStr, suffix := splitSMSuffix(rest)
		if !validSMSuffix(suffix) || len(numStr) < 2 {
			return SM{}, fmt.Errorf("cuda: invalid SM %q", raw)
		}
		n, err := strconv.Atoi(numStr)
		if err != nil || n < 10 {
			return SM{}, fmt.Errorf("cuda: invalid SM %q", raw)
		}
		return SM{Major: n / 10, Minor: n % 10, Suffix: suffix}, nil
	}

	majStr, minRest, ok := strings.Cut(norm, ".")
	if !ok || majStr == "" || minRest == "" {
		return SM{}, fmt.Errorf("cuda: invalid SM %q", raw)
	}
	minStr, suffix := splitSMSuffix(minRest)
	if !validSMSuffix(suffix) || minStr == "" || len(minStr) > 1 {
		return SM{}, fmt.Errorf("cuda: invalid SM %q", raw)
	}
	major, err := strconv.Atoi(majStr)
	if err != nil || major <= 0 {
		return SM{}, fmt.Errorf("cuda: invalid SM %q", raw)
	}
	minor, err := strconv.Atoi(minStr)
	if err != nil || minor < 0 || minor > 9 {
		return SM{}, fmt.Errorf("cuda: invalid SM %q", raw)
	}
	return SM{Major: major, Minor: minor, Suffix: suffix}, nil
}

func splitSMSuffix(s string) (digits, suffix string) {
	for i := 0; i < len(s); i++ {
		if s[i] < '0' || s[i] > '9' {
			return s[:i], s[i:]
		}
	}
	return s, ""
}

func validSMSuffix(suffix string) bool {
	return suffix == "" || suffix == "a" || suffix == "f"
}

// Target returns the PTX/nvcc architecture target string (e.g. "sm_89", "sm_90a", "sm_121a").
// It returns "" for a zero or invalid [SM].
func (s SM) Target() string {
	if s.Major <= 0 || s.Minor < 0 {
		return ""
	}
	return fmt.Sprintf("sm_%d%d%s", s.Major, s.Minor, s.Suffix)
}

// Base returns the unsuffixed architecture target string (e.g. "sm_89", "sm_90", "sm_121").
// It returns "" for a zero or invalid [SM].
func (s SM) Base() string {
	if s.Major <= 0 || s.Minor < 0 {
		return ""
	}
	return fmt.Sprintf("sm_%d%d", s.Major, s.Minor)
}

// Compute returns the virtual PTX architecture target string (e.g. "compute_89", "compute_90a").
// It returns "" for a zero or invalid [SM].
func (s SM) Compute() string {
	if s.Major <= 0 || s.Minor < 0 {
		return ""
	}
	return fmt.Sprintf("compute_%d%d%s", s.Major, s.Minor, s.Suffix)
}

// Number returns the compact numeric compute capability (major*10 + minor),
// or 0 for a zero or invalid [SM].
func (s SM) Number() int {
	if s.Major <= 0 || s.Minor < 0 {
		return 0
	}
	return s.Major*10 + s.Minor
}

// ArchAccelerated returns the architecture-accelerated ("a") form of s for
// Hopper and newer architectures (major >= 9, such as 90, 100, 103, 107, 110, 120, 121),
// and the unsuffixed form for earlier architectures.
func (s SM) ArchAccelerated() SM {
	if s.Major <= 0 || s.Minor < 0 {
		return SM{}
	}
	if s.Major >= 9 {
		return SM{Major: s.Major, Minor: s.Minor, Suffix: "a"}
	}
	return SM{Major: s.Major, Minor: s.Minor}
}

// Family returns the portable family-specific target for s given the CUDA
// toolkit version cudaMajor.cudaMinor. For CUDA >= 12.9, Blackwell datacenter
// (10.x) maps to sm_100f and Blackwell workstation/edge (12.x) maps to sm_120f.
// For Hopper (9.x) or CUDA < 12.9, Family falls back to [SM.ArchAccelerated].
// For architectures earlier than 9.0, Family returns the unsuffixed base SM.
func (s SM) Family(cudaMajor, cudaMinor int) SM {
	if s.Major <= 0 || s.Minor < 0 {
		return SM{}
	}
	if s.Major < 9 {
		return SM{Major: s.Major, Minor: s.Minor}
	}
	if cudaMajor > 12 || (cudaMajor == 12 && cudaMinor >= 9) {
		switch s.Major {
		case 10:
			return SM{Major: 10, Minor: 0, Suffix: "f"}
		case 12:
			return SM{Major: 12, Minor: 0, Suffix: "f"}
		}
	}
	return s.ArchAccelerated()
}

// AtLeast reports whether s has compute capability greater than or equal to major.minor.
func (s SM) AtLeast(major, minor int) bool {
	return s.Major > major || (s.Major == major && s.Minor >= minor)
}

// String returns the canonical target name, equivalent to [SM.Target].
func (s SM) String() string {
	return s.Target()
}

// SM returns the device's compute capability as an [SM] value without a suffix.
func (d *Device) SM() (SM, error) {
	if d == nil {
		return SM{}, fmt.Errorf("cuda: nil device")
	}
	major, minor, err := d.ComputeCapability()
	if err != nil {
		return SM{}, err
	}
	return SM{Major: major, Minor: minor}, nil
}

// MinPTXVersion returns the minimum PTX ISA version (major, minor) required to
// target s. It returns (0, 0) for a zero or invalid [SM].
func (s SM) MinPTXVersion() (major, minor int) {
	if s.Major <= 0 || s.Minor < 0 {
		return 0, 0
	}
	code := s.Number()
	switch code {
	case 70:
		return 6, 0
	case 72:
		return 6, 1
	case 75:
		return 6, 3
	case 80:
		return 7, 0
	case 86:
		return 7, 1
	case 87:
		return 7, 4
	case 89:
		return 7, 8
	case 90:
		if s.Suffix != "" {
			return 8, 0
		}
		return 7, 8
	case 100, 101:
		if s.Suffix == "f" {
			return 8, 8
		}
		return 8, 6
	case 103:
		return 8, 8
	case 107:
		return 9, 4
	case 110:
		return 9, 0
	case 120:
		if s.Suffix == "f" {
			return 8, 8
		}
		return 8, 7
	case 121:
		return 8, 8
	}

	switch {
	case s.Major >= 13:
		return 9, 4
	case s.Major == 12:
		return 8, 8
	case s.Major == 11:
		return 9, 0
	case s.Major == 10:
		if s.Minor >= 7 {
			return 9, 4
		}
		return 8, 8
	case s.Major == 9:
		if s.Suffix == "f" {
			return 8, 8
		}
		if s.Suffix != "" {
			return 8, 0
		}
		return 7, 8
	case s.Major == 8:
		return 7, 8
	case s.Major == 7:
		return 6, 3
	case s.Major == 6:
		return 5, 0
	default:
		return 4, 0
	}
}

// MinPTXVersion returns the minimum PTX ISA version required to target sm as a
// "major.minor" string. It returns "" for a zero or invalid [SM].
func MinPTXVersion(sm SM) string {
	maj, min := sm.MinPTXVersion()
	if maj == 0 {
		return ""
	}
	return fmt.Sprintf("%d.%d", maj, min)
}
