package cudasass

import (
	"debug/elf"
	"errors"
	"fmt"
	"io"
	"strconv"
	"strings"

	"github.com/tmc/lib/nvidia/x/elfinspect"
)

// A Target is the compilation target of a cubin: an SM number and the
// feature-set suffix, "" for the baseline, "f" for family-specific or "a"
// for architecture-specific code.
type Target struct {
	SM     int    // 103 for sm_103a
	Suffix string // "", "f" or "a"
}

// ParseTarget parses an sm_XY, sm_XYf or sm_XYa name.
func ParseTarget(s string) (Target, error) {
	rest, ok := strings.CutPrefix(s, "sm_")
	if !ok || rest == "" {
		return Target{}, fmt.Errorf("cudasass: target %q is not sm_XY", s)
	}
	var t Target
	if c := rest[len(rest)-1]; c == 'a' || c == 'f' {
		t.Suffix, rest = string(c), rest[:len(rest)-1]
	}
	n, err := strconv.Atoi(rest)
	if err != nil || n < 10 {
		return Target{}, fmt.Errorf("cudasass: target %q is not sm_XY", s)
	}
	t.SM = n
	return t, nil
}

// String returns the target's sm_XY name, such as "sm_103a".
func (t Target) String() string { return "sm_" + strconv.Itoa(t.SM) + t.Suffix }

// Major and Minor return the compute capability the target names.
func (t Target) Major() int { return t.SM / 10 }
func (t Target) Minor() int { return t.SM % 10 }

// RunsOn reports whether code compiled for t may run on a device of
// compute capability major.minor, by the rules NVIDIA documents:
//
//   - Architecture-specific code ("a") runs only on the exact compute
//     capability it was compiled for (CUDA C++ Programming Guide,
//     section 5.1.2.1, "Architecture-Specific Features").
//   - Family-specific code ("f") runs on later members of the same family
//     (section 5.1.2.2 and its Table 31, "Family-Specific Compatibility":
//     compute_100f on 10.0, 10.3 and 10.7, compute_103f on 10.3 and 10.7,
//     compute_120f on 12.0 and 12.1). Every row of that table is the same
//     major version at an equal or higher minor version.
//   - Baseline code runs on devices of the same major version at an equal
//     or higher minor version (nvcc documentation, section 5.3,
//     "Application Compatibility": sm_80 code runs on all CC 8.x GPUs).
//
// Binary code never runs across major versions.
func (t Target) RunsOn(major, minor int) bool {
	if major != t.Major() {
		return false
	}
	if t.Suffix == "a" {
		return minor == t.Minor()
	}
	return minor >= t.Minor()
}

// ErrNoTargetOption reports a cubin whose .note.nv.tkinfo records no -arch
// option, so its feature-set suffix is unknown.
var ErrNoTargetOption = errors.New("cudasass: no -arch option in .note.nv.tkinfo")

// ReadTarget returns the target the cubin in r was compiled for.
//
// The ELF header's e_flags record the SM number but not the suffix: ptxas
// 13.5 writes the same e_flags for sm_103, sm_103f and sm_103a. The suffix
// is read from the "-arch sm_XYs" option ptxas records in the
// .note.nv.tkinfo note. ReadTarget returns an error wrapping
// [ErrNoTargetOption], naming the tools whose notes carry no option, if no
// note records that option, and an error if
// two notes record different targets.
//
// The header's SM may be later than the option's. A CUDA 13.5 driver on a
// compute capability 12.1 device holds an sm_120 or sm_120f image with its
// e_flags SM rewritten to 121 and no other byte changed, and that is the
// image a capture of the loaded module records. ReadTarget accepts such an
// image only if the option's target runs on the header's compute
// capability (see [Target.RunsOn]), which rules out architecture-specific
// code and other major versions, and returns the option's target, not the
// header's. Any other disagreement is an error.
func ReadTarget(r io.ReaderAt) (Target, error) {
	sm, err := elfinspect.Arch(r)
	if err != nil {
		return Target{}, fmt.Errorf("cudasass: read target: %w", err)
	}
	f, err := elfinspect.OpenCubin(r)
	if err != nil {
		return Target{}, fmt.Errorf("cudasass: read target: %w", err)
	}
	defer f.Close()
	var opts, noArch []string // -arch options; tools whose notes have none
	for _, sec := range f.Sections {
		if sec.Type != elf.SHT_NOTE {
			continue
		}
		data, err := sec.Data()
		if err != nil {
			return Target{}, fmt.Errorf("cudasass: read %s: %w", sec.Name, err)
		}
		for len(data) > 0 {
			name, typ, desc, rest, err := nextNote(data, f.ByteOrder)
			if err != nil || len(rest) >= len(data) {
				break
			}
			data = rest
			if name != tkinfoName || typ != tkinfoType {
				continue
			}
			options, err := tkinfoString(desc, f.ByteOrder, tkinfoToolOptions)
			if err != nil {
				return Target{}, fmt.Errorf("cudasass: %s: %w", sec.Name, err)
			}
			if opt := archOption(options); opt != "" {
				opts = append(opts, opt)
				continue
			}
			tc, err := parseTKInfo(desc, f.ByteOrder)
			if err != nil {
				return Target{}, fmt.Errorf("cudasass: %s: %w", sec.Name, err)
			}
			noArch = append(noArch, tc.Tool+" "+tc.Version)
		}
	}
	if len(opts) == 0 {
		if len(noArch) == 0 {
			return Target{}, fmt.Errorf("cudasass: read target of sm_%d image: no .note.nv.tkinfo note: %w", sm, ErrNoTargetOption)
		}
		return Target{}, fmt.Errorf("cudasass: read target of sm_%d image: notes by %s: %w", sm, strings.Join(noArch, ", "), ErrNoTargetOption)
	}
	t, err := parseArchOption(opts[0])
	if err != nil {
		return Target{}, fmt.Errorf("cudasass: read target: tkinfo -arch %q: %w", opts[0], err)
	}
	for _, opt := range opts[1:] {
		if u, err := parseArchOption(opt); err != nil || u != t {
			return Target{}, fmt.Errorf("cudasass: read target: tkinfo -arch %s disagrees with -arch %s", opt, t)
		}
	}
	if t.SM != sm && !t.RunsOn(sm/10, sm%10) {
		return Target{}, fmt.Errorf("cudasass: read target: tkinfo -arch %s disagrees with header sm_%d", t, sm)
	}
	return t, nil
}

// parseArchOption parses an -arch option's value. Besides ptxas's sm_XY,
// sm_XYf and sm_XYa it reads "SM75", the spelling of CUDA 13's internal
// assembler (tool "nvasm_internal") in cuBLASLt 13.10's sm_75 and sm_80
// images, as baseline sm_75. That assembler records no suffix in any of
// the 60 images measured, all of which cuobjdump names without one.
func parseArchOption(s string) (Target, error) {
	if n, ok := strings.CutPrefix(s, "SM"); ok && n != "" && strings.Trim(n, "0123456789") == "" {
		return ParseTarget("sm_" + n)
	}
	return ParseTarget(s)
}

// archOption returns the value of the -arch option in a ptxas option
// string, such as "sm_103a" in "-v  -arch sm_103a -m 64 ".
func archOption(options string) string {
	fields := strings.Fields(options)
	for i, f := range fields {
		switch {
		case f == "-arch" || f == "--gpu-name":
			if i+1 < len(fields) {
				return fields[i+1]
			}
		case strings.HasPrefix(f, "-arch="):
			return strings.TrimPrefix(f, "-arch=")
		case strings.HasPrefix(f, "--gpu-name="):
			return strings.TrimPrefix(f, "--gpu-name=")
		}
	}
	return ""
}
