package ptxlib

import (
	"fmt"
	"strings"
)

// DefaultArch is the Blackwell GB10 physical architecture target.
const DefaultArch = "sm_121a"

// Preset defines an explicit NVRTC compiler flag configuration.
// Zero value is not usable; construct with [FastMathPreset] or
// [IEEEExactPreset].
type Preset struct {
	Name        string
	Description string
	Arch        string
	FastMath    bool
	FTZ         bool
	PrecDiv     bool
	PrecSqrt    bool
	FMAD        bool
	MaxRegs     int
	ExtraFlags  []string
}

// FastMathPreset returns an explicit fast-math NVRTC preset for hot training
// kernels. It sets --use_fast_math along with explicit --ftz=true,
// --prec-div=false, --prec-sqrt=false, and --fmad=true so kernels never
// silently inherit software IEEE-754 division slowpaths (CALL.REL.NOINC).
//
// If arch is empty, [DefaultArch] ("sm_121a") is used.
func FastMathPreset(arch string) Preset {
	if arch == "" {
		arch = DefaultArch
	}
	return Preset{
		Name:        "fast_math",
		Description: "hot-kernel preset: FTZ, approximate rcp/div/sqrt, FMA enabled",
		Arch:        arch,
		FastMath:    true,
		FTZ:         true,
		PrecDiv:     false,
		PrecSqrt:    false,
		FMAD:        true,
	}
}

// FastDivOnlyPreset returns an NVRTC preset that eliminates IEEE-754 division
// slowpaths (--prec-div=false --ftz=true) while preserving IEEE-exact square
// roots (--prec-sqrt=true) for modules mixing activations with RMSNorm rsqrtf.
//
// If arch is empty, [DefaultArch] ("sm_121a") is used.
func FastDivOnlyPreset(arch string) Preset {
	if arch == "" {
		arch = DefaultArch
	}
	return Preset{
		Name:        "fast_div_only",
		Description: "mixed-module preset: fast div/FTZ/FMA while keeping IEEE-exact sqrt/rsqrt",
		Arch:        arch,
		FastMath:    false,
		FTZ:         true,
		PrecDiv:     false,
		PrecSqrt:    true,
		FMAD:        true,
	}
}

// IEEEExactPreset returns an explicit IEEE-754 exact NVRTC preset for
// reference, parity-check, and optimizer kernels where flush-to-zero or
// approximate division must be disabled.
//
// If arch is empty, [DefaultArch] ("sm_121a") is used.
func IEEEExactPreset(arch string) Preset {
	if arch == "" {
		arch = DefaultArch
	}
	return Preset{
		Name:        "ieee_exact",
		Description: "reference/optimizer preset: IEEE-754 exact div/sqrt, no FTZ, no FMA contraction",
		Arch:        arch,
		FastMath:    false,
		FTZ:         false,
		PrecDiv:     true,
		PrecSqrt:    true,
		FMAD:        false,
	}
}

// WithMaxRegs returns a copy of p with --maxrregcount=n set (0 clears the cap).
// On sm_121a, capping at 128 prevents the 129-register occupancy cliff.
func (p Preset) WithMaxRegs(n int) Preset {
	p.MaxRegs = n
	return p
}

// WithExtraFlags returns a copy of p with additional compiler flags appended.
func (p Preset) WithExtraFlags(flags ...string) Preset {
	out := make([]string, 0, len(p.ExtraFlags)+len(flags))
	out = append(out, p.ExtraFlags...)
	out = append(out, flags...)
	p.ExtraFlags = out
	return p
}

// Validate checks p for invalid or contradictory settings.
func (p Preset) Validate() error {
	if strings.TrimSpace(p.Arch) == "" {
		return fmt.Errorf("ptxlib: preset %q has empty arch", p.Name)
	}
	if !strings.HasPrefix(p.Arch, "sm_") && !strings.HasPrefix(p.Arch, "compute_") {
		return fmt.Errorf("ptxlib: preset %q arch %q must start with sm_ or compute_", p.Name, p.Arch)
	}
	if p.MaxRegs < 0 {
		return fmt.Errorf("ptxlib: preset %q max regs %d must be >= 0", p.Name, p.MaxRegs)
	}
	if p.FastMath && (p.PrecDiv || p.PrecSqrt || !p.FTZ) {
		return fmt.Errorf("ptxlib: preset %q enables FastMath with contradictory IEEE flags (ftz=%v prec_div=%v prec_sqrt=%v)",
			p.Name, p.FTZ, p.PrecDiv, p.PrecSqrt)
	}
	return nil
}

// Flags returns the deterministic NVRTC compiler flag slice for p.
func (p Preset) Flags() []string {
	arch := p.Arch
	if arch == "" {
		arch = DefaultArch
	}
	flags := make([]string, 0, 8+len(p.ExtraFlags))
	flags = append(flags, "--gpu-architecture="+arch)
	if p.FastMath {
		flags = append(flags, "--use_fast_math")
	}
	flags = append(flags,
		fmt.Sprintf("--ftz=%t", p.FTZ),
		fmt.Sprintf("--prec-div=%t", p.PrecDiv),
		fmt.Sprintf("--prec-sqrt=%t", p.PrecSqrt),
		fmt.Sprintf("--fmad=%t", p.FMAD),
	)
	if p.MaxRegs > 0 {
		flags = append(flags, fmt.Sprintf("--maxrregcount=%d", p.MaxRegs))
	}
	flags = append(flags, p.ExtraFlags...)
	return flags
}

// NVCCFlags returns equivalent nvcc CLI flags for offline PTX/cubin
// compilation and verification.
func (p Preset) NVCCFlags() []string {
	arch := p.Arch
	if arch == "" {
		arch = DefaultArch
	}
	flags := make([]string, 0, 8+len(p.ExtraFlags))
	flags = append(flags, "-arch="+arch)
	if p.FastMath {
		flags = append(flags, "--use_fast_math")
	}
	flags = append(flags,
		fmt.Sprintf("-ftz=%t", p.FTZ),
		fmt.Sprintf("-prec-div=%t", p.PrecDiv),
		fmt.Sprintf("-prec-sqrt=%t", p.PrecSqrt),
		fmt.Sprintf("-fmad=%t", p.FMAD),
	)
	if p.MaxRegs > 0 {
		flags = append(flags, fmt.Sprintf("-maxrregcount=%d", p.MaxRegs))
	}
	flags = append(flags, p.ExtraFlags...)
	return flags
}
