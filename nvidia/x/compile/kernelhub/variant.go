package kernelhub

import (
	"fmt"
	"regexp"
	"strconv"
)

// A Variant is a parsed build variant name.
type Variant struct {
	Name      string // as published, e.g. "torch213-cxx11-cu132-aarch64-linux"
	Framework string // e.g. "torch213", "torch-stable-abi29", "torch"
	Backend   string // "cu132", "rocm71", "cpu", "metal", "xpu20261", or "cuda" for Python-only
	Arch, OS  string // empty for a Python-only variant
}

var (
	variantRE = regexp.MustCompile(`^(torch(?:\d+|-stable-abi\d+)?)(?:-cxx(?:11|98))?-(cu\d+|rocm\d+|xpu\d+|cpu|metal)-([a-z0-9_]+)-(linux|darwin|windows)$`)
	noarchRE  = regexp.MustCompile(`^(torch)-(cpu|cuda|metal|rocm|tpu|xpu|universal)$`)
	cudaRE    = regexp.MustCompile(`^cu(\d+)(\d)$`)
)

// ParseVariant parses a build variant directory name.
func ParseVariant(name string) (Variant, error) {
	if m := variantRE.FindStringSubmatch(name); m != nil {
		return Variant{Name: name, Framework: m[1], Backend: m[2], Arch: m[3], OS: m[4]}, nil
	}
	if m := noarchRE.FindStringSubmatch(name); m != nil {
		return Variant{Name: name, Framework: m[1], Backend: m[2]}, nil
	}
	return Variant{}, fmt.Errorf("parse variant %q: unknown form", name)
}

// CUDA returns the CUDA version a native CUDA variant was built with:
// 13, 2 for cu132.
func (v Variant) CUDA() (major, minor int, ok bool) {
	m := cudaRE.FindStringSubmatch(v.Backend)
	if m == nil {
		return 0, 0, false
	}
	major, _ = strconv.Atoi(m[1])
	minor, _ = strconv.Atoi(m[2])
	return major, minor, true
}

// SelectVariant returns the native CUDA variant for arch and goos built
// with the newest CUDA release at or below the driver's (driverMajor,
// driverMinor), preferring the newest framework among those. Variants that
// do not parse are skipped.
func SelectVariant(names []string, arch, goos string, driverMajor, driverMinor int) (Variant, error) {
	var best Variant
	var bestCUDA int
	found := false
	for _, n := range names {
		v, err := ParseVariant(n)
		if err != nil || v.Arch != arch || v.OS != goos {
			continue
		}
		major, minor, ok := v.CUDA()
		if !ok || major*10+minor > driverMajor*10+driverMinor {
			continue
		}
		c := major*10 + minor
		if !found || c > bestCUDA || (c == bestCUDA && v.Name > best.Name) {
			best, bestCUDA, found = v, c, true
		}
	}
	if !found {
		return Variant{}, fmt.Errorf("select variant: no CUDA variant for %s-%s at or below CUDA %d.%d", arch, goos, driverMajor, driverMinor)
	}
	return best, nil
}
