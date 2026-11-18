// Hubcheck downloads and inspects GPU kernel variants from the Hugging Face
// kernel hub.
//
// Usage:
//
//	hubcheck <repo> <version> [-variant name|-all] [-json]
//
// For each variant, hubcheck verifies the repository's trusted-publisher flag
// and file SHA-256 digests, compares metadata.backend.archs against the cubins
// in .nv_fatbin, and lists each kernel's registers, spills, shared memory, and
// [cudasass.AlignedAccesses] findings.
//
// Hubcheck loads no GPU code. The exit status is 0 if every checked variant
// passed, 1 if any failed verification or inspection, and 2 for a usage or
// hub lookup error.
//
// [cudasass.AlignedAccesses]: https://pkg.go.dev/github.com/tmc/lib/nvidia/x/isa/sass#AlignedAccesses
package hubcheckcmd
