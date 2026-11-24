package checkpoint

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"strconv"
	"strings"
	"time"
)

// ManifestVersion is the current schema version written by [EncodeManifest]
// and accepted by [DecodeManifest].
const ManifestVersion = 1

const maxManifestBytes = 1 << 20 // 1 MiB

// DriverVersion is a parsed NVIDIA driver version (Major.Minor or Major.Minor.Patch).
type DriverVersion struct {
	Major int `json:"major"`
	Minor int `json:"minor"`
	Patch int `json:"patch,omitempty"`
}

// ParseDriverVersion parses "570.124" or "570.124.06".
func ParseDriverVersion(s string) (DriverVersion, error) {
	parts := strings.Split(s, ".")
	if len(parts) != 2 && len(parts) != 3 {
		return DriverVersion{}, fmt.Errorf("parse driver version %q: want Major.Minor or Major.Minor.Patch", s)
	}
	major, err := parseNonNegInt(parts[0])
	if err != nil || major <= 0 {
		return DriverVersion{}, fmt.Errorf("parse driver version %q: invalid major version", s)
	}
	minor, err := parseNonNegInt(parts[1])
	if err != nil {
		return DriverVersion{}, fmt.Errorf("parse driver version %q: invalid minor version", s)
	}
	var patch int
	if len(parts) == 3 {
		patch, err = parseNonNegInt(parts[2])
		if err != nil {
			return DriverVersion{}, fmt.Errorf("parse driver version %q: invalid patch version", s)
		}
	}
	return DriverVersion{Major: major, Minor: minor, Patch: patch}, nil
}

// String formats v as "Major.Minor.Patch" (or "Major.Minor" when Patch is 0).
func (v DriverVersion) String() string {
	if v.Patch == 0 {
		return fmt.Sprintf("%d.%d", v.Major, v.Minor)
	}
	return fmt.Sprintf("%d.%d.%d", v.Major, v.Minor, v.Patch)
}

// Compare returns -1 if v < other, 0 if v == other, and +1 if v > other.
func (v DriverVersion) Compare(other DriverVersion) int {
	if v.Major != other.Major {
		if v.Major < other.Major {
			return -1
		}
		return 1
	}
	if v.Minor != other.Minor {
		if v.Minor < other.Minor {
			return -1
		}
		return 1
	}
	if v.Patch != other.Patch {
		if v.Patch < other.Patch {
			return -1
		}
		return 1
	}
	return 0
}

// GPUInfo describes one GPU captured in a checkpoint manifest or present on a
// candidate restore host.
type GPUInfo struct {
	UUID              UUID   `json:"uuid"`
	Name              string `json:"name"`
	ComputeCapability string `json:"compute_capability"` // "major.minor", e.g. "9.0" or "12.1"
	MemoryBytes       uint64 `json:"memory_bytes"`
}

// HostInfo describes the host and GPU environment for checkpoint or restore.
type HostInfo struct {
	Arch          string        `json:"arch"`           // "amd64" or "arm64"
	KernelRelease string        `json:"kernel_release"` // non-empty uname -r string
	DriverVersion DriverVersion `json:"driver_version"`
	CUDAVersion   int           `json:"cuda_version"` // e.g. 12080 for CUDA 12.8
	CPUFeatures   []string      `json:"cpu_features,omitempty"`
	GPUs          []GPUInfo     `json:"gpus"`
}

// Manifest is the portable metadata record for a CUDA process checkpoint.
type Manifest struct {
	Version    int       `json:"version"`
	CreatedAt  time.Time `json:"created_at"`
	PID        int       `json:"pid"`
	RestoreTID int       `json:"restore_tid"`
	Source     HostInfo  `json:"source"`
	MeasuredOn string    `json:"measured_on,omitempty"`
}

// ValidateManifest checks all structural invariants on m.
func ValidateManifest(m Manifest) error {
	if m.Version != ManifestVersion {
		return fmt.Errorf("validate manifest: unsupported version %d, want %d", m.Version, ManifestVersion)
	}
	if m.CreatedAt.IsZero() {
		return fmt.Errorf("validate manifest: created_at is zero")
	}
	if m.PID < 1 || m.PID > math.MaxInt32 {
		return fmt.Errorf("validate manifest: invalid pid %d", m.PID)
	}
	if m.RestoreTID < 1 || m.RestoreTID > math.MaxInt32 {
		return fmt.Errorf("validate manifest: invalid restore_tid %d", m.RestoreTID)
	}
	if err := validateHostInfo("source", m.Source); err != nil {
		return fmt.Errorf("validate manifest: %w", err)
	}
	return nil
}

func validateHostInfo(role string, h HostInfo) error {
	if h.Arch != "amd64" && h.Arch != "arm64" {
		return fmt.Errorf("%s arch %q: want amd64 or arm64", role, h.Arch)
	}
	if strings.TrimSpace(h.KernelRelease) == "" {
		return fmt.Errorf("%s kernel_release is empty", role)
	}
	if h.DriverVersion.Major <= 0 || h.DriverVersion.Minor < 0 || h.DriverVersion.Patch < 0 {
		return fmt.Errorf("%s driver_version %s is invalid", role, h.DriverVersion)
	}
	if h.CUDAVersion <= 0 {
		return fmt.Errorf("%s cuda_version %d must be positive", role, h.CUDAVersion)
	}
	seenFeatures := make(map[string]struct{}, len(h.CPUFeatures))
	for i, f := range h.CPUFeatures {
		if strings.TrimSpace(f) == "" {
			return fmt.Errorf("%s cpu_features[%d] is empty", role, i)
		}
		if _, dup := seenFeatures[f]; dup {
			return fmt.Errorf("%s cpu_features[%d] duplicates %q", role, i, f)
		}
		seenFeatures[f] = struct{}{}
	}
	if len(h.GPUs) == 0 {
		return fmt.Errorf("%s gpus is empty", role)
	}
	seenUUIDs := make(map[UUID]struct{}, len(h.GPUs))
	for i, g := range h.GPUs {
		if g.UUID.IsZero() {
			return fmt.Errorf("%s gpus[%d] uuid is zero", role, i)
		}
		if _, dup := seenUUIDs[g.UUID]; dup {
			return fmt.Errorf("%s gpus[%d] duplicate uuid %s", role, i, g.UUID)
		}
		seenUUIDs[g.UUID] = struct{}{}
		if strings.TrimSpace(g.Name) == "" {
			return fmt.Errorf("%s gpus[%d] name is empty", role, i)
		}
		if _, _, err := parseComputeCapability(g.ComputeCapability); err != nil {
			return fmt.Errorf("%s gpus[%d] compute_capability: %w", role, i, err)
		}
		if g.MemoryBytes == 0 {
			return fmt.Errorf("%s gpus[%d] memory_bytes must be positive", role, i)
		}
	}
	return nil
}

// EncodeManifest validates m and writes it as JSON to w.
func EncodeManifest(w io.Writer, m Manifest) error {
	if w == nil {
		return fmt.Errorf("encode manifest: nil writer")
	}
	if err := ValidateManifest(m); err != nil {
		return fmt.Errorf("encode manifest: %w", err)
	}
	enc := json.NewEncoder(w)
	enc.SetIndent("", "  ")
	if err := enc.Encode(m); err != nil {
		return fmt.Errorf("encode manifest: %w", err)
	}
	return nil
}

// DecodeManifest reads and validates a JSON [Manifest] from r.
// Unknown fields, trailing data, inputs exceeding 1 MiB, and structurally
// invalid manifests are rejected.
func DecodeManifest(r io.Reader) (Manifest, error) {
	if r == nil {
		return Manifest{}, fmt.Errorf("decode manifest: nil reader")
	}
	data, err := io.ReadAll(io.LimitReader(r, maxManifestBytes+1))
	if err != nil {
		return Manifest{}, fmt.Errorf("decode manifest: %w", err)
	}
	if len(data) > maxManifestBytes {
		return Manifest{}, fmt.Errorf("decode manifest: input exceeds %d bytes", maxManifestBytes)
	}
	dec := json.NewDecoder(bytes.NewReader(data))
	dec.DisallowUnknownFields()
	var m Manifest
	if err := dec.Decode(&m); err != nil {
		return Manifest{}, fmt.Errorf("decode manifest: %w", err)
	}
	var trailing any
	if err := dec.Decode(&trailing); err != io.EOF {
		return Manifest{}, fmt.Errorf("decode manifest: trailing data after JSON object")
	}
	if err := ValidateManifest(m); err != nil {
		return Manifest{}, fmt.Errorf("decode manifest: %w", err)
	}
	return m, nil
}

func parseComputeCapability(s string) (major, minor int, err error) {
	majStr, minStr, ok := strings.Cut(s, ".")
	if !ok || strings.Contains(minStr, ".") {
		return 0, 0, fmt.Errorf("invalid compute capability %q: want major.minor", s)
	}
	major, err = parseNonNegInt(majStr)
	if err != nil || major <= 0 {
		return 0, 0, fmt.Errorf("invalid compute capability %q: major must be > 0", s)
	}
	minor, err = parseNonNegInt(minStr)
	if err != nil {
		return 0, 0, fmt.Errorf("invalid compute capability %q: minor must be >= 0", s)
	}
	return major, minor, nil
}

func parseNonNegInt(s string) (int, error) {
	if s == "" {
		return 0, fmt.Errorf("empty integer")
	}
	for i := 0; i < len(s); i++ {
		if s[i] < '0' || s[i] > '9' {
			return 0, fmt.Errorf("non-digit character in %q", s)
		}
	}
	v, err := strconv.Atoi(s)
	if err != nil || v < 0 {
		return 0, fmt.Errorf("invalid integer %q", s)
	}
	return v, nil
}
