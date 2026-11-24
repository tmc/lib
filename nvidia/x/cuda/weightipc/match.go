package weightipc

import (
	"fmt"
	"slices"
	"strings"
)

// MemType identifies whether a tensor resides in GPU VRAM or host DRAM.
type MemType string

const (
	// MemTypeVRAM indicates device (GPU) memory.
	MemTypeVRAM MemType = "vram"

	// MemTypeDRAM indicates host (CPU) memory. Host transfers normalize
	// device ordinals to 0.
	MemTypeDRAM MemType = "dram"
)

// ManifestMismatchError reports incompatible source and target tensor manifests
// (size, dtype, memory type, missing local tensor, null-address allocation
// violations, or exact-match failures).
type ManifestMismatchError struct {
	Reason     string
	TensorName string
	LocalOnly  []string
	SourceOnly []string
}

func (e *ManifestMismatchError) Error() string {
	if e == nil {
		return "weightipc: manifest mismatch"
	}
	var b strings.Builder
	b.WriteString("weightipc: manifest mismatch")
	if e.TensorName != "" {
		fmt.Fprintf(&b, " (tensor %q)", e.TensorName)
	}
	if e.Reason != "" {
		b.WriteString(": ")
		b.WriteString(e.Reason)
	}
	if len(e.LocalOnly) > 0 || len(e.SourceOnly) > 0 {
		fmt.Fprintf(&b, " (local_only=%d, source_only=%d)", len(e.LocalOnly), len(e.SourceOnly))
	}
	return b.String()
}

// MatchOptions configures [MatchManifest].
type MatchOptions struct {
	// RequireExactMatch rejects source-only tensors, unallocated source tensors
	// with non-zero size, and zero-match plans.
	RequireExactMatch bool
}

// TransferRange describes one matched source-to-local byte range to transfer.
type TransferRange struct {
	Name          string
	RemoteAddr    DevicePtr
	LocalAddr     DevicePtr
	NBytes        int64
	RemoteDev     int
	LocalDev      int
	RemoteMemType MemType
	LocalMemType  MemType
}

// TransferPlan is the validated output of [MatchManifest], grouped by
// [2]MemType{RemoteMemType, LocalMemType}.
type TransferPlan struct {
	MatchedTensors int
	TotalBytes     int64
	Partial        bool
	Groups         map[[2]MemType][]TransferRange
}

func normalizeMemType(mt MemType) (MemType, bool) {
	switch mt {
	case "", MemTypeVRAM:
		return MemTypeVRAM, true
	case MemTypeDRAM:
		return MemTypeDRAM, true
	default:
		return "", false
	}
}

func hasMemoryRange(nbytes int64, addr DevicePtr) bool {
	return nbytes > 0 && addr != 0
}

// MatchManifest matches source and local tensor catalogs by name, validating
// byte size, dtype, memory type, zero-byte/null-addr invariants, and name-set
// compatibility.
//
// Zero-byte tensors remain in the manifest for name validation but are excluded
// from transfer groups. Host DRAM endpoints normalize device ordinals to 0.
func MatchManifest(src, dst []TensorDesc, opts MatchOptions) (*TransferPlan, error) {
	dstByName := make(map[string]TensorDesc, len(dst))
	for _, d := range dst {
		if d.Name == "" {
			return nil, &ManifestMismatchError{Reason: "local tensor has empty name"}
		}
		if _, dup := dstByName[d.Name]; dup {
			return nil, &ManifestMismatchError{TensorName: d.Name, Reason: "duplicate local tensor"}
		}
		if d.NBytes < 0 {
			return nil, &ManifestMismatchError{TensorName: d.Name, Reason: fmt.Sprintf("negative local size %d", d.NBytes)}
		}
		dstByName[d.Name] = d
	}

	srcNames := make(map[string]struct{}, len(src))
	groups := make(map[[2]MemType][]TransferRange)
	var totalBytes int64
	matchedTensors := 0
	partial := false

	for _, s := range src {
		if s.Name == "" {
			return nil, &ManifestMismatchError{Reason: "source tensor has empty name"}
		}
		if _, dup := srcNames[s.Name]; dup {
			return nil, &ManifestMismatchError{TensorName: s.Name, Reason: "duplicate source tensor"}
		}
		if s.NBytes < 0 {
			return nil, &ManifestMismatchError{TensorName: s.Name, Reason: fmt.Sprintf("negative source size %d", s.NBytes)}
		}
		srcNames[s.Name] = struct{}{}

		d, ok := dstByName[s.Name]
		if !ok {
			continue
		}
		if d.NBytes != s.NBytes {
			return nil, &ManifestMismatchError{
				TensorName: s.Name,
				Reason:     fmt.Sprintf("size mismatch: source=%d bytes, local=%d bytes", s.NBytes, d.NBytes),
			}
		}
		if d.Dtype != s.Dtype {
			return nil, &ManifestMismatchError{
				TensorName: s.Name,
				Reason:     fmt.Sprintf("dtype mismatch: source=%q, local=%q", s.Dtype, d.Dtype),
			}
		}
		srcMT, ok := normalizeMemType(s.MemType)
		if !ok {
			return nil, &ManifestMismatchError{
				TensorName: s.Name,
				Reason:     fmt.Sprintf("unknown source memory type %q", s.MemType),
			}
		}
		dstMT, ok := normalizeMemType(d.MemType)
		if !ok {
			return nil, &ManifestMismatchError{
				TensorName: s.Name,
				Reason:     fmt.Sprintf("unknown local memory type %q", d.MemType),
			}
		}

		matchedTensors++

		if !hasMemoryRange(s.NBytes, s.Addr) {
			if s.NBytes > 0 {
				localAllocated := hasMemoryRange(d.NBytes, d.Addr)
				if opts.RequireExactMatch || localAllocated {
					return nil, &ManifestMismatchError{
						TensorName: s.Name,
						Reason:     fmt.Sprintf("has %d bytes but no source memory address", s.NBytes),
					}
				}
				partial = true
			}
			continue
		}

		if !hasMemoryRange(d.NBytes, d.Addr) {
			return nil, &ManifestMismatchError{
				TensorName: s.Name,
				Reason:     fmt.Sprintf("has %d bytes but no local memory address", d.NBytes),
			}
		}

		remoteDev := s.DeviceID
		if srcMT == MemTypeDRAM {
			remoteDev = 0
		}
		localDev := d.DeviceID
		if dstMT == MemTypeDRAM {
			localDev = 0
		}

		key := [2]MemType{srcMT, dstMT}
		groups[key] = append(groups[key], TransferRange{
			Name:          s.Name,
			RemoteAddr:    s.Addr,
			LocalAddr:     d.Addr,
			NBytes:        s.NBytes,
			RemoteDev:     remoteDev,
			LocalDev:      localDev,
			RemoteMemType: srcMT,
			LocalMemType:  dstMT,
		})
		totalBytes += s.NBytes
	}

	var localOnly []string
	for name := range dstByName {
		if _, ok := srcNames[name]; !ok {
			localOnly = append(localOnly, name)
		}
	}
	slices.Sort(localOnly)

	var sourceOnly []string
	for name := range srcNames {
		if _, ok := dstByName[name]; !ok {
			sourceOnly = append(sourceOnly, name)
		}
	}
	slices.Sort(sourceOnly)

	if len(localOnly) > 0 || (len(sourceOnly) > 0 && opts.RequireExactMatch) {
		return nil, &ManifestMismatchError{
			Reason:     "tensor name mismatch between source manifest and local catalog",
			LocalOnly:  localOnly,
			SourceOnly: sourceOnly,
		}
	}
	if len(sourceOnly) > 0 {
		partial = true
	}

	if matchedTensors == 0 && opts.RequireExactMatch {
		return nil, &ManifestMismatchError{
			Reason: "no matching tensors found",
		}
	}

	return &TransferPlan{
		MatchedTensors: matchedTensors,
		TotalBytes:     totalBytes,
		Partial:        partial,
		Groups:         groups,
	}, nil
}
