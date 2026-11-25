package eval

import (
	"cmp"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"hash/crc64"
	"io"
	"math"
	"slices"
)

// BufferChecksum is the digest of one explicitly described device buffer at
// a launch boundary. Snapshot is optional and uses little-endian binary32
// only when DType is "f32".
type BufferChecksum struct {
	ParamOrdinal int     `json:"param_ordinal"`
	Bytes        uint64  `json:"bytes"`
	CRC64        uint64  `json:"crc64"`
	SHA256       string  `json:"sha256"`
	DType        string  `json:"dtype,omitempty"`
	Snapshot     []byte  `json:"snapshot,omitempty"`
	MaxAbs       float64 `json:"max_abs,omitempty"`
	L2Norm       float64 `json:"l2_norm,omitempty"`
	NaNCount     uint64  `json:"nan_count,omitempty"`
	InfCount     uint64  `json:"inf_count,omitempty"`
}

var kernelBoundaryCRC = crc64.MakeTable(crc64.ECMA)

// ChecksumKernelBuffer hashes bytes copied from a declared buffer. When dtype
// is f32 it computes finite magnitude statistics and counts NaNs and infinities.
func ChecksumKernelBuffer(ordinal int, dtype string, value []byte, retain bool) (BufferChecksum, error) {
	if ordinal < 0 || len(value) == 0 || (dtype != "" && dtype != "f32") || dtype == "f32" && len(value)%4 != 0 {
		return BufferChecksum{}, fmt.Errorf("invalid buffer descriptor or extent for parameter %d", ordinal)
	}
	r := BufferChecksum{
		ParamOrdinal: ordinal, Bytes: uint64(len(value)), CRC64: crc64.Checksum(value, kernelBoundaryCRC),
		SHA256: fmt.Sprintf("%x", sha256.Sum256(value)), DType: dtype,
	}
	if retain && dtype == "f32" {
		r.Snapshot = slices.Clone(value)
	}
	if dtype == "f32" {
		var squared float64
		for len(value) != 0 {
			v := float64(math.Float32frombits(binary.LittleEndian.Uint32(value)))
			value = value[4:]
			switch {
			case math.IsNaN(v):
				r.NaNCount++
			case math.IsInf(v, 0):
				r.InfCount++
			default:
				r.MaxAbs = max(r.MaxAbs, math.Abs(v))
				squared += v * v
			}
		}
		r.L2Norm = math.Sqrt(squared)
	}
	return r, nil
}

// KernelBuffer describes device memory supplied by the workload. DevicePointer
// is an address in the CUDA context used by the workload's copy function.
type KernelBuffer struct {
	ParamOrdinal  int
	DevicePointer uint64
	Bytes         int
	DType         string
}

// ReadKernelBuffers copies the described buffers and computes their checksums.
// copyDevice must read from the launch's CUDA context and complete the copy
// before returning. Call at a quiescent input boundary and after the launch
// completes for outputs.
func ReadKernelBuffers(buffers []KernelBuffer, copyDevice func([]byte, uint64) error, retain bool) ([]BufferChecksum, error) {
	if copyDevice == nil {
		return nil, fmt.Errorf("kernel buffer reader is nil")
	}
	seen := make(map[int]bool)
	out := make([]BufferChecksum, 0, len(buffers))
	for _, b := range buffers {
		if b.ParamOrdinal < 0 || b.DevicePointer == 0 || b.Bytes <= 0 || seen[b.ParamOrdinal] {
			return nil, fmt.Errorf("invalid or duplicate descriptor for parameter %d", b.ParamOrdinal)
		}
		seen[b.ParamOrdinal] = true
		data := make([]byte, b.Bytes)
		if err := copyDevice(data, b.DevicePointer); err != nil {
			return nil, fmt.Errorf("read kernel parameter %d: %w", b.ParamOrdinal, err)
		}
		digest, err := ChecksumKernelBuffer(b.ParamOrdinal, b.DType, data, retain)
		if err != nil {
			return nil, err
		}
		out = append(out, digest)
	}
	slices.SortFunc(out, func(a, b BufferChecksum) int { return cmp.Compare(a.ParamOrdinal, b.ParamOrdinal) })
	return out, nil
}

// KernelBoundaryReceipt is the ordered boundary report of one rank. With
// cudaprof capture --parity-checksums, the workload writes it as <rank>.json
// in CUDAPROF_PARITY_DIR, using the capture's rank label (for example TP0).
type KernelBoundaryReceipt struct {
	Process  uint64                 `json:"process"`
	Launches []KernelBoundaryRecord `json:"launches"`
}

// WriteKernelBoundaryReceipt serializes the workload's completed receipt.
func WriteKernelBoundaryReceipt(w io.Writer, r KernelBoundaryReceipt) error {
	if r.Process == 0 || len(r.Launches) == 0 {
		return fmt.Errorf("kernel boundary receipt requires a process and launches")
	}
	return json.NewEncoder(w).Encode(r)
}

// KernelBoundaryRecord identifies one rank-local launch and its described
// input and output buffers.
type KernelBoundaryRecord struct {
	LaunchIndex int              `json:"launch_idx"`
	Correlation uint32           `json:"correlation"`
	Kernel      string           `json:"kernel"`
	Grid        [3]int           `json:"grid"`
	Block       [3]int           `json:"block"`
	Inputs      []BufferChecksum `json:"inputs,omitempty"`
	Outputs     []BufferChecksum `json:"outputs,omitempty"`
}

// BoundaryDifference describes the first differing rank-local launch.
type BoundaryDifference struct {
	LaunchIndex     int     `json:"launch_idx"`
	Kernel          string  `json:"kernel"`
	InputsIdentical bool    `json:"inputs_identical"`
	OutputsDiffer   bool    `json:"outputs_differ"`
	MaxAbsDiff      float64 `json:"max_abs_diff,omitempty"`
	MaxRelDiff      float64 `json:"max_rel_diff,omitempty"`
	NonfiniteDiffs  int     `json:"nonfinite_diffs,omitempty"`
	TypedComparison bool    `json:"typed_comparison"`
}

// CompareKernelBoundaries compares exact digests in launch order. A digest
// mismatch can pass a nonzero tolerance only with two verified f32 snapshots.
func CompareKernelBoundaries(a, b []KernelBoundaryRecord, absTol, relTol float64) (*BoundaryDifference, error) {
	if absTol < 0 || relTol < 0 || math.IsNaN(absTol) || math.IsNaN(relTol) || math.IsInf(absTol, 0) || math.IsInf(relTol, 0) {
		return nil, fmt.Errorf("invalid boundary tolerance")
	}
	if len(a) == 0 || len(a) != len(b) {
		return nil, fmt.Errorf("launch sequence lengths differ or are empty (%d, %d)", len(a), len(b))
	}
	for i, x := range a {
		y := b[i]
		if x.LaunchIndex != i || y.LaunchIndex != i || x.Kernel != y.Kernel || x.Grid != y.Grid || x.Block != y.Block {
			return nil, fmt.Errorf("launch sequence differs at index %d", i)
		}
	}
	for i, x := range a {
		y := b[i]
		d := &BoundaryDifference{LaunchIndex: i, Kernel: x.Kernel}
		inputsDiffer, err := compareBoundaryBuffers(x.Inputs, y.Inputs, 0, 0, nil)
		if err != nil {
			return nil, fmt.Errorf("launch %d inputs: %w", i, err)
		}
		d.InputsIdentical = !inputsDiffer
		d.OutputsDiffer, err = compareBoundaryBuffers(x.Outputs, y.Outputs, absTol, relTol, d)
		if err != nil {
			return nil, fmt.Errorf("launch %d outputs: %w", i, err)
		}
		if !d.InputsIdentical || d.OutputsDiffer {
			return d, nil
		}
	}
	return nil, nil
}

// Validate checks that a digest and any accompanying snapshot agree.
func (b BufferChecksum) Validate() error {
	digest, err := hex.DecodeString(b.SHA256)
	if b.ParamOrdinal < 0 || b.Bytes == 0 || err != nil || len(digest) != sha256.Size ||
		(b.DType != "" && b.DType != "f32") || b.DType == "f32" && b.Bytes%4 != 0 {
		return fmt.Errorf("invalid digest or descriptor for parameter %d", b.ParamOrdinal)
	}
	if len(b.Snapshot) != 0 {
		actual, err := ChecksumKernelBuffer(b.ParamOrdinal, b.DType, b.Snapshot, false)
		if err != nil || b.DType != "f32" || actual.Bytes != b.Bytes ||
			actual.CRC64 != b.CRC64 || actual.SHA256 != b.SHA256 {
			return fmt.Errorf("snapshot does not match digest for parameter %d", b.ParamOrdinal)
		}
	}
	return nil
}

func compareBoundaryBuffers(a, b []BufferChecksum, absTol, relTol float64, d *BoundaryDifference) (bool, error) {
	if len(a) != len(b) {
		return false, fmt.Errorf("buffer inventory differs")
	}
	for i, x := range a {
		y := b[i]
		if err := x.Validate(); err != nil {
			return false, err
		}
		if err := y.Validate(); err != nil {
			return false, err
		}
		if x.ParamOrdinal != y.ParamOrdinal || x.DType != y.DType || x.Bytes != y.Bytes || x.Bytes == 0 {
			return false, fmt.Errorf("buffer descriptor differs at position %d", i)
		}
		if x.CRC64 == y.CRC64 && x.SHA256 == y.SHA256 {
			continue
		}
		if d == nil || x.DType != "f32" || len(x.Snapshot) == 0 || len(y.Snapshot) == 0 {
			return true, nil
		}
		d.TypedComparison = true
		different := false
		for j := 0; j < len(x.Snapshot); j += 4 {
			p := binary.LittleEndian.Uint32(x.Snapshot[j:])
			q := binary.LittleEndian.Uint32(y.Snapshot[j:])
			if p == q {
				continue
			}
			u := float64(math.Float32frombits(p))
			v := float64(math.Float32frombits(q))
			if math.IsNaN(u) || math.IsNaN(v) || math.IsInf(u, 0) || math.IsInf(v, 0) {
				d.NonfiniteDiffs++
				different = true
				continue
			}
			abs := math.Abs(u - v)
			scale := max(math.Abs(u), math.Abs(v))
			d.MaxAbsDiff = max(d.MaxAbsDiff, abs)
			if scale != 0 {
				d.MaxRelDiff = max(d.MaxRelDiff, abs/scale)
			}
			if abs > absTol+relTol*scale || absTol == 0 && relTol == 0 {
				different = true
			}
		}
		if different {
			return true, nil
		}
	}
	return false, nil
}
