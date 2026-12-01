//go:build !tpu

package main

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"sort"
	"time"

	"github.com/tmc/lib/nvidia/cublaslt"
)

// serveTuneCacheKey identifies a cuBLASLt matrix multiply plan for disk
// caching of empirical autotuning results. It holds every input to the
// heuristic's candidate list and to the choice among them: the device, its
// compute capability, the driver, CUDA and cuBLASLt versions, the
// descriptors the plan is built from (operand and compute types, layouts,
// transposition and epilogue), the shape, whether the plan accumulates
// into D, whether it may split k, the workspace limit, and the tolerance a
// candidate must meet against the plan's default algorithm, or whether it
// must reproduce the default bit for bit.
type serveTuneCacheKey struct {
	DeviceName        string  `json:"device_name"`
	ComputeCapability string  `json:"compute_capability"`
	DriverRelease     string  `json:"driver_release"`
	CUDAVersion       int     `json:"cuda_version"`
	CUBLASLtVersion   int     `json:"cublaslt_version"`
	Dtype             string  `json:"dtype"`
	Descriptors       string  `json:"descriptors"`
	M                 int     `json:"m"`
	N                 int     `json:"n"`
	K                 int     `json:"k"`
	Accumulate        bool    `json:"accumulate"`
	SplitK            bool    `json:"split_k"`
	WorkspaceBytes    uint64  `json:"workspace_bytes"`
	Tolerance         float64 `json:"tolerance"`
	Exact             bool    `json:"exact,omitempty"`
}

// serveTuneHost is the part of a tuning cache key that the device, the
// driver, the libraries and the step's workspace determine.
type serveTuneHost struct {
	DeviceName        string
	ComputeCapability string // "12.1"
	DriverRelease     string // kernel driver release, "" where unknown
	CUDAVersion       int    // cuDriverGetVersion, 13000 for CUDA 13.0
	CUBLASLtVersion   int    // major*10000 + minor*100 + patch
	WorkspaceBytes    uint64
}

// key returns the cache key of an m×n×k plan with fp8 or bfloat16
// operands, tuned under serveTuneMatch(fp8, exact).
func (h serveTuneHost) key(m, n, k int, fp8, accumulate, splitK, exact bool) serveTuneCacheKey {
	dtype := "bf16"
	if fp8 {
		dtype = "fp8"
	}
	return serveTuneCacheKey{
		DeviceName:        h.DeviceName,
		ComputeCapability: h.ComputeCapability,
		DriverRelease:     h.DriverRelease,
		CUDAVersion:       h.CUDAVersion,
		CUBLASLtVersion:   h.CUBLASLtVersion,
		Dtype:             dtype,
		Descriptors:       servePlanDescriptorsFor(fp8, m, n, k).String(),
		M:                 m,
		N:                 n,
		K:                 k,
		Accumulate:        accumulate,
		SplitK:            splitK,
		WorkspaceBytes:    h.WorkspaceBytes,
		Tolerance:         serveTuneTolerance(fp8),
		Exact:             exact,
	}
}

// servePlanDescriptors holds what a plan's cuBLASLt descriptors are built
// from. newServePlanDType builds them from it and the cache key records
// it, so a change to either is a change to both.
type servePlanDescriptors struct {
	compute       cublaslt.ComputeType
	scale, in     cublaslt.DataType
	out           cublaslt.DataType
	transA        cublaslt.CublasoperationT
	scaled        bool     // A and B scale pointers are set (fp8)
	w, x, d       [3]int64 // rows, columns, leading dimension
	epilogueLabel string
}

func servePlanDescriptorsFor(fp8 bool, m, n, k int) servePlanDescriptors {
	d := servePlanDescriptors{
		compute:       cublaslt.Compute32F,
		scale:         cublaslt.R32F,
		in:            cublaslt.R16BF,
		out:           cublaslt.R32F,
		transA:        cublaslt.CublasOpT,
		w:             [3]int64{int64(k), int64(n), int64(k)},
		x:             [3]int64{int64(k), int64(m), int64(k)},
		d:             [3]int64{int64(n), int64(m), int64(n)},
		epilogueLabel: "default", // no epilogue attribute is set; beta is Accumulate
	}
	if fp8 {
		d.in, d.scaled = cublaslt.R8F_E4M3, true
	}
	return d
}

func (d servePlanDescriptors) String() string {
	return fmt.Sprintf("compute=%d scale=%d in=%d out=%d transa=%d scaled=%t w=%v x=%v d=%v epilogue=%s",
		d.compute, d.scale, d.in, d.out, d.transA, d.scaled, d.w, d.x, d.d, d.epilogueLabel)
}

// nvidiaDriverRelease returns the kernel driver release, such as
// "580.95.05", from /proc/driver/nvidia/version, or "" where that file
// does not exist.
func nvidiaDriverRelease() string {
	b, err := os.ReadFile("/proc/driver/nvidia/version")
	if err != nil {
		return ""
	}
	return driverReleaseOf(b)
}

// driverReleaseOf extracts the release from the first line of
// /proc/driver/nvidia/version: the first dotted number after "Module".
func driverReleaseOf(b []byte) string {
	line, _, _ := bytes.Cut(b, []byte("\n"))
	_, rest, ok := bytes.Cut(line, []byte("Module"))
	if !ok {
		return ""
	}
	for _, f := range bytes.Fields(rest) {
		if isDottedNumber(f) {
			return string(f)
		}
	}
	return ""
}

func isDottedNumber(b []byte) bool {
	dots := 0
	for i, c := range b {
		switch {
		case c >= '0' && c <= '9':
		case c == '.' && i > 0 && i < len(b)-1 && b[i-1] != '.':
			dots++
		default:
			return false
		}
	}
	return dots > 0
}

// serveTuneTolerance returns the largest difference from the default
// algorithm's output, relative to that output's largest magnitude, that
// autotuning accepts in a candidate under serve.cublaslt_autotune_tolerance.
//
// For fp8 it is zero: a candidate must reproduce the default bit for bit.
// A split-k pick at one row count but not another makes a sequence's
// tokens depend on the rows batched with it, because each fp8 layer
// requantizes its inputs and so amplifies the difference. On an L4 every
// unsplit fp8 candidate matches the default exactly while every split-k
// one differs by up to 4.4e-4. fp8 plans exclude split-k algorithms when
// they are built; this check is the second line of defense.
//
// The bfloat16 defaults already differ across row counts, so for bfloat16
// the tolerance only rejects a wrong product: candidates there differ
// from the default by at most 1.7e-5.
func serveTuneTolerance(fp8 bool) float64 {
	if fp8 {
		return 0
	}
	return 1e-3
}

// serveTuneAgrees reports whether got differs from ref by at most tol
// times the largest magnitude in ref. A NaN in either never agrees, and
// a zero tol requires got to equal ref element by element.
func serveTuneAgrees(ref, got []float32, tol float64) bool {
	if len(ref) != len(got) {
		return false
	}
	var scale float64
	for _, v := range ref {
		scale = max(scale, math.Abs(float64(v)))
	}
	bound := tol * scale
	for i, v := range ref {
		d := math.Abs(float64(got[i]) - float64(v))
		if !(d <= bound) {
			return false
		}
	}
	return true
}

// serveTuneMatch returns the predicate autotuning uses to decide whether a
// candidate's output got computes what the default's output ref does. With
// exact set, the default, every float32 must have the default's bits, so
// that a step computes the same bits whichever candidate it picked. Under
// serve.cublaslt_autotune_tolerance exact is false, and outputs must agree
// to within serveTuneTolerance(fp8) (see serveTuneAgrees).
func serveTuneMatch(fp8, exact bool) func(ref, got []float32) bool {
	if exact {
		return serveTuneBitsEqual
	}
	tol := serveTuneTolerance(fp8)
	return func(ref, got []float32) bool { return serveTuneAgrees(ref, got, tol) }
}

// serveTuneBitsEqual reports whether got and ref hold the same float32
// bits, element by element.
func serveTuneBitsEqual(ref, got []float32) bool {
	if len(ref) != len(got) {
		return false
	}
	for i, v := range ref {
		if math.Float32bits(got[i]) != math.Float32bits(v) {
			return false
		}
	}
	return true
}

// serveTuneInputFP8 returns n pseudo-random finite E4M3 codes of either
// sign, the input autotuning compares candidates on.
func serveTuneInputFP8(n int, r *rand.Rand) []byte {
	b := make([]byte, n)
	for i := range b {
		b[i] = byte(r.IntN(0x7f)) | byte(r.IntN(2))<<7 // 0x7f and 0xff are NaN
	}
	return b
}

// serveTuneInputBF16 returns n pseudo-random normally distributed
// bfloat16 values.
func serveTuneInputBF16(n int, r *rand.Rand) []uint16 {
	b := make([]uint16, n)
	for i := range b {
		b[i] = uint16(math.Float32bits(float32(r.NormFloat64())) >> 16)
	}
	return b
}

// serveTuneCacheEntry stores the winning algorithm descriptor and workspace
// size for a serveTuneCacheKey.
type serveTuneCacheEntry struct {
	Key           serveTuneCacheKey `json:"key"`
	AlgoData      [8]uint64         `json:"algo_data"`
	WorkspaceSize uint              `json:"workspace_size"`
	DurationNs    int64             `json:"duration_ns,omitempty"`
}

func serveTuneCacheDir() string {
	base, err := os.UserCacheDir()
	if err != nil || base == "" {
		return ""
	}
	return filepath.Join(base, "llama-infer", "cublaslt-tune")
}

func serveTuneCachePath(dir string, key serveTuneCacheKey) (string, error) {
	if dir == "" {
		return "", fmt.Errorf("empty cache directory")
	}
	b, err := json.Marshal(key)
	if err != nil {
		return "", err
	}
	sum := sha256.Sum256(b)
	return filepath.Join(dir, hex.EncodeToString(sum[:])+".json"), nil
}

func loadServeTuneCache(dir string, key serveTuneCacheKey) (serveTuneCacheEntry, bool) {
	path, err := serveTuneCachePath(dir, key)
	if err != nil {
		return serveTuneCacheEntry{}, false
	}
	data, err := os.ReadFile(path)
	if err != nil {
		return serveTuneCacheEntry{}, false
	}
	var entry serveTuneCacheEntry
	if err := json.Unmarshal(data, &entry); err != nil {
		return serveTuneCacheEntry{}, false
	}
	if entry.Key != key || uint64(entry.WorkspaceSize) > key.WorkspaceBytes {
		return serveTuneCacheEntry{}, false
	}
	return entry, true
}

func saveServeTuneCache(dir string, entry serveTuneCacheEntry) error {
	path, err := serveTuneCachePath(dir, entry.Key)
	if err != nil {
		return err
	}
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return err
	}
	data, err := json.Marshal(entry)
	if err != nil {
		return err
	}
	tmp, err := os.CreateTemp(dir, ".tune-*.tmp")
	if err != nil {
		return err
	}
	tmpName := tmp.Name()
	if _, err := tmp.Write(data); err != nil {
		_ = tmp.Close()
		_ = os.Remove(tmpName)
		return err
	}
	if err := tmp.Close(); err != nil {
		_ = os.Remove(tmpName)
		return err
	}
	return os.Rename(tmpName, path)
}

// servePlanMonotonicViolations reports any pair of consecutive widths (m1 < m2)
// where the smaller width m1 has a strictly slower duration than the larger
// width m2.
func servePlanMonotonicViolations(op string, widths []int, times map[int]time.Duration) []string {
	sorted := append([]int(nil), widths...)
	sort.Ints(sorted)
	var violations []string
	for i := 0; i+1 < len(sorted); i++ {
		m1, m2 := sorted[i], sorted[i+1]
		t1, ok1 := times[m1]
		t2, ok2 := times[m2]
		if !ok1 || !ok2 {
			continue
		}
		if t1 > t2 {
			violations = append(violations, fmt.Sprintf("%s: m=%d (%v) slower than m=%d (%v)", op, m1, t1, m2, t2))
		}
	}
	return violations
}
