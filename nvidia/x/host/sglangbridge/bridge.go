package sglangbridge

import (
	"bytes"
	_ "embed"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"strings"
)

// SchemaVersion is the manifest schema identifier written by [MarshalManifest]
// and accepted by [ParseManifest] and sglang_override.py.
const SchemaVersion = "sglang-op-override/v1"

// ShimFilename is the filename written by [WriteShim].
const ShimFilename = "sglang_override.py"

// maxBlockThreads is the architectural upper bound on threads per CUDA block.
const maxBlockThreads = 1024

//go:embed sglang_override.py
var overrideShim []byte

// Dim3 specifies a three-dimensional CUDA thread block shape.
type Dim3 struct {
	X int `json:"x"`
	Y int `json:"y"`
	Z int `json:"z"`
}

// Validate reports whether d describes a valid non-empty CUDA block dimension.
func (d Dim3) Validate() error {
	if d.X <= 0 || d.Y <= 0 || d.Z <= 0 {
		return fmt.Errorf("block_dim dimensions must be positive, got (%d, %d, %d)", d.X, d.Y, d.Z)
	}
	// Check overflow before multiplying.
	if d.X > maxBlockThreads || d.Y > maxBlockThreads || d.Z > maxBlockThreads {
		return fmt.Errorf("block_dim (%d, %d, %d) exceeds %d threads per block", d.X, d.Y, d.Z, maxBlockThreads)
	}
	if d.X*d.Y*d.Z > maxBlockThreads {
		return fmt.Errorf("block_dim (%d, %d, %d) = %d exceeds %d threads per block", d.X, d.Y, d.Z, d.X*d.Y*d.Z, maxBlockThreads)
	}
	return nil
}

// Tolerance bounds the acceptable numerical drift between stock and override
// kernel outputs. Non-finite values are always rejected regardless of tolerance.
type Tolerance struct {
	MaxAbs float64 `json:"max_abs"`
	RMSE   float64 `json:"rmse"`
}

// Validate reports whether t has finite, non-negative bounds.
func (t Tolerance) Validate() error {
	if math.IsNaN(t.MaxAbs) || math.IsInf(t.MaxAbs, 0) || t.MaxAbs < 0 {
		return fmt.Errorf("tolerance max_abs must be finite and non-negative, got %v", t.MaxAbs)
	}
	if math.IsNaN(t.RMSE) || math.IsInf(t.RMSE, 0) || t.RMSE < 0 {
		return fmt.Errorf("tolerance rmse must be finite and non-negative, got %v", t.RMSE)
	}
	return nil
}

// OpSpec configures a single SGLang operator override backed by a CUBIN symbol.
type OpSpec struct {
	Namespace string    `json:"namespace"`
	OpName    string    `json:"op_name"`
	Symbol    string    `json:"symbol"`
	CubinPath string    `json:"cubin_path"`
	GridExpr  string    `json:"grid_expr"`
	BlockDim  Dim3      `json:"block_dim"`
	Tolerance Tolerance `json:"tolerance"`
}

// QualifiedName returns the torch.library operator name "<namespace>::<op_name>".
func (s OpSpec) QualifiedName() string {
	return s.Namespace + "::" + s.OpName
}

// Validate checks that all fields of s are well-formed.
func (s OpSpec) Validate() error {
	if !isIdent(s.Namespace) {
		return fmt.Errorf("invalid namespace %q: must be a non-empty identifier", s.Namespace)
	}
	if !isIdent(s.OpName) {
		return fmt.Errorf("invalid op_name %q: must be a non-empty identifier", s.OpName)
	}
	if strings.TrimSpace(s.Symbol) == "" || strings.ContainsAny(s.Symbol, " \t\r\n\x00") {
		return fmt.Errorf("invalid symbol %q: must be non-empty without whitespace or NUL", s.Symbol)
	}
	if strings.TrimSpace(s.CubinPath) == "" || strings.ContainsRune(s.CubinPath, 0) {
		return fmt.Errorf("invalid cubin_path %q: must be non-empty without NUL", s.CubinPath)
	}
	if strings.TrimSpace(s.GridExpr) == "" || strings.ContainsRune(s.GridExpr, 0) {
		return fmt.Errorf("invalid grid_expr %q: must be non-empty", s.GridExpr)
	}
	if err := s.BlockDim.Validate(); err != nil {
		return fmt.Errorf("%s: %w", s.QualifiedName(), err)
	}
	if err := s.Tolerance.Validate(); err != nil {
		return fmt.Errorf("%s: %w", s.QualifiedName(), err)
	}
	return nil
}

// OverrideConfig is the top-level JSON manifest consumed by sglang_override.py.
type OverrideConfig struct {
	Version       string   `json:"version"`
	HotswapAddr   string   `json:"hotswap_addr,omitempty"`
	ParityCheck   bool     `json:"parity_check,omitempty"`
	ReloadOnMtime bool     `json:"reload_on_mtime,omitempty"`
	Ops           []OpSpec `json:"ops"`
}

// Validate checks the schema version, optional hotswap address, and every op.
func (c OverrideConfig) Validate() error {
	if c.Version != "" && c.Version != SchemaVersion {
		return fmt.Errorf("unsupported manifest version %q (want %q)", c.Version, SchemaVersion)
	}
	if c.HotswapAddr != "" && !strings.HasPrefix(c.HotswapAddr, "unix:") && !strings.HasPrefix(c.HotswapAddr, "tcp:") {
		return fmt.Errorf("invalid hotswap_addr %q: must start with unix: or tcp:", c.HotswapAddr)
	}
	if len(c.Ops) == 0 {
		return errors.New("manifest must define at least one op")
	}
	seen := make(map[string]struct{}, len(c.Ops))
	for i, op := range c.Ops {
		if err := op.Validate(); err != nil {
			return fmt.Errorf("ops[%d]: %w", i, err)
		}
		qname := op.QualifiedName()
		if _, dup := seen[qname]; dup {
			return fmt.Errorf("duplicate operator %q", qname)
		}
		seen[qname] = struct{}{}
	}
	return nil
}

// MarshalManifest validates cfg, fills in [SchemaVersion] when empty, and
// encodes cfg as formatted JSON.
func MarshalManifest(cfg OverrideConfig) ([]byte, error) {
	if cfg.Version == "" {
		cfg.Version = SchemaVersion
	}
	if err := cfg.Validate(); err != nil {
		return nil, fmt.Errorf("sglangbridge: marshal manifest: %w", err)
	}
	b, err := json.MarshalIndent(cfg, "", "  ")
	if err != nil {
		return nil, fmt.Errorf("sglangbridge: marshal manifest: %w", err)
	}
	return append(b, '\n'), nil
}

// ParseManifest decodes and validates a JSON manifest, rejecting unknown fields
// and trailing tokens.
func ParseManifest(data []byte) (OverrideConfig, error) {
	dec := json.NewDecoder(bytes.NewReader(data))
	dec.DisallowUnknownFields()
	var cfg OverrideConfig
	if err := dec.Decode(&cfg); err != nil {
		return OverrideConfig{}, fmt.Errorf("sglangbridge: parse manifest: %w", err)
	}
	if err := dec.Decode(&struct{}{}); err != io.EOF {
		return OverrideConfig{}, errors.New("sglangbridge: parse manifest: unexpected trailing JSON data")
	}
	if cfg.Version == "" {
		return OverrideConfig{}, fmt.Errorf("sglangbridge: parse manifest: missing version (want %q)", SchemaVersion)
	}
	if err := cfg.Validate(); err != nil {
		return OverrideConfig{}, fmt.Errorf("sglangbridge: parse manifest: %w", err)
	}
	return cfg, nil
}

// WriteManifest validates cfg and writes its JSON encoding to path.
func WriteManifest(path string, cfg OverrideConfig) error {
	if strings.TrimSpace(path) == "" {
		return errors.New("sglangbridge: write manifest: empty path")
	}
	data, err := MarshalManifest(cfg)
	if err != nil {
		return err
	}
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return fmt.Errorf("sglangbridge: write manifest: %w", err)
	}
	if err := os.WriteFile(path, data, 0o644); err != nil {
		return fmt.Errorf("sglangbridge: write manifest: %w", err)
	}
	return nil
}

// ParityReport records the numerical comparison between a stock operator output
// and an override kernel output. When NonFinite > 0, MaxAbs and RMSE are nil
// and Pass is false.
type ParityReport struct {
	Op        string    `json:"op"`
	Symbol    string    `json:"symbol"`
	CubinPath string    `json:"cubin_path"`
	Elements  int       `json:"elements"`
	NonFinite int       `json:"non_finite"`
	Exact     bool      `json:"exact"`
	MaxAbs    *float64  `json:"max_abs,omitempty"`
	RMSE      *float64  `json:"rmse,omitempty"`
	Tolerance Tolerance `json:"tolerance"`
	Pass      bool      `json:"pass"`
	Reason    string    `json:"reason,omitempty"`
}

// CheckParity compares equally sized, non-empty stock and override outputs
// against spec.Tolerance. Non-finite elements in stock return an error;
// non-finite elements in override produce a failing report with NonFinite > 0
// and nil MaxAbs/RMSE.
func CheckParity(spec OpSpec, stock, override []float64) (ParityReport, error) {
	if err := spec.Tolerance.Validate(); err != nil {
		return ParityReport{}, fmt.Errorf("sglangbridge: check parity: %w", err)
	}
	if len(stock) == 0 || len(stock) != len(override) {
		return ParityReport{}, fmt.Errorf("sglangbridge: check parity: outputs must be equal and non-empty (stock=%d override=%d)", len(stock), len(override))
	}

	report := ParityReport{
		Op:        spec.QualifiedName(),
		Symbol:    spec.Symbol,
		CubinPath: spec.CubinPath,
		Elements:  len(stock),
		Exact:     true,
		Tolerance: spec.Tolerance,
	}

	var maxAbs, sumSq float64
	for i, want := range stock {
		if math.IsNaN(want) || math.IsInf(want, 0) {
			return ParityReport{}, fmt.Errorf("sglangbridge: check parity: stock element %d is non-finite (%v)", i, want)
		}
		got := override[i]
		if math.IsNaN(got) || math.IsInf(got, 0) {
			report.NonFinite++
			report.Exact = false
			continue
		}
		if math.Float64bits(got) != math.Float64bits(want) {
			report.Exact = false
		}
		diff := math.Abs(got - want)
		if diff > maxAbs {
			maxAbs = diff
		}
		sumSq += diff * diff
	}

	if report.NonFinite > 0 {
		report.Pass = false
		report.Reason = fmt.Sprintf("override contains %d non-finite value(s)", report.NonFinite)
		return report, nil
	}

	rmse := math.Sqrt(sumSq / float64(len(stock)))
	report.MaxAbs = &maxAbs
	report.RMSE = &rmse

	switch {
	case maxAbs > spec.Tolerance.MaxAbs:
		report.Pass = false
		report.Reason = fmt.Sprintf("max_abs %g exceeds tolerance %g", maxAbs, spec.Tolerance.MaxAbs)
	case rmse > spec.Tolerance.RMSE:
		report.Pass = false
		report.Reason = fmt.Sprintf("rmse %g exceeds tolerance %g", rmse, spec.Tolerance.RMSE)
	default:
		report.Pass = true
	}
	return report, nil
}

// CheckParityFloat32 widens FP32 slices to float64 and evaluates [CheckParity].
func CheckParityFloat32(spec OpSpec, stock, override []float32) (ParityReport, error) {
	if len(stock) != len(override) {
		return ParityReport{}, fmt.Errorf("sglangbridge: check parity: outputs must be equal and non-empty (stock=%d override=%d)", len(stock), len(override))
	}
	s64 := make([]float64, len(stock))
	o64 := make([]float64, len(override))
	for i := range stock {
		s64[i] = float64(stock[i])
		o64[i] = float64(override[i])
	}
	return CheckParity(spec, s64, o64)
}

// VerifyParityReceipt parses a JSON [ParityReport] emitted by sglang_override.py
// and independently verifies its fields against tol. It rejects receipts with
// non-finite outputs, missing metrics, out-of-bounds error, or Pass == false.
func VerifyParityReceipt(data []byte, tol Tolerance) (ParityReport, error) {
	if err := tol.Validate(); err != nil {
		return ParityReport{}, fmt.Errorf("sglangbridge: verify receipt: %w", err)
	}
	dec := json.NewDecoder(bytes.NewReader(data))
	dec.DisallowUnknownFields()
	var r ParityReport
	if err := dec.Decode(&r); err != nil {
		return ParityReport{}, fmt.Errorf("sglangbridge: verify receipt: %w", err)
	}
	if err := dec.Decode(&struct{}{}); err != io.EOF {
		return ParityReport{}, errors.New("sglangbridge: verify receipt: unexpected trailing JSON data")
	}
	if r.Elements <= 0 {
		return r, fmt.Errorf("sglangbridge: verify receipt: elements must be positive, got %d", r.Elements)
	}
	if r.NonFinite != 0 {
		return r, fmt.Errorf("sglangbridge: verify receipt: non_finite=%d", r.NonFinite)
	}
	if r.MaxAbs == nil || r.RMSE == nil {
		return r, errors.New("sglangbridge: verify receipt: missing max_abs or rmse")
	}
	if math.IsNaN(*r.MaxAbs) || math.IsInf(*r.MaxAbs, 0) || *r.MaxAbs < 0 {
		return r, fmt.Errorf("sglangbridge: verify receipt: invalid max_abs %v", *r.MaxAbs)
	}
	if math.IsNaN(*r.RMSE) || math.IsInf(*r.RMSE, 0) || *r.RMSE < 0 {
		return r, fmt.Errorf("sglangbridge: verify receipt: invalid rmse %v", *r.RMSE)
	}
	if *r.MaxAbs > tol.MaxAbs {
		return r, fmt.Errorf("sglangbridge: verify receipt: max_abs %g exceeds tolerance %g", *r.MaxAbs, tol.MaxAbs)
	}
	if *r.RMSE > tol.RMSE {
		return r, fmt.Errorf("sglangbridge: verify receipt: rmse %g exceeds tolerance %g", *r.RMSE, tol.RMSE)
	}
	if !r.Pass {
		return r, fmt.Errorf("sglangbridge: verify receipt: report marked failed (%s)", r.Reason)
	}
	return r, nil
}

// ShimSource returns a copy of the embedded sglang_override.py script.
func ShimSource() []byte {
	out := make([]byte, len(overrideShim))
	copy(out, overrideShim)
	return out
}

// WriteShim writes the embedded sglang_override.py script into dir, creating
// dir if it does not exist.
func WriteShim(dir string) error {
	if strings.TrimSpace(dir) == "" {
		return errors.New("sglangbridge: write shim: empty directory")
	}
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return fmt.Errorf("sglangbridge: write shim: %w", err)
	}
	dst := filepath.Join(dir, ShimFilename)
	if err := os.WriteFile(dst, overrideShim, 0o755); err != nil {
		return fmt.Errorf("sglangbridge: write shim: %w", err)
	}
	return nil
}

func isIdent(s string) bool {
	if s == "" {
		return false
	}
	for i := 0; i < len(s); i++ {
		c := s[i]
		isAlpha := (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_'
		isDigit := c >= '0' && c <= '9'
		if i == 0 && !isAlpha {
			return false
		}
		if !isAlpha && !isDigit {
			return false
		}
	}
	return true
}
