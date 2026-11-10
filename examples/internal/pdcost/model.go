package pdcost

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"maps"
	"math"
	"os"
	"reflect"
	"sort"
	"strings"

	"github.com/tmc/lib/nvidia/x/runid"
)

// Shape identifies the model and KV layout a cost model describes.
type Shape struct {
	// ConfigSHA256 binds compute dimensions and other model configuration
	// beyond the explicit KV layout. Callers supply the expected config hash.
	ConfigSHA256 string `json:"config_sha256"`
	Model        string `json:"model"`
	DType        string `json:"dtype"`
	Layers       int    `json:"layers"`
	KVHeads      int    `json:"kv_heads"`
	HeadDim      int    `json:"head_dim"`
	ElementBytes int    `json:"element_bytes"`
}

// Source binds a fit to the bytes of one measured capture.
type Source struct {
	Path   string `json:"path"`
	SHA256 string `json:"sha256"`
}

// MeasurementNative and MeasurementSynthetic label how input times were obtained.
const (
	MeasurementNative    = "native"
	MeasurementSynthetic = "synthetic"
)

// Provenance identifies the workload, hardware and input artifacts.
// Run, when present, is the measured run's full identity; its commit,
// driver and model config must agree with the fields here.
type Provenance struct {
	Kind     string    `json:"measurement_kind"`
	Commit   string    `json:"commit"`
	GPU      string    `json:"gpu"`
	Driver   string    `json:"driver"`
	Workload string    `json:"workload"`
	Shape    Shape     `json:"shape"`
	Sources  []Source  `json:"sources"`
	Run      *runid.ID `json:"run,omitempty"`
}

// Composition is the token-row composition of one step. ContextTokens is
// the mean context length across active sequences, as recorded by the capture.
type Composition struct {
	DecodeRows    int `json:"decode_rows"`
	PromptRows    int `json:"prompt_rows"`
	ContextTokens int `json:"context_tokens"`
}

// Sample records measured wall time and operation times for one unique step.
// HostMS is measured host overhead outside the operation intervals. OpMS must
// use nonoverlapping operation wall intervals, not summed per-warp durations.
type Sample struct {
	ID string `json:"id"`
	Composition
	HostMS float64            `json:"host_ms"`
	StepMS float64            `json:"step_ms"`
	OpMS   map[string]float64 `json:"op_ms"`
}

// Capture is the explicit measured-step input to a fit or hold-out evaluation.
type Capture struct {
	Provenance Provenance `json:"provenance"`
	Samples    []Sample   `json:"samples"`
}

// Coefficients defines intercept + decode*D + prompt*P + context*C in ms.
type Coefficients [4]float64

// Residual records signed mean, root-mean-square, and maximum relative error.
// MaxPercent omits zero-valued observations; all operation/step observations
// used by this package must be positive.
type Residual struct {
	Samples    int     `json:"samples"`
	MeanMS     float64 `json:"mean_ms"`
	RMSMS      float64 `json:"rms_ms"`
	MaxPercent float64 `json:"max_percent"`
}

// Piece contains one affine model per operation for a decode-row band.
// A model with interpolated configuration axes has Corners in place of Ops:
// one coefficient set per corner of the axes' fitted range, where bit i of
// the corner index selects the maximum of axis i.
type Piece struct {
	DroppedDimensions map[string][]string       `json:"dropped_dimensions,omitempty"`
	MaxDecodeRows     int                       `json:"max_decode_rows"`
	Min               Composition               `json:"observed_min"`
	Max               Composition               `json:"observed_max"`
	HostMS            float64                   `json:"host_ms"`
	Ops               map[string]Coefficients   `json:"ops,omitempty"`
	Corners           []map[string]Coefficients `json:"corner_ops,omitempty"`
	Residuals         map[string]Residual       `json:"fit_residuals"`
	StepResidual      Residual                  `json:"step_fit_residual"`
}

// Model is a versioned cost model. Treat it as immutable during evaluation.
// TrainingIDs and ID-independent content hashes prevent hold-out leakage.
//
// A model fitted by FitSplit records its split and the range of the fitted
// configurations; Axes lists the configuration axes its coefficients
// interpolate over. Such a model predicts only after At binds a
// configuration. A bound model records the configuration and, in
// OutOfRange, why it lies outside the fitted range.
type Model struct {
	Version        int          `json:"version"`
	Provenance     Provenance   `json:"provenance"`
	TrainingIDs    []string     `json:"training_ids"`
	TrainingHashes []string     `json:"training_content_hashes"`
	Split          *Split       `json:"split,omitempty"`
	Range          *ConfigRange `json:"config_range,omitempty"`
	Axes           []string     `json:"interpolated_axes,omitempty"`
	Config         *Config      `json:"config,omitempty"`
	OutOfRange     []string     `json:"out_of_range,omitempty"`
	Pieces         []Piece      `json:"pieces"`
}

// Prediction contains per-operation costs, host cost, their total, and whether
// the composition lies outside the selected piece's observed bounds or the
// bound configuration lies outside the fitted configuration range.
type Prediction struct {
	HostMS       float64            `json:"host_ms"`
	OpMS         map[string]float64 `json:"op_ms"`
	StepMS       float64            `json:"step_ms"`
	Extrapolated bool               `json:"extrapolated"`
}

// Report compares a fitted model with independent measured steps.
// StepMedianPercent and StepP90Percent are nearest-rank percentiles of the
// absolute relative step error.
type Report struct {
	Ops               map[string]Residual `json:"ops"`
	Steps             Residual            `json:"steps"`
	StepMedianPercent float64             `json:"step_median_percent"`
	StepP90Percent    float64             `json:"step_p90_percent"`
	Extrapolated      int                 `json:"extrapolated"`
}

func finite(v float64) bool { return !math.IsNaN(v) && !math.IsInf(v, 0) }
func vector(c Composition) [4]float64 {
	return [4]float64{1, float64(c.DecodeRows), float64(c.PromptRows), float64(c.ContextTokens)}
}
func eval(c Coefficients, x [4]float64) float64 {
	var y float64
	for i := range c {
		y += c[i] * x[i]
	}
	return y
}
func validComposition(c Composition) bool {
	return c.DecodeRows >= 0 && c.PromptRows >= 0 && (c.DecodeRows > 0 || c.PromptRows > 0) && c.ContextTokens >= 0
}

func validateProvenance(p Provenance) error {
	if p.Kind != MeasurementNative && p.Kind != MeasurementSynthetic {
		return fmt.Errorf("pdcost: explicit native or synthetic measurement kind required")
	}
	if p.Kind == MeasurementNative && (strings.Contains(strings.ToLower(p.Commit), "synthetic") || strings.Contains(strings.ToLower(p.Driver), "synthetic")) {
		return fmt.Errorf("pdcost: synthetic identity cannot claim native measurements")
	}
	if r := p.Run; r != nil {
		if err := r.Validate(); err != nil {
			return fmt.Errorf("pdcost: run identity: %w", err)
		}
		for _, c := range []struct{ name, run, prov string }{
			{"commit", r.Commit, p.Commit},
			{"driver", r.Driver, p.Driver},
			{"config", r.Config, strings.ToLower(p.Shape.ConfigSHA256)},
		} {
			if c.run != "" && c.run != c.prov {
				return fmt.Errorf("pdcost: run identity %s %q differs from provenance %q", c.name, c.run, c.prov)
			}
		}
	}

	s := p.Shape
	config, configErr := hex.DecodeString(s.ConfigSHA256)
	if configErr != nil || len(config) != 32 {
		return fmt.Errorf("pdcost: model config digest required")
	}
	if p.Commit == "" || p.GPU == "" || p.Driver == "" || p.Workload == "" || s.Model == "" || s.DType == "" || s.Layers <= 0 || s.KVHeads <= 0 || s.HeadDim <= 0 || s.ElementBytes <= 0 || len(p.Sources) == 0 {
		return fmt.Errorf("pdcost: incomplete provenance")
	}
	for _, source := range p.Sources {
		b, err := hex.DecodeString(source.SHA256)
		if source.Path == "" || err != nil || len(b) != 32 {
			return fmt.Errorf("pdcost: invalid source digest for %q", source.Path)
		}
	}
	return nil
}

func validateCapture(c Capture) error {
	if err := validateProvenance(c.Provenance); err != nil {
		return err
	}
	if len(c.Samples) == 0 {
		return fmt.Errorf("pdcost: no measured steps")
	}
	seen := map[string]bool{}
	var ops []string
	for i, s := range c.Samples {
		if s.ID == "" || seen[s.ID] {
			return fmt.Errorf("pdcost: duplicate or missing step id %q", s.ID)
		}
		seen[s.ID] = true
		if !validComposition(s.Composition) || !finite(s.HostMS) || s.HostMS < 0 || !finite(s.StepMS) || s.StepMS <= 0 || len(s.OpMS) == 0 {
			return fmt.Errorf("pdcost: invalid measurements for step %q", s.ID)
		}
		var keys []string
		total := s.HostMS
		for op, ms := range s.OpMS {
			if op == "" || !finite(ms) || ms <= 0 {
				return fmt.Errorf("pdcost: invalid op %q in step %q", op, s.ID)
			}
			keys = append(keys, op)
			total += ms
		}
		sort.Strings(keys)
		if i == 0 {
			ops = keys
		} else if !reflect.DeepEqual(ops, keys) {
			return fmt.Errorf("pdcost: operation coverage differs in step %q", s.ID)
		}
		if total > s.StepMS+1e-6*math.Max(1, s.StepMS) {
			return fmt.Errorf("pdcost: overlapping or inconsistent operation accounting in step %q", s.ID)
		}
	}
	return verifySources(c.Provenance.Sources)
}

// CheckTarget rejects a GPU or model shape different from the fitted workload.
func (m *Model) CheckTarget(gpu string, shape Shape) error {
	if err := m.validate(); err != nil {
		return err
	}
	if gpu != m.Provenance.GPU || shape != m.Provenance.Shape {
		return fmt.Errorf("pdcost: model does not match target gpu or shape")
	}
	return nil
}

func (m *Model) validate() error {
	if m == nil || m.Version != 1 || len(m.Pieces) == 0 || len(m.TrainingIDs) == 0 || len(m.TrainingHashes) != len(m.TrainingIDs) {
		return fmt.Errorf("pdcost: invalid model")
	}
	if err := validateProvenance(m.Provenance); err != nil {
		return err
	}
	for _, hash := range m.TrainingHashes {
		data, err := hex.DecodeString(hash)
		if err != nil || len(data) != 32 {
			return fmt.Errorf("pdcost: invalid training content hash")
		}
	}
	ids := map[string]bool{}
	for _, id := range m.TrainingIDs {
		if id == "" || ids[id] {
			return fmt.Errorf("pdcost: invalid training ids")
		}
		ids[id] = true
	}
	if err := m.validateConfigs(); err != nil {
		return err
	}
	var ops []string
	for i, p := range m.Pieces {
		sets := p.Corners
		if len(m.Axes) == 0 {
			if len(p.Corners) != 0 {
				return fmt.Errorf("pdcost: invalid piece %d", i)
			}
			sets = []map[string]Coefficients{p.Ops}
		} else if p.Ops != nil || len(p.Corners) != 1<<len(m.Axes) {
			return fmt.Errorf("pdcost: invalid piece %d", i)
		}
		if p.MaxDecodeRows < 0 || (i > 0 && p.MaxDecodeRows <= m.Pieces[i-1].MaxDecodeRows) || !finite(p.HostMS) || p.HostMS < 0 {
			return fmt.Errorf("pdcost: invalid piece %d", i)
		}
		if p.Min.DecodeRows < 0 || p.Min.PromptRows < 0 || p.Min.ContextTokens < 0 || p.Max.DecodeRows < p.Min.DecodeRows || p.Max.PromptRows < p.Min.PromptRows || p.Max.ContextTokens < p.Min.ContextTokens || p.Max.DecodeRows > p.MaxDecodeRows {
			return fmt.Errorf("pdcost: invalid observed bounds")
		}
		for _, set := range sets {
			if len(set) == 0 {
				return fmt.Errorf("pdcost: invalid piece %d", i)
			}
			var keys []string
			for op, c := range set {
				if op == "" {
					return fmt.Errorf("pdcost: empty operation")
				}
				keys = append(keys, op)
				for _, v := range c {
					if !finite(v) || v < 0 {
						return fmt.Errorf("pdcost: invalid coefficients for %q", op)
					}
				}
			}
			sort.Strings(keys)
			if ops == nil {
				ops = keys
			} else if !reflect.DeepEqual(ops, keys) {
				return fmt.Errorf("pdcost: inconsistent operation coverage")
			}
		}
	}
	return nil
}

// Predict evaluates the selected decode-row piece. Negative/non-finite costs
// are rejected. Extrapolation is explicit in the result. Predict validates
// the model on every call; per-step callers should use an Evaluator.
func (m *Model) Predict(c Composition) (Prediction, error) {
	if err := m.validate(); err != nil {
		return Prediction{}, err
	}
	if len(m.Axes) > 0 {
		return Prediction{}, errUnbound
	}
	return predict(m.Pieces, c, len(m.OutOfRange) > 0)
}

var errUnbound = fmt.Errorf("pdcost: model interpolates configuration axes; bind one with At")

func predict(pieces []Piece, c Composition, outside bool) (Prediction, error) {
	if !validComposition(c) {
		return Prediction{}, fmt.Errorf("pdcost: invalid composition")
	}
	p := pieces[len(pieces)-1]
	for _, piece := range pieces {
		if c.DecodeRows <= piece.MaxDecodeRows {
			p = piece
			break
		}
	}
	out := Prediction{HostMS: p.HostMS, StepMS: p.HostMS, OpMS: make(map[string]float64, len(p.Ops)), Extrapolated: outside}
	a, b, x := vector(p.Min), vector(p.Max), vector(c)
	for i := 1; i < 4; i++ {
		if x[i] < a[i] || x[i] > b[i] {
			out.Extrapolated = true
		}
	}
	for _, op := range opNames(p.Ops) {
		coeff := p.Ops[op]
		v := eval(coeff, x)
		if !finite(v) || v < 0 {
			return Prediction{}, fmt.Errorf("pdcost: invalid prediction for %q", op)
		}
		out.OpMS[op] = v
		out.StepMS += v
	}
	if !finite(out.StepMS) || out.StepMS <= 0 {
		return Prediction{}, fmt.Errorf("pdcost: invalid step prediction")
	}
	return out, nil
}

// An Evaluator predicts step costs from a model validated once, for use on
// per-step paths. It holds its own copy of the model's pieces, so later
// changes to the model do not affect it. It is safe for concurrent use.
type Evaluator struct {
	pieces  []Piece
	outside bool
}

// Evaluator validates m and returns an Evaluator for it. A model that
// interpolates configuration axes must first be bound with At.
func (m *Model) Evaluator() (*Evaluator, error) {
	if err := m.validate(); err != nil {
		return nil, err
	}
	if len(m.Axes) > 0 {
		return nil, errUnbound
	}
	pieces := make([]Piece, len(m.Pieces))
	for i, p := range m.Pieces {
		pieces[i] = Piece{MaxDecodeRows: p.MaxDecodeRows, Min: p.Min, Max: p.Max, HostMS: p.HostMS, Ops: maps.Clone(p.Ops)}
	}
	return &Evaluator{pieces: pieces, outside: len(m.OutOfRange) > 0}, nil
}

// Predict is like Model.Predict without revalidating the model.
func (e *Evaluator) Predict(c Composition) (Prediction, error) {
	return predict(e.pieces, c, e.outside)
}

// ReadCapture decodes measured input with required sample fields and rejects
// unknown JSON fields. It does not infer measurements from missing fields.
func ReadCapture(r io.Reader) (Capture, error) {
	var c Capture
	var raw json.RawMessage
	if err := decode(r, &raw); err != nil {
		return c, err
	}
	var envelope struct {
		Samples []map[string]json.RawMessage `json:"samples"`
	}
	if err := json.Unmarshal(raw, &envelope); err != nil {
		return c, err
	}
	for _, sample := range envelope.Samples {
		for _, key := range []string{"id", "decode_rows", "prompt_rows", "context_tokens", "host_ms", "step_ms", "op_ms"} {
			v, ok := sample[key]
			if !ok || string(v) == "null" {
				return c, fmt.Errorf("pdcost: missing measurement %q", key)
			}
		}
	}
	if err := decode(bytes.NewReader(raw), &c); err != nil {
		return c, err
	}
	return c, validateCapture(c)
}

// Read decodes and validates a fitted model.
func Read(r io.Reader) (*Model, error) {
	var m Model
	if err := decode(r, &m); err != nil {
		return nil, err
	}
	if err := m.validate(); err != nil {
		return nil, err
	}
	if err := m.VerifySources(); err != nil {
		return nil, err
	}
	return &m, nil
}

// Write writes a validated model as indented JSON.
func Write(w io.Writer, m *Model) error {
	if err := m.validate(); err != nil {
		return err
	}
	e := json.NewEncoder(w)
	e.SetIndent("", "  ")
	return e.Encode(m)
}

func decode(r io.Reader, v any) error {
	d := json.NewDecoder(r)
	d.DisallowUnknownFields()
	if err := d.Decode(v); err != nil {
		return fmt.Errorf("pdcost: decode: %w", err)
	}
	var extra any
	if err := d.Decode(&extra); err != io.EOF {
		return fmt.Errorf("pdcost: trailing json data")
	}
	return nil
}

// VerifySources checks source file bytes wherever the recorded paths exist.
// Missing/remote files remain unavailable evidence; this check does not attest
// that native measurements actually ran. Internal pdcost digests are virtual.
func (m *Model) VerifySources() error {
	if err := m.validate(); err != nil {
		return err
	}
	return verifySources(m.Provenance.Sources)
}

func verifySources(sources []Source) error {
	for _, source := range sources {
		if strings.HasPrefix(source.Path, "pdcost:") {
			continue
		}
		data, err := os.ReadFile(source.Path)
		if os.IsNotExist(err) {
			continue
		}
		if err != nil {
			return fmt.Errorf("pdcost: read source %q: %w", source.Path, err)
		}
		sum := sha256.Sum256(data)
		if !strings.EqualFold(fmt.Sprintf("%x", sum), source.SHA256) {
			return fmt.Errorf("pdcost: source digest mismatch for %q", source.Path)
		}
	}
	return nil
}

// sampleHash excludes the externally assigned ID: renaming a captured step
// must not let it pass as an independent hold-out observation.
func sampleHash(s Sample) string {
	s.ID = ""
	data, _ := json.Marshal(s)
	sum := sha256.Sum256(data)
	return fmt.Sprintf("%x", sum)
}
