package pdcost

import (
	"errors"
	"math"
)

// Minimum chronological windows for the prefill and decode fits, and the
// decode window length in steps (EvolvingInfra 503650d, worker_model.py).
const (
	MinPrefillTrain = 16
	MinPrefillHeld  = 6
	MinDecodeTrain  = 40
	MinDecodeHeld   = 20
	DecodeWindow    = 8
)

// CausalPairs returns the causal query-key pairs of running uncached
// prompt tokens after context tokens already in the KV cache:
// uncached·context + uncached·(uncached+1)/2.
func CausalPairs(uncached, context int) float64 {
	u := float64(uncached)
	return u*float64(context) + u*(u+1)/2
}

// A PrefillPart is the slice of one prompt run in a prefill step.
// Uncached is the prompt tokens run (t_uc) and Context the tokens of the
// prompt already in the KV cache (t_c), from a prefix-cache hit or from
// earlier chunks. On the prompt's first chunk Cached is the prefix-cache
// hit and Restored the part of it restored from host memory (t_rst).
type PrefillPart struct {
	Uncached int `json:"uncached"`
	Context  int `json:"context"`
	Cached   int `json:"cached,omitempty"`
	Restored int `json:"restored,omitempty"`
}

// A PrefillStep is one measured prompt-only step. Start and End are Unix
// nanoseconds; MS is its busy time.
type PrefillStep struct {
	ID    uint64        `json:"id"`
	Start int64         `json:"start_unix_ns"`
	End   int64         `json:"end_unix_ns"`
	MS    float64       `json:"ms"`
	Parts []PrefillPart `json:"parts"`
}

// A DecodeStep is one measured decode-only step of Batch requests, each
// running Tokens tokens (1 without speculation).
type DecodeStep struct {
	ID     uint64  `json:"id"`
	Start  int64   `json:"start_unix_ns"`
	End    int64   `json:"end_unix_ns"`
	MS     float64 `json:"ms"`
	Batch  int     `json:"batch"`
	Tokens int     `json:"tokens"`
}

// PrefillSchema names the prefill features: steps, Σt_uc, ΣA and, with
// restore, Σt_rst.
func PrefillSchema(restore bool) []string {
	s := []string{"steps", "uncached", "causal_pairs"}
	if restore {
		s = append(s, "restored")
	}
	return s
}

func prefillFeatures(s PrefillStep, restore bool) []float64 {
	x := []float64{1, 0, 0}
	var r float64
	for _, p := range s.Parts {
		x[1] += float64(p.Uncached)
		x[2] += CausalPairs(p.Uncached, p.Context)
		r += float64(p.Restored)
	}
	if restore {
		x = append(x, r)
	}
	return x
}

// MoE describes a mixture-of-experts layer: each token reads TopK of
// Experts experts. A nil *MoE is a dense model.
type MoE struct {
	Experts int `json:"experts"`
	TopK    int `json:"top_k"`
}

// ExpertFraction returns φ, the expected fraction of experts read by
// tokens routed tokens: 1 - (1 - k/E)^tokens. It is 1 for a dense model
// (or k = E) when tokens > 0.
func ExpertFraction(tokens float64, m *MoE) float64 {
	if tokens <= 0 {
		return 0
	}
	if m == nil || m.TopK == m.Experts {
		return 1
	}
	return -math.Expm1(tokens * math.Log1p(-float64(m.TopK)/float64(m.Experts)))
}

// DecodeSchema names the decode features: steps, Σbatch and, for an MoE
// model, Σφ. A dense model's φ is 1 on every step, collinear with steps,
// so its term is folded into the per-step one.
func DecodeSchema(m *MoE) []string {
	s := []string{"steps", "requests"}
	if m != nil {
		s = append(s, "expert_fraction")
	}
	return s
}

func decodeFeatures(s DecodeStep, m *MoE) []float64 {
	x := []float64{1, float64(s.Batch)}
	if m != nil {
		x = append(x, ExpertFraction(float64(s.Batch*s.Tokens), m))
	}
	return x
}

func windows[S any](steps []S, size int, id func(S) uint64, span func(S) (int64, int64, float64), features func(S) []float64) []Window {
	var out []Window
	var cur Window
	var last uint64
	for _, s := range steps {
		start, end, ms := span(s)
		if cur.Steps > 0 && id(s) != last+1 {
			cur = Window{}
		}
		x := features(s)
		if cur.Steps == 0 {
			cur = Window{Start: start, Features: make([]float64, len(x))}
		}
		cur.Steps++
		cur.End, cur.MS = end, cur.MS+ms
		for j, v := range x {
			cur.Features[j] += v
		}
		last = id(s)
		if cur.Steps == size {
			out = append(out, cur)
			cur = Window{}
		}
	}
	return out
}

// PrefillWindows sums consecutive prefill steps (by ID) into windows of
// size steps; a gap starts a new window and drops the partial one.
func PrefillWindows(steps []PrefillStep, size int, restore bool) []Window {
	return windows(steps, size,
		func(s PrefillStep) uint64 { return s.ID },
		func(s PrefillStep) (int64, int64, float64) { return s.Start, s.End, s.MS },
		func(s PrefillStep) []float64 { return prefillFeatures(s, restore) })
}

// DecodeWindows sums consecutive decode steps into windows of size steps.
func DecodeWindows(steps []DecodeStep, size int, m *MoE) []Window {
	return windows(steps, size,
		func(s DecodeStep) uint64 { return s.ID },
		func(s DecodeStep) (int64, int64, float64) { return s.Start, s.End, s.MS },
		func(s DecodeStep) []float64 { return decodeFeatures(s, m) })
}

// Averages holds the running prefill averages the service estimate uses:
// new tokens per prefill step (packing) and host-restored tokens per
// cached token.
type Averages struct {
	Steps    int `json:"steps"`
	Uncached int `json:"uncached"`
	Cached   int `json:"cached"`
	Restored int `json:"restored"`
}

// Observe adds one prefill step to a.
func (a *Averages) Observe(s PrefillStep) {
	a.Steps++
	for _, p := range s.Parts {
		a.Uncached += p.Uncached
		a.Cached += p.Cached
		a.Restored += p.Restored
	}
}

// Packing returns the mean uncached tokens per prefill step.
func (a Averages) Packing() float64 {
	if a.Steps == 0 {
		return 0
	}
	return float64(a.Uncached) / float64(a.Steps)
}

// RestoreFraction returns restored tokens per cached token, 0 without cached tokens.
func (a Averages) RestoreFraction() float64 {
	if a.Cached == 0 {
		return 0
	}
	return float64(a.Restored) / float64(a.Cached)
}

// PrefillModel is T_P = c0·steps + c1·Σt_uc + c2·ΣA [+ c3·Σt_rst], fitted
// by FitPrefill. Split is the Unix-nanosecond time dividing training from
// held-out steps.
type PrefillModel struct {
	Restore  bool     `json:"restore"`
	Window   int      `json:"window_steps"`
	Fit      StepFit  `json:"fit"`
	Split    int64    `json:"split_unix_ns"`
	Averages Averages `json:"averages"`
}

// FitPrefill fits a prefill model on windows of window consecutive steps
// in chronological order, with the restore term if restore is set. It
// needs MinPrefillTrain training and MinPrefillHeld held-out windows and
// refuses a rank-deficient design, such as a restore column that is zero
// in every training window. Averages are taken over the training steps.
func FitPrefill(steps []PrefillStep, window int, restore bool) (*PrefillModel, error) {
	if window < 1 {
		return nil, errors.New("pdcost: prefill window must be positive")
	}
	f, split, err := FitWindows(PrefillSchema(restore), PrefillWindows(steps, window, restore), MinPrefillTrain, MinPrefillHeld)
	if err != nil {
		return nil, err
	}
	m := &PrefillModel{Restore: restore, Window: window, Fit: f, Split: split}
	for _, s := range steps {
		if s.End <= split {
			m.Averages.Observe(s)
		}
	}
	return m, nil
}

// StepMS predicts the time of one prefill step with the coefficients
// fitted on all windows, or with holdout set, on training windows only.
func (m *PrefillModel) StepMS(s PrefillStep, holdout bool) float64 {
	c := m.Fit.Coefficients
	if holdout {
		c = m.Fit.HoldoutCoefficients
	}
	return dot(c, prefillFeatures(s, m.Restore))
}

// A PrefillRequest is the prefill work of one request: its uncached and
// prefix-cached prompt tokens.
type PrefillRequest struct {
	Uncached int `json:"uncached"`
	Cached   int `json:"cached"`
}

// ServiceMS estimates the prefill service time of one request,
// c0·t_uc/packing + c1·t_uc + c2·A + c3·t_c·restore, with packing and
// restore from a (the model's own averages if a is nil).
func (m *PrefillModel) ServiceMS(r PrefillRequest, a *Averages) (float64, error) {
	if r.Uncached < 0 || r.Cached < 0 {
		return 0, errors.New("pdcost: negative prefill tokens")
	}
	if a == nil {
		a = &m.Averages
	}
	packing := a.Packing()
	if packing <= 0 {
		return 0, errors.New("pdcost: no observed prefill packing")
	}
	c := m.Fit.Coefficients
	ms := c[0]*float64(r.Uncached)/packing + c[1]*float64(r.Uncached) + c[2]*CausalPairs(r.Uncached, r.Cached)
	if m.Restore {
		ms += c[3] * float64(r.Cached) * a.RestoreFraction()
	}
	return ms, nil
}

// DecodeModel is T_D(B) = d0 + d1·φ(B) + d2·B, fitted by FitDecode on
// DecodeWindow-step windows. For a dense model φ = 1 and d1 is folded into
// d0. Tokens is the mean tokens per request per step in training.
type DecodeModel struct {
	MoE    *MoE    `json:"moe,omitempty"`
	Tokens float64 `json:"tokens_per_step"`
	Fit    StepFit `json:"fit"`
	Split  int64   `json:"split_unix_ns"`
}

// FitDecode fits a decode model. It needs MinDecodeTrain training and
// MinDecodeHeld held-out windows of DecodeWindow consecutive steps, and
// refuses a rank-deficient design.
func FitDecode(steps []DecodeStep, m *MoE) (*DecodeModel, error) {
	if m != nil && !(0 < m.TopK && m.TopK <= m.Experts) {
		return nil, errors.New("pdcost: need 0 < top_k <= experts")
	}
	f, split, err := FitWindows(DecodeSchema(m), DecodeWindows(steps, DecodeWindow, m), MinDecodeTrain, MinDecodeHeld)
	if err != nil {
		return nil, err
	}
	d := &DecodeModel{MoE: m, Fit: f, Split: split}
	var rows, tokens int
	for _, s := range steps {
		if s.End <= split {
			rows += s.Batch
			tokens += s.Batch * s.Tokens
		}
	}
	if rows > 0 {
		d.Tokens = float64(tokens) / float64(rows)
	}
	return d, nil
}

// StepMS predicts T_D for a step of batch requests, with the training-only
// coefficients if holdout is set.
func (m *DecodeModel) StepMS(batch int, holdout bool) float64 {
	c := m.Fit.Coefficients
	if holdout {
		c = m.Fit.HoldoutCoefficients
	}
	tokens := max(1, int(math.Round(m.Tokens)))
	return dot(c, decodeFeatures(DecodeStep{Batch: batch, Tokens: tokens}, m.MoE))
}

// ServiceMS estimates the decode service time of one request generating
// output tokens in a batch of batch requests: one step per Tokens tokens.
func (m *DecodeModel) ServiceMS(batch, output int) (float64, error) {
	if batch < 1 || output < 0 {
		return 0, errors.New("pdcost: invalid decode batch or output length")
	}
	tokens := max(1, m.Tokens)
	return float64(output) / tokens * m.StepMS(batch, false), nil
}
