package modelceiling

import (
	"bytes"
	"cmp"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"math/bits"
	"slices"

	"github.com/tmc/lib/nvidia/x/obs/diag"
)

// ReportVersion is the version of the report format.
const ReportVersion = 1

// UnionVersion is the version of the measured union file format.
const UnionVersion = 1

// The values of [Row.Union].
const (
	UnionExpected = "expected" // from ExpectedUnion
	UnionMeasured = "measured" // from MeasuredUnion files
)

// ExpectedUnion returns the expected number of distinct experts touched when
// rows sequences each use k of n experts chosen uniformly and independently:
// n(1-(1-k/n)^rows).
func ExpectedUnion(n, k, rows int) (float64, error) {
	if n < 1 || k < 1 || k > n || rows < 1 {
		return 0, fmt.Errorf("modelceiling: expected union of %d rows using %d of %d experts", rows, k, n)
	}
	return float64(n) * (1 - math.Pow(1-float64(k)/float64(n), float64(rows))), nil
}

// A MeasuredUnion is one file: the measured mean number of distinct
// experts one experts group touched per step at one number of rows.
type MeasuredUnion struct {
	Version  int     `json:"version"`  // 1
	Source   string  `json:"source"`   // where it was measured; required
	Group    string  `json:"group"`    // an experts group of the shape
	Rows     int     `json:"rows"`     // token rows routed per step: batch, or batch × drafts
	Distinct float64 `json:"distinct"` // mean distinct experts per step
}

// DecodeMeasuredUnion decodes one union file. Unknown fields are an error.
func DecodeMeasuredUnion(data []byte) (MeasuredUnion, error) {
	var u MeasuredUnion
	dec := json.NewDecoder(bytes.NewReader(data))
	dec.DisallowUnknownFields()
	if err := dec.Decode(&u); err != nil {
		return MeasuredUnion{}, fmt.Errorf("modelceiling: decode measured union: %w", err)
	}
	if err := u.validate(); err != nil {
		return MeasuredUnion{}, fmt.Errorf("modelceiling: measured union: %w", err)
	}
	return u, nil
}

func (u MeasuredUnion) validate() error {
	switch {
	case u.Version != UnionVersion:
		return fmt.Errorf("version %d, want %d", u.Version, UnionVersion)
	case u.Source == "":
		return errors.New("no source")
	case u.Group == "":
		return errors.New("no group")
	case u.Rows < 1:
		return fmt.Errorf("rows %d", u.Rows)
	case math.IsNaN(u.Distinct) || math.IsInf(u.Distinct, 0):
		return fmt.Errorf("distinct %v", u.Distinct)
	}
	return nil
}

// A SpeculativeInput is the speculative-decoding input to Compute. Every
// field is the caller's statement; Compute supplies none of them.
type SpeculativeInput struct {
	Drafts                int     // positions verified per sequence per step, >= 1
	Accepted              float64 // mean accepted length per sequence per step
	AcceptedIncludesBonus bool    // whether Accepted counts the target's bonus token
	DraftBytesPerToken    uint64  // bytes the draft reads per drafted token; 0 is a statement
}

// emitted returns the tokens a sequence emits per step.
func (s *SpeculativeInput) emitted() (float64, error) {
	if s.Drafts < 1 {
		return 0, fmt.Errorf("%d drafts", s.Drafts)
	}
	k := float64(s.Drafts)
	if s.AcceptedIncludesBonus {
		if !(s.Accepted > 0 && s.Accepted <= k+1) {
			return 0, fmt.Errorf("accepted length %v, which includes the bonus token, is outside (0, %d]", s.Accepted, s.Drafts+1)
		}
		return s.Accepted, nil
	}
	if !(s.Accepted >= 0 && s.Accepted <= k) {
		return 0, fmt.Errorf("accepted length %v, which excludes the bonus token, is outside [0, %d]", s.Accepted, s.Drafts)
	}
	return s.Accepted + 1, nil
}

// Options selects the rows of a Report.
type Options struct {
	Batches     []int
	Contexts    []int
	Unions      []MeasuredUnion   // one per (group, rows); empty: expected union only
	Speculative *SpeculativeInput // nil: no speculative decoding
}

// A Report is a model's decode ceiling at each batch size and context.
type Report struct {
	Version int    `json:"version"` // 1
	Model   string `json:"model"`

	Tensors       int    `json:"tensors"`
	Bytes         uint64 `json:"bytes"`         // every tensor in the checkpoint
	MatchedBytes  uint64 `json:"matched_bytes"` // tensors some group matched
	UnreadBytes   uint64 `json:"unread_bytes"`  // Bytes - MatchedBytes
	UnreadTensors int    `json:"unread_tensors"`

	Groups []GroupSize          `json:"groups"`
	Record diag.BandwidthRecord `json:"record"` // the ceiling's provenance
	Rows   []Row                `json:"rows"`
}

// A Row is the ceiling for one batch size and context.
//
// Ops, Kinds and StepBytes cover the target model only. FloorNs,
// BytesPerToken and TokensPerSec also count the draft model's bytes when
// the row is speculative.
type Row struct {
	Batch   int       `json:"batch"`
	Context int       `json:"context"`
	Union   string    `json:"union"` // "expected" or "measured"
	Ops     []OpBytes `json:"ops"`   // bytes per step by op, sorted by op
	Kinds   KindBytes `json:"kinds"` // the same bytes by group kind

	StepBytes     uint64  `json:"step_bytes"`
	BytesPerToken float64 `json:"bytes_per_token"`
	FloorNs       float64 `json:"floor_ns"`
	TokensPerSec  float64 `json:"tokens_per_sec"`

	// Speculative is nil unless speculative decoding was asked for.
	Speculative *Speculative `json:"speculative,omitempty"`
}

// OpBytes is the bytes one op reads per step.
type OpBytes struct {
	Op    string `json:"op"`
	Bytes uint64 `json:"bytes"`
}

// KindBytes is a step's bytes by group kind. The four sum to StepBytes.
type KindBytes struct {
	Dense   uint64 `json:"dense"`
	Experts uint64 `json:"experts"`
	Head    uint64 `json:"head"`
	KV      uint64 `json:"kv"`
}

// Speculative records the speculative-decoding inputs a row was computed
// with, as the user stated them, and what follows from them. No field is
// omitted when zero: a draft cost of zero is a stated input.
type Speculative struct {
	Drafts                int     `json:"drafts"`
	Accepted              float64 `json:"accepted"`
	AcceptedIncludesBonus bool    `json:"accepted_includes_bonus"`
	DraftBytesPerToken    uint64  `json:"draft_bytes_per_token"`
	DraftBytes            uint64  `json:"draft_bytes"`          // batch × drafts × DraftBytesPerToken
	Emitted               float64 `json:"emitted_per_sequence"` // tokens a sequence emits per step
}

type unionKey struct {
	group string
	rows  int
}

// Compute returns the decode ceiling of b under rec.
//
// Each requested batch size and context gives a row computed with the
// expected expert union. Where opts.Unions holds a measurement for every
// experts group at the row's number of token rows, a second row computed
// with the measured union follows it.
func Compute(b *Bound, rec diag.BandwidthRecord, opts Options) (*Report, error) {
	s := b.Shape
	if s.Residency != "" && s.Residency != rec.Residency {
		return nil, fmt.Errorf("modelceiling: shape %q is %q resident, bandwidth record is %q", s.Name, s.Residency, rec.Residency)
	}
	m, err := newModel(rec)
	if err != nil {
		return nil, err
	}
	batches, err := sortedValues("batch", opts.Batches, 1)
	if err != nil {
		return nil, err
	}
	contexts, err := sortedValues("context", opts.Contexts, 0)
	if err != nil {
		return nil, err
	}
	if s.KV == nil && contexts[len(contexts)-1] > 0 {
		return nil, fmt.Errorf("modelceiling: context %d requested and shape %q has no kv", contexts[len(contexts)-1], s.Name)
	}
	drafts, emitted := 1, 1.0
	if sp := opts.Speculative; sp != nil {
		if emitted, err = sp.emitted(); err != nil {
			return nil, fmt.Errorf("modelceiling: speculative decoding: %w", err)
		}
		if len(batches) != 1 {
			return nil, fmt.Errorf("modelceiling: speculative decoding: %d batch sizes, want 1: the draft bytes per token describe one batch size", len(batches))
		}
		drafts = sp.Drafts
	}

	measured := make(map[unionKey]float64)
	for _, u := range opts.Unions {
		if err := u.validate(); err != nil {
			return nil, fmt.Errorf("modelceiling: measured union: %w", err)
		}
		i := slices.IndexFunc(s.Groups, func(g Group) bool { return g.Name == u.Group })
		if i < 0 || s.Groups[i].Kind != KindExperts {
			return nil, fmt.Errorf("modelceiling: measured union: %q is not an experts group of shape %q", u.Group, s.Name)
		}
		key := unionKey{u.Group, u.Rows}
		if _, dup := measured[key]; dup {
			return nil, fmt.Errorf("modelceiling: measured union: two measurements for group %q at %d rows", u.Group, u.Rows)
		}
		g := s.Groups[i]
		lo, hi := g.TopK, g.Experts
		if u.Rows < hi { // otherwise TopK × Rows is at least hi
			hi = min(hi, g.TopK*u.Rows)
		}
		if u.Distinct < float64(lo) || u.Distinct > float64(hi) {
			return nil, fmt.Errorf("modelceiling: measured union: group %q at %d rows: %v distinct experts is outside [%d, %d]", u.Group, u.Rows, u.Distinct, lo, hi)
		}
		measured[key] = u.Distinct
	}
	used := make(map[unionKey]bool)

	r := &Report{
		Version:       ReportVersion,
		Model:         s.Name,
		Tensors:       b.Tensors,
		Bytes:         b.Bytes,
		MatchedBytes:  b.MatchedBytes,
		UnreadBytes:   b.UnreadBytes,
		UnreadTensors: b.UnreadTensors,
		Groups:        slices.Clone(b.Groups),
		Record:        rec,
	}
	for _, batch := range batches {
		hi, lo := bits.Mul64(uint64(batch), uint64(drafts))
		if hi != 0 || lo > math.MaxInt {
			return nil, fmt.Errorf("modelceiling: batch %d × %d drafts overflows", batch, drafts)
		}
		rows := int(lo)

		// A row never mixes the two unions: every experts group is
		// measured at this number of rows, or none is.
		var have, lack []string
		for _, g := range s.Groups {
			if g.Kind != KindExperts {
				continue
			}
			if _, ok := measured[unionKey{g.Name, rows}]; ok {
				have = append(have, g.Name)
				used[unionKey{g.Name, rows}] = true
			} else {
				lack = append(lack, g.Name)
			}
		}
		if len(have) > 0 && len(lack) > 0 {
			return nil, fmt.Errorf("modelceiling: measured union: at %d rows group %q is measured and group %q is not", rows, have[0], lack[0])
		}

		for _, context := range contexts {
			row, err := b.row(m, batch, context, rows, emitted, opts.Speculative, func(g Group) (float64, error) {
				return ExpectedUnion(g.Experts, g.TopK, rows)
			})
			if err != nil {
				return nil, err
			}
			row.Union = UnionExpected
			r.Rows = append(r.Rows, row)
			if len(have) == 0 {
				continue
			}
			row, err = b.row(m, batch, context, rows, emitted, opts.Speculative, func(g Group) (float64, error) {
				return measured[unionKey{g.Name, rows}], nil
			})
			if err != nil {
				return nil, err
			}
			row.Union = UnionMeasured
			r.Rows = append(r.Rows, row)
		}
	}
	for _, u := range opts.Unions {
		if !used[unionKey{u.Group, u.Rows}] {
			return nil, fmt.Errorf("modelceiling: measured union: group %q at %d rows is used by no requested row", u.Group, u.Rows)
		}
	}
	return r, nil
}

// row returns the ceiling at one batch size and context, with distinct
// giving the number of distinct experts the step touches in a group.
func (b *Bound) row(m *diag.Model, batch, context, rows int, emitted float64, sp *SpeculativeInput, distinct func(Group) (float64, error)) (Row, error) {
	row := Row{Batch: batch, Context: context}
	fail := func(err error) (Row, error) {
		return Row{}, fmt.Errorf("modelceiling: batch %d, context %d: %w", batch, context, err)
	}
	ops := make(map[string]uint64)
	for i, g := range b.Shape.Groups {
		n, err := mul(uint64(g.Visits), b.Groups[i].Bytes)
		if err != nil {
			return fail(fmt.Errorf("group %q: %w", g.Name, err))
		}
		kind := &row.Kinds.Dense
		switch g.Kind {
		case KindHead:
			kind = &row.Kinds.Head
		case KindExperts:
			kind = &row.Kinds.Experts
			u, err := distinct(g)
			if err != nil {
				return fail(err)
			}
			// Bind checked that the group's bytes divide among its
			// experts, so the bytes of one expert are exact.
			n = uint64(math.Round(float64(n/uint64(g.Experts)) * u))
		}
		if *kind, err = add(*kind, n); err != nil {
			return fail(err)
		}
		if ops[g.Op], err = add(ops[g.Op], n); err != nil {
			return fail(err)
		}
	}
	if kv := b.Shape.KV; kv != nil && context > 0 {
		n, err := mul(uint64(rows), uint64(context))
		if err == nil {
			n, err = mul(n, kv.BytesPerPosition)
		}
		if err != nil {
			return fail(fmt.Errorf("kv: %w", err))
		}
		row.Kinds.KV = n
		if ops[kv.Op], err = add(ops[kv.Op], n); err != nil {
			return fail(err)
		}
	}
	for op, n := range ops {
		row.Ops = append(row.Ops, OpBytes{Op: op, Bytes: n})
		var err error
		if row.StepBytes, err = add(row.StepBytes, n); err != nil {
			return fail(err)
		}
	}
	slices.SortFunc(row.Ops, func(a, b OpBytes) int { return cmp.Compare(a.Op, b.Op) })

	total := row.StepBytes
	if sp != nil {
		draft, err := mul(uint64(rows), sp.DraftBytesPerToken)
		if err == nil {
			total, err = add(total, draft)
		}
		if err != nil {
			return fail(fmt.Errorf("draft bytes: %w", err))
		}
		row.Speculative = &Speculative{
			Drafts:                sp.Drafts,
			Accepted:              sp.Accepted,
			AcceptedIncludesBonus: sp.AcceptedIncludesBonus,
			DraftBytesPerToken:    sp.DraftBytesPerToken,
			DraftBytes:            draft,
			Emitted:               emitted,
		}
	}
	if total == 0 {
		return fail(errors.New("the step reads no bytes"))
	}
	floor, err := floorNs(m, "decode_step", total)
	if err != nil {
		return fail(err)
	}
	tokens := float64(batch) * emitted
	row.FloorNs = floor
	row.BytesPerToken = float64(total) / tokens
	row.TokensPerSec = tokens * 1e9 / floor
	return row, nil
}

// DecodeReport decodes and validates a report, as Compute returns it and
// cudaprof modelceiling -json writes it. Unknown fields are an error.
func DecodeReport(data []byte) (*Report, error) {
	var r Report
	dec := json.NewDecoder(bytes.NewReader(data))
	dec.DisallowUnknownFields()
	if err := dec.Decode(&r); err != nil {
		return nil, fmt.Errorf("modelceiling: decode report: %w", err)
	}
	if r.Version != ReportVersion {
		return nil, fmt.Errorf("modelceiling: report version %d, want %d", r.Version, ReportVersion)
	}
	if err := r.Record.Validate(); err != nil {
		return nil, fmt.Errorf("modelceiling: report: %w", err)
	}
	for i, row := range r.Rows {
		fail := func(format string, args ...any) (*Report, error) {
			return nil, fmt.Errorf("modelceiling: report row %d (batch %d, context %d): %s", i, row.Batch, row.Context, fmt.Sprintf(format, args...))
		}
		if row.Batch < 1 || row.Context < 0 {
			return fail("invalid batch or context")
		}
		if row.Union != UnionExpected && row.Union != UnionMeasured {
			return fail("union %q", row.Union)
		}
		var ops uint64
		for _, o := range row.Ops {
			var err error
			if ops, err = add(ops, o.Bytes); err != nil {
				return fail("op bytes: %v", err)
			}
		}
		if ops != row.StepBytes {
			return fail("step bytes %d are not the sum of its ops, %d", row.StepBytes, ops)
		}
		k := row.Kinds
		kinds := uint64(0)
		for _, n := range []uint64{k.Dense, k.Experts, k.Head, k.KV} {
			var err error
			if kinds, err = add(kinds, n); err != nil {
				return fail("kind bytes: %v", err)
			}
		}
		if kinds != row.StepBytes {
			return fail("step bytes %d are not the sum of its kinds, %d", row.StepBytes, kinds)
		}
	}
	return &r, nil
}

// Row returns the row for batch and context: the one computed with the
// measured union if the report has it, otherwise the expected one.
func (r *Report) Row(batch, context int) (Row, bool) {
	var found Row
	ok := false
	for _, row := range r.Rows {
		if row.Batch != batch || row.Context != context {
			continue
		}
		if !ok || row.Union == UnionMeasured {
			found, ok = row, true
		}
	}
	return found, ok
}

// newModel returns the roofline model whose memory ceiling is rec.
func newModel(rec diag.BandwidthRecord) (*diag.Model, error) {
	c, err := diag.Ceiling{Architecture: rec.Architecture, Residency: rec.Residency}.WithBandwidthRecord(rec)
	if err != nil {
		return nil, fmt.Errorf("modelceiling: bandwidth record: %w", err)
	}
	return diag.NewModelWithCeiling(c), nil
}

// floorNs returns the least time m's ceiling allows for reading bytes.
// It is the only place this package divides by a bandwidth.
func floorNs(m *diag.Model, name string, bytes uint64) (float64, error) {
	ns := m.Floor(diag.Operation{Name: name, Bytes: bytes}).MemoryFloorNs
	if ns < 0 {
		return 0, fmt.Errorf("modelceiling: no memory floor for %s", name)
	}
	return ns, nil
}

// sortedValues returns the distinct values of v in increasing order.
// It is an error for v to be empty, to repeat a value or to hold one
// below least.
func sortedValues(name string, v []int, least int) ([]int, error) {
	if len(v) == 0 {
		return nil, fmt.Errorf("modelceiling: no %s", name)
	}
	v = slices.Clone(v)
	slices.Sort(v)
	if v[0] < least {
		return nil, fmt.Errorf("modelceiling: %s %d", name, v[0])
	}
	for i := 1; i < len(v); i++ {
		if v[i] == v[i-1] {
			return nil, fmt.Errorf("modelceiling: %s %d given twice", name, v[i])
		}
	}
	return v, nil
}

func mul(a, b uint64) (uint64, error) {
	hi, lo := bits.Mul64(a, b)
	if hi != 0 {
		return 0, errors.New("byte count overflows")
	}
	return lo, nil
}

func add(a, b uint64) (uint64, error) {
	sum, carry := bits.Add64(a, b, 0)
	if carry != 0 {
		return 0, errors.New("byte count overflows")
	}
	return sum, nil
}

// Encode returns r as indented JSON with a trailing newline.
func (r *Report) Encode() ([]byte, error) {
	data, err := json.MarshalIndent(r, "", "\t")
	if err != nil {
		return nil, fmt.Errorf("modelceiling: encode report: %w", err)
	}
	return append(data, '\n'), nil
}
