// SPDX-License-Identifier: Apache-2.0

package logprob

import (
	"bufio"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"strconv"
	"strings"
)

// Schema is the schema name of the records this package writes.
const Schema = "logprob-evidence/v0"

// A Record is the evidence for one scored sequence.
type Record struct {
	Schema   string   `json:"schema"`
	Engine   Engine   `json:"engine"`
	Model    Model    `json:"model"`
	Sequence Sequence `json:"sequence"`
	Sampling Sampling `json:"sampling"`
	Mode     Mode     `json:"mode"`
	DType    DType    `json:"dtype"`
	Config   Config   `json:"config"`
	// Env is every environment variable the producer reads, name to
	// value; it is written as {} when empty, never omitted.
	Env Env `json:"env"`
	// Runtime holds the versions of the runtime pieces, such as "go",
	// "cuda_driver" and "cuda_toolkit".
	Runtime map[string]string `json:"runtime,omitempty"`
	Kernels Kernels           `json:"kernels,omitempty"`
	Events  []Event           `json:"events,omitempty"`
	Pos     []Position        `json:"positions"`
}

// Env is a record's environment, name to value.
type Env map[string]string

// MarshalJSON encodes a nil Env as {}.
func (e Env) MarshalJSON() ([]byte, error) {
	if e == nil {
		return []byte("{}"), nil
	}
	return json.Marshal(map[string]string(e))
}

// Engine names what produced a record.
type Engine struct {
	Name   string `json:"name"`
	Commit string `json:"commit,omitempty"`
	// Path is the engine path, such as "cuda-serve", "cuda-prefill",
	// "cpu-ref64" or "sglang".
	Path string `json:"path"`
}

// Model identifies the weights.
type Model struct {
	ID      string         `json:"id"`
	Weights *WeightsDigest `json:"weights,omitempty"`
}

// Sequence is the scored token sequence.
type Sequence struct {
	ID       string  `json:"id,omitempty"`
	TokenIDs []int32 `json:"token_ids"`
	// PromptLen is the number of prompt tokens; positions at or past it
	// were generated.
	PromptLen int `json:"prompt_len"`
}

// Sampling is the sampler configuration the positions were recorded
// under. A Temperature of 0 is greedy.
type Sampling struct {
	Method      string  `json:"method"`
	Temperature float32 `json:"temperature"`
	TopK        int     `json:"top_k"`
	TopP        float32 `json:"top_p"`
	MinP        float32 `json:"min_p"`
	// Seed is written as a decimal string: JSON numbers are doubles.
	Seed uint64 `json:"seed,string"`
}

// A Mode is "raw" or "processed"; see [sample.LogProbRaw] and
// [sample.LogProbProcessed].
type Mode string

// DType states the precision of the values a record was computed from,
// in the shared lowercase names: f64 f32 f16 bf16 f8e4m3 f8e5m2 f4e2m1
// i64 ... u8 bool.
type DType struct {
	Logits    string `json:"logits"`
	LogSumExp string `json:"logsumexp"`
}

// Config is the batch, cache and prefill configuration of the run.
type Config struct {
	BatchRows    int    `json:"batch_rows,omitempty"`
	PrefixCache  bool   `json:"prefix_cache"`
	PrefillChunk int    `json:"prefill_chunk,omitempty"`
	KVDType      string `json:"kv_dtype,omitempty"`
	WeightDType  string `json:"weight_dtype,omitempty"`
	// SettingsGeneration is the serving settings' generation when the
	// request started; Events mark tokens produced under another.
	SettingsGeneration uint64 `json:"settings_generation,omitempty,string"`
}

// Kernels lists the kernels that ran in each phase, such as "prefill"
// and "decode".
type Kernels map[string][]Kernel

// A Kernel identifies one kernel by name and the digest of its module,
// "sha256:<hex>". Vendor detail goes in Extensions, keyed by vendor.
type Kernel struct {
	Name         string                     `json:"name"`
	ModuleSHA256 string                     `json:"module_sha256"`
	Extensions   map[string]json.RawMessage `json:"extensions,omitempty"`
}

// An Event marks something that happened to the sequence at Pos. Kind
// is "pause", "resume" or "preempt", the names receipts share, or
// "settings": a token produced under another serving-settings
// generation than the request started under.
type Event struct {
	Pos    int    `json:"pos"`
	Kind   string `json:"kind"`
	StepID uint64 `json:"step_id,omitempty,string"`
}

// A Position is the log-probability of one token.
type Position struct {
	Pos   int   `json:"pos"`
	Token int32 `json:"token"`
	// LogProb is the value; Bits, its float64 bits in hex, is
	// authoritative, since JSON decimals need not round-trip -Inf.
	LogProb float64 `json:"logprob"`
	Bits    Bits    `json:"logprob_bits"`
	Phase   string  `json:"phase,omitempty"`
	StepID  uint64  `json:"step_id,omitempty,string"`
	Row     int     `json:"row,omitempty"`
	// Kept is the size of the support the token was scored in.
	Kept  int      `json:"kept,omitempty"`
	Flags []string `json:"flags,omitempty"`
}

// Bits is a float64 encoded as its IEEE bits in hex.
type Bits uint64

// Float returns b as a float64.
func (b Bits) Float() float64 { return math.Float64frombits(uint64(b)) }

// MarshalJSON encodes b as a quoted hex string.
func (b Bits) MarshalJSON() ([]byte, error) {
	return json.Marshal(fmt.Sprintf("0x%016x", uint64(b)))
}

// UnmarshalJSON decodes a quoted hex string.
func (b *Bits) UnmarshalJSON(data []byte) error {
	var s string
	if err := json.Unmarshal(data, &s); err != nil {
		return err
	}
	v, err := strconv.ParseUint(s, 0, 64)
	if err != nil {
		return fmt.Errorf("logprob bits %q: %w", s, err)
	}
	*b = Bits(v)
	return nil
}

// MarshalJSON writes LogProb as null when it is not finite, so the record
// stays valid JSON; Bits carries the value.
func (p Position) MarshalJSON() ([]byte, error) {
	type plain Position
	v := struct {
		plain
		LogProb *float64 `json:"logprob"`
	}{plain: plain(p)}
	if !math.IsInf(p.LogProb, 0) && !math.IsNaN(p.LogProb) {
		v.LogProb = &p.LogProb
	}
	return json.Marshal(v)
}

// UnmarshalJSON reads a position, taking its value from Bits.
func (p *Position) UnmarshalJSON(data []byte) error {
	type plain Position
	var v struct {
		plain
		LogProb *float64 `json:"logprob"`
		Bits    *Bits    `json:"logprob_bits"`
	}
	if err := json.Unmarshal(data, &v); err != nil {
		return err
	}
	*p = Position(v.plain)
	if v.Bits == nil {
		return fmt.Errorf("position %d: no logprob_bits", p.Pos)
	}
	p.Bits = *v.Bits
	p.LogProb = p.Bits.Float()
	return nil
}

// SetLogProb sets p's value and bits.
func (p *Position) SetLogProb(v float64) {
	p.LogProb = v
	p.Bits = Bits(math.Float64bits(v))
}

// Validate reports whether r is well formed: a known schema and mode,
// positions in increasing order inside the sequence, and each position's
// token equal to the sequence's token there.
func (r *Record) Validate() error {
	if r.Schema != Schema {
		return fmt.Errorf("schema %q, want %q", r.Schema, Schema)
	}
	if r.Mode != "raw" && r.Mode != "processed" {
		return fmt.Errorf("mode %q, want raw or processed", r.Mode)
	}
	n := len(r.Sequence.TokenIDs)
	if r.Sequence.PromptLen < 0 || r.Sequence.PromptLen > n {
		return fmt.Errorf("prompt_len %d out of [0, %d]", r.Sequence.PromptLen, n)
	}
	strs := []string{r.Engine.Name, r.Engine.Commit, r.Engine.Path, r.Model.ID, r.Sequence.ID}
	for _, v := range r.Env {
		strs = append(strs, v)
	}
	for _, v := range r.Runtime {
		strs = append(strs, v)
	}
	for _, s := range strs {
		if IsHostPath(s) {
			return fmt.Errorf("host path %q in record: records name no host paths", s)
		}
	}
	for _, e := range r.Events {
		switch e.Kind {
		case "pause", "resume", "preempt", "settings":
		default:
			return fmt.Errorf("event kind %q, want pause, resume, preempt or settings", e.Kind)
		}
	}
	last := 0
	for i, p := range r.Pos {
		if p.Pos < 1 || p.Pos >= n {
			return fmt.Errorf("position %d out of [1, %d)", p.Pos, n)
		}
		if i > 0 && p.Pos <= last {
			return fmt.Errorf("position %d after %d", p.Pos, last)
		}
		last = p.Pos
		if p.Token != r.Sequence.TokenIDs[p.Pos] {
			return fmt.Errorf("position %d: token %d, sequence has %d", p.Pos, p.Token, r.Sequence.TokenIDs[p.Pos])
		}
		if math.Float64bits(p.LogProb) != uint64(p.Bits) {
			return fmt.Errorf("position %d: logprob %v disagrees with bits %#x", p.Pos, p.LogProb, uint64(p.Bits))
		}
	}
	return nil
}

// IsHostPath reports whether s looks like a path on some host: absolute,
// home-relative, or a Windows drive path.
func IsHostPath(s string) bool {
	return strings.HasPrefix(s, "/") || strings.HasPrefix(s, "~/") ||
		len(s) > 2 && s[1] == ':' && (s[2] == '\\' || s[2] == '/')
}

// ReadRecords reads a JSONL stream of records and validates each.
func ReadRecords(r io.Reader) ([]*Record, error) {
	dec := json.NewDecoder(bufio.NewReader(r))
	var out []*Record
	for {
		rec := new(Record)
		err := dec.Decode(rec)
		if errors.Is(err, io.EOF) {
			return out, nil
		}
		if err != nil {
			return nil, fmt.Errorf("record %d: %w", len(out), err)
		}
		if err := rec.Validate(); err != nil {
			return nil, fmt.Errorf("record %d: %w", len(out), err)
		}
		out = append(out, rec)
	}
}

// WriteRecord writes r as one JSON line.
func WriteRecord(w io.Writer, r *Record) error {
	b, err := json.Marshal(r)
	if err != nil {
		return err
	}
	_, err = w.Write(append(b, '\n'))
	return err
}
