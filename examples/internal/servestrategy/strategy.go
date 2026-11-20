package servestrategy

import (
	"fmt"
	"sort"
	"strconv"
	"strings"

	"github.com/tmc/lib/examples/internal/servesettings"
)

// A Strategy is one complete llama-infer serving configuration: the
// flattened form of a term. Every field is a serving setting or a
// strategy the server does not yet expose as a flag (Stages, Waves,
// Microbatches).
type Strategy struct {
	// Precision is llama-infer's -precision: f32, f16, bf16 or fp8. bf16
	// and fp8 serve on the bfloat16 serving backend, f32 and f16 on the
	// generic CUDA backend. WeightDType is serve.weight_dtype, the
	// serving backend's device weight storage (bf16 or fp8).
	Precision   string
	WeightDType string
	// KV is the engine KV cache: dense, paged or fp8.
	KV string

	Slots     int // serve.slots
	MaxSeqLen int // model.max_seq_len

	ChunkRows          int // serve.prefill_rows
	PromptRowsPerStep  int // serve.prompt_rows_per_step
	BurstPrefillTokens int // serve.burst_prefill_tokens
	MaxAllocRows       int // serve.max_alloc_rows

	BatchWaitMS     float64 // serve.batch_wait_ms
	BurstCoalesceMS float64 // serve.burst_coalesce_ms

	// Prefix is the prefix cache: none, block (serve.prefix_cache, the
	// bfloat16 backend's 16-token block pool) or paged
	// (LLAMA_INFER_PAGED_PREFIX, the generic backend's radix tree).
	// Eviction is kv.prefix_eviction.
	Prefix   string
	Eviction string

	GreenDecodeSMs   string // serve.green_decode_sms; "" is off
	UntiledAttention bool   // serve.untiled_prefill_attn

	// Stages splits the layers into pipeline stages; Waves and
	// Microbatches, when Waves > 0, run them as WavePP. None of the
	// three is a serving flag yet.
	Stages, Waves, Microbatches int

	PDRoles        string // serve.pd_roles; "off" is colocated
	TensorParallel int    // serve.tensor_parallel

	// BatchInvariant asks for batch-invariant execution: every kernel
	// fixes its tiling and reduction order per output row, whatever
	// else shares the step. llama-infer has no such kernels and no flag
	// for it; see Kernels and ReasonBatchInvariant.
	BatchInvariant bool
}

// Baseline returns the GB10 llama-serve baseline of github.com/tmc/ais
// (baseline/llama-serve.flags at ais 61b6120: -precision bf16
// -max-seq-len 32768 -serve-slots 8) with every other setting at its
// servesettings default.
func Baseline() Strategy {
	return Strategy{
		Precision: "bf16", WeightDType: "bf16", KV: "dense",
		Slots: 8, MaxSeqLen: 32768,
		ChunkRows: 512, PromptRowsPerStep: 512, BurstPrefillTokens: 512, MaxAllocRows: 512,
		Prefix: "none", Eviction: "lru",
		Stages: 1, PDRoles: "off", TensorParallel: 1,
	}
}

// Settings returns the servesettings keys s sets, with their values.
// Settings that are environment variables (kv.paged_enabled,
// kv.fp8_enabled, kv.paged_prefix_cache, kv.prefix_eviction) are
// included; Stages, Waves and Microbatches are not settings and are not.
func (s Strategy) Settings() map[string]any {
	m := map[string]any{
		"model.precision":            s.Precision,
		"serve.weight_dtype":         s.WeightDType,
		"serve.slots":                s.Slots,
		"model.max_seq_len":          s.MaxSeqLen,
		"serve.prefill_rows":         s.ChunkRows,
		"serve.prompt_rows_per_step": s.PromptRowsPerStep,
		"serve.burst_prefill_tokens": s.BurstPrefillTokens,
		"serve.max_alloc_rows":       s.MaxAllocRows,
		"serve.batch_wait_ms":        s.BatchWaitMS,
		"serve.burst_coalesce_ms":    s.BurstCoalesceMS,
		"serve.prefix_cache":         s.Prefix == "block",
		"kv.paged_prefix_cache":      s.Prefix == "paged",
		"kv.prefix_eviction":         s.Eviction,
		"kv.paged_enabled":           s.KV == "paged",
		"kv.fp8_enabled":             s.KV == "fp8",
		"serve.green_decode_sms":     s.GreenDecodeSMs,
		"serve.untiled_prefill_attn": s.UntiledAttention,
		"serve.tensor_parallel":      s.TensorParallel,
		"serve.pd_roles":             s.PDRoles,
	}
	return m
}

// Snapshot validates s with the server's own settings validation
// (servesettings.New, which runs Snapshot.Validate) and returns the
// snapshot a server started with s would hold.
func (s Strategy) Snapshot() (*servesettings.Snapshot, error) {
	m, err := servesettings.New(servesettings.Options{Bootstrap: s.Settings()})
	if err != nil {
		return nil, err
	}
	return m.Snapshot(), nil
}

// Flags returns s as a github.com/tmc/ais .flags file body: a line of
// llama-infer flags for the settings that differ from their defaults
// (always including -precision, whose empty default means f32), then a
// line of environment assignments for the settings that have no flag.
// Stages, Waves and Microbatches have neither; Flags reports an error
// for a strategy that sets them.
func (s Strategy) Flags() (string, error) {
	if s.Stages > 1 || s.Waves > 0 {
		return "", fmt.Errorf("strategy %s: pipeline stages have no serving flag", s)
	}
	if s.BatchInvariant {
		return "", fmt.Errorf("strategy %s: batch-invariant execution has no serving flag", s)
	}
	specs := map[string]servesettings.Spec{}
	for _, sp := range servesettings.Specs() {
		specs[sp.Key] = sp
	}
	var flags, env []string
	settings := s.Settings()
	keys := make([]string, 0, len(settings))
	for k := range settings {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	for _, k := range keys {
		sp, ok := specs[k]
		if !ok {
			return "", fmt.Errorf("setting %s not in the servesettings registry", k)
		}
		v := settings[k]
		if k != "model.precision" && fmt.Sprint(v) == fmt.Sprint(sp.Default) {
			continue
		}
		switch {
		case sp.Flag != "":
			flags = append(flags, "-"+sp.Flag+"="+flagValue(v))
		case len(sp.Env) > 0:
			env = append(env, sp.Env[0]+"="+envValue(v))
		default:
			return "", fmt.Errorf("setting %s has neither a flag nor an environment variable", k)
		}
	}
	out := strings.Join(flags, " ") + "\n"
	if len(env) > 0 {
		out += strings.Join(env, " ") + "\n"
	}
	return out, nil
}

func flagValue(v any) string {
	if b, ok := v.(bool); ok {
		return strconv.FormatBool(b)
	}
	return fmt.Sprint(v)
}

func envValue(v any) string {
	if b, ok := v.(bool); ok {
		if b {
			return "1"
		}
		return "0"
	}
	return fmt.Sprint(v)
}

// String returns the fields of s that differ from Baseline, or "baseline".
func (s Strategy) String() string {
	d := Diff(Baseline(), s)
	if len(d) == 0 {
		return "baseline"
	}
	parts := make([]string, len(d))
	for i, f := range d {
		parts[i] = f.Name + "=" + f.New
	}
	return strings.Join(parts, " ")
}

// A FieldDiff is one field that differs between two strategies.
type FieldDiff struct {
	Name     string
	Old, New string
}

// Diff returns the fields that differ between a and b, in field order.
func Diff(a, b Strategy) []FieldDiff {
	fa, fb := a.fields(), b.fields()
	var d []FieldDiff
	for i := range fa {
		if fa[i][1] != fb[i][1] {
			d = append(d, FieldDiff{Name: fa[i][0], Old: fa[i][1], New: fb[i][1]})
		}
	}
	return d
}

// fields returns s's fields as name, value pairs in a fixed order.
func (s Strategy) fields() [][2]string {
	f := func(v any) string { return fmt.Sprint(v) }
	return [][2]string{
		{"precision", s.Precision}, {"weight_dtype", s.WeightDType}, {"kv", s.KV},
		{"slots", f(s.Slots)}, {"max_seq_len", f(s.MaxSeqLen)},
		{"chunk_rows", f(s.ChunkRows)}, {"prompt_rows_per_step", f(s.PromptRowsPerStep)},
		{"burst_prefill_tokens", f(s.BurstPrefillTokens)}, {"max_alloc_rows", f(s.MaxAllocRows)},
		{"batch_wait_ms", f(s.BatchWaitMS)}, {"burst_coalesce_ms", f(s.BurstCoalesceMS)},
		{"prefix", s.Prefix}, {"eviction", s.Eviction},
		{"green_decode_sms", s.GreenDecodeSMs}, {"untiled_attention", f(s.UntiledAttention)},
		{"stages", f(s.Stages)}, {"waves", f(s.Waves)}, {"microbatches", f(s.Microbatches)},
		{"pd_roles", s.PDRoles}, {"tensor_parallel", f(s.TensorParallel)},
		{"batch_invariant", f(s.BatchInvariant)},
	}
}

// Key returns a canonical encoding of every field of s.
func (s Strategy) Key() string {
	var b strings.Builder
	for i, f := range s.fields() {
		if i > 0 {
			b.WriteByte(' ')
		}
		b.WriteString(f[0])
		b.WriteByte('=')
		b.WriteString(f[1])
	}
	return b.String()
}
