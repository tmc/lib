package cudaflightrecorder

import (
	"bytes"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"unicode/utf8"
)

// ReproducerVersion is the only supported [Reproducer] version.
const ReproducerVersion = 1

// Row kinds of a [ReproducerRow].
const (
	RowDecode = "decode"
	RowPrompt = "prompt"
)

// Sources of a reproducer's KV state.
const (
	// KVPages means the KV pages the rows read are copied into the bundle
	// entry named by [Reproducer.KVFile].
	KVPages = "pages"
	// KVPrefill means each row carries its prefix tokens and replay
	// rebuilds the KV pages by a deterministic prefill.
	KVPrefill = "prefill"
)

// Reproducer bounds.
const (
	maxReproducerRows    = 1 << 14
	maxReproducerTokens  = 1 << 22
	maxReproducerKernels = 1 << 14
	maxReproducerString  = 4096
)

// ErrReproducerMismatch reports that a reproducer's recorded input hash or
// KV hash does not match the inputs it was checked against. A replay that
// gets this error must refuse to run the step.
var ErrReproducerMismatch = errors.New("cudaflightrecorder: reproducer hash mismatch")

// A Reproducer is the manifest entry that lets a kept serving step run
// again standalone. It records the step's inputs (the batch, the KV state
// the rows read, the graph or eager path and its kernels, the weights and
// the settings), what was observed when it ran (device step time, cause
// label, tracing), and InputHash, a digest of the inputs alone.
//
// A replay recomputes InputHash from what it loaded and checks the KV state
// it restored with [Reproducer.CheckKV]; on a mismatch it must refuse the
// step rather than time it.
type Reproducer struct {
	Version int    `json:"version"`
	StepID  uint64 `json:"step_id"`
	// Rows is the step's batch in execution order.
	Rows []ReproducerRow `json:"rows"`
	// KVSource is KVPages or KVPrefill.
	KVSource string `json:"kv_source"`
	// KVFile names the bundle entry holding the KV pages when KVSource
	// is KVPages, and is empty otherwise.
	KVFile string `json:"kv_file,omitempty"`
	// KVHash is the hex SHA-256 of the KV pages the rows read, as
	// returned by KVDigest.
	KVHash string `json:"kv_hash"`
	// GraphKey identifies the captured CUDA graph the step replayed.
	// It is zero when Eager is set.
	GraphKey uint64 `json:"graph_key"`
	Eager    bool   `json:"eager"`
	// Kernels lists the step's kernels in launch order.
	Kernels     []ReproducerKernel `json:"kernels"`
	WeightsHash string             `json:"weights_hash"`
	DType       string             `json:"dtype"`
	// Settings is the settings snapshot in effect for the step. Only its
	// compacted form is hashed, so reformatting it does not change InputHash.
	Settings json.RawMessage `json:"settings,omitempty"`

	// StepTimeNs is the captured device step time.
	StepTimeNs int64 `json:"step_time_ns"`
	// Cause is the tail cause label attached to the step, if any.
	Cause string `json:"cause,omitempty"`
	// Tracing reports whether tracing was on when the step was captured.
	Tracing bool `json:"tracing"`

	// InputHash is the hex SHA-256 returned by Digest.
	InputHash string `json:"input_hash"`
}

// A ReproducerRow is one row of a reproducer's batch.
type ReproducerRow struct {
	// Kind is RowDecode or RowPrompt.
	Kind string `json:"kind"`
	Seq  uint32 `json:"seq"`
	// Pos is the position of Tokens[0] in its sequence.
	Pos int32 `json:"pos"`
	// SeqLen is the number of KV entries the row reads,
	// at least Pos+len(Tokens).
	SeqLen int32 `json:"seq_len"`
	// Tokens are the row's input tokens: one for a decode row,
	// one or more for a prompt row.
	Tokens []int32 `json:"tokens"`
	// Prefix holds the Pos tokens before Tokens when the reproducer's
	// KVSource is KVPrefill, and is empty otherwise.
	Prefix []int32 `json:"prefix,omitempty"`
	// Output reports whether the row's last token produces a next token.
	Output bool `json:"output"`
}

// A ReproducerKernel names one kernel of a step and the module it came from.
type ReproducerKernel struct {
	Name string `json:"name"`
	// ModuleHash is the hex SHA-256 of the loaded module image.
	ModuleHash string `json:"module_hash"`
}

// KVDigest returns the hex SHA-256 of kv, the form of [Reproducer.KVHash].
func KVDigest(kv []byte) string {
	sum := sha256.Sum256(kv)
	return hex.EncodeToString(sum[:])
}

// Digest returns the hex SHA-256 of r's inputs: version, batch, KV hash,
// graph key and eager flag, kernels and their module hashes, weights hash,
// dtype and compacted settings. StepID, the observations and InputHash
// itself are not hashed. Digest reports an error if r's inputs are invalid.
func (r *Reproducer) Digest() (string, error) {
	if err := r.validateInputs(); err != nil {
		return "", err
	}
	var settings bytes.Buffer
	if len(r.Settings) > 0 {
		if err := json.Compact(&settings, r.Settings); err != nil {
			return "", fmt.Errorf("%w: reproducer settings: %w", ErrArtifactInvalid, err)
		}
	}
	h := sha256.New()
	var b []byte
	b = binary.LittleEndian.AppendUint32(b, uint32(r.Version))
	b = binary.LittleEndian.AppendUint32(b, uint32(len(r.Rows)))
	for _, row := range r.Rows {
		b = appendString(b, row.Kind)
		b = binary.LittleEndian.AppendUint32(b, row.Seq)
		b = binary.LittleEndian.AppendUint32(b, uint32(row.Pos))
		b = binary.LittleEndian.AppendUint32(b, uint32(row.SeqLen))
		b = appendTokens(b, row.Tokens)
		b = appendTokens(b, row.Prefix)
		b = appendBool(b, row.Output)
		h.Write(b)
		b = b[:0]
	}
	b = appendString(b, r.KVHash)
	b = binary.LittleEndian.AppendUint64(b, r.GraphKey)
	b = appendBool(b, r.Eager)
	b = binary.LittleEndian.AppendUint32(b, uint32(len(r.Kernels)))
	for _, k := range r.Kernels {
		b = appendString(b, k.Name)
		b = appendString(b, k.ModuleHash)
	}
	b = appendString(b, r.WeightsHash)
	b = appendString(b, r.DType)
	b = appendString(b, settings.String())
	h.Write(b)
	return hex.EncodeToString(h.Sum(nil)), nil
}

func appendString(b []byte, s string) []byte {
	b = binary.LittleEndian.AppendUint32(b, uint32(len(s)))
	return append(b, s...)
}

func appendBool(b []byte, v bool) []byte {
	if v {
		return append(b, 1)
	}
	return append(b, 0)
}

func appendTokens(b []byte, toks []int32) []byte {
	b = binary.LittleEndian.AppendUint32(b, uint32(len(toks)))
	for _, t := range toks {
		b = binary.LittleEndian.AppendUint32(b, uint32(t))
	}
	return b
}

// Validate checks r's version, structure and bounds, and that InputHash
// equals Digest. A wrong InputHash is reported as ErrReproducerMismatch.
func (r *Reproducer) Validate() error {
	if r == nil {
		return fmt.Errorf("%w: nil reproducer", ErrArtifactInvalid)
	}
	if !validCandidateDigest(r.InputHash) {
		return fmt.Errorf("%w: invalid reproducer input hash %q", ErrArtifactInvalid, r.InputHash)
	}
	if r.StepTimeNs < 0 {
		return fmt.Errorf("%w: negative reproducer step time", ErrArtifactInvalid)
	}
	if !validReproducerString(r.Cause, false) {
		return fmt.Errorf("%w: invalid reproducer cause", ErrArtifactInvalid)
	}
	sum, err := r.Digest()
	if err != nil {
		return err
	}
	if sum != r.InputHash {
		return fmt.Errorf("%w: input hash %s, recorded %s", ErrReproducerMismatch, sum, r.InputHash)
	}
	return nil
}

func (r *Reproducer) validateInputs() error {
	if r == nil {
		return fmt.Errorf("%w: nil reproducer", ErrArtifactInvalid)
	}
	if r.Version != ReproducerVersion {
		return fmt.Errorf("%w: unsupported reproducer version %d (want %d)", ErrArtifactInvalid, r.Version, ReproducerVersion)
	}
	if len(r.Rows) == 0 || len(r.Rows) > maxReproducerRows {
		return fmt.Errorf("%w: reproducer has %d rows", ErrArtifactInvalid, len(r.Rows))
	}
	prefill := false
	switch r.KVSource {
	case KVPages:
		if !validBundleName(r.KVFile) || r.KVFile == "manifest.json" {
			return fmt.Errorf("%w: invalid reproducer kv file %q", ErrArtifactInvalid, r.KVFile)
		}
	case KVPrefill:
		if r.KVFile != "" {
			return fmt.Errorf("%w: prefill reproducer names kv file %q", ErrArtifactInvalid, r.KVFile)
		}
		prefill = true
	default:
		return fmt.Errorf("%w: unknown reproducer kv source %q", ErrArtifactInvalid, r.KVSource)
	}
	tokens := 0
	for i, row := range r.Rows {
		n := len(row.Tokens)
		switch {
		case row.Kind == RowDecode && n == 1, row.Kind == RowPrompt && n >= 1:
		default:
			return fmt.Errorf("%w: reproducer row %d: %s row with %d tokens", ErrArtifactInvalid, i, row.Kind, n)
		}
		if row.Pos < 0 || int64(row.SeqLen) < int64(row.Pos)+int64(n) {
			return fmt.Errorf("%w: reproducer row %d: pos %d, seq_len %d, %d tokens", ErrArtifactInvalid, i, row.Pos, row.SeqLen, n)
		}
		if prefill && len(row.Prefix) != int(row.Pos) || !prefill && len(row.Prefix) != 0 {
			return fmt.Errorf("%w: reproducer row %d: %d prefix tokens at pos %d", ErrArtifactInvalid, i, len(row.Prefix), row.Pos)
		}
		tokens += n + len(row.Prefix)
		if tokens > maxReproducerTokens {
			return fmt.Errorf("%w: reproducer exceeds %d tokens", ErrArtifactInvalid, maxReproducerTokens)
		}
	}
	if !validCandidateDigest(r.KVHash) {
		return fmt.Errorf("%w: invalid reproducer kv hash %q", ErrArtifactInvalid, r.KVHash)
	}
	if r.Eager && r.GraphKey != 0 {
		return fmt.Errorf("%w: eager reproducer with graph key %#x", ErrArtifactInvalid, r.GraphKey)
	}
	if len(r.Kernels) == 0 || len(r.Kernels) > maxReproducerKernels {
		return fmt.Errorf("%w: reproducer has %d kernels", ErrArtifactInvalid, len(r.Kernels))
	}
	for i, k := range r.Kernels {
		if !validReproducerString(k.Name, true) || !validCandidateDigest(k.ModuleHash) {
			return fmt.Errorf("%w: reproducer kernel %d: invalid name or module hash", ErrArtifactInvalid, i)
		}
	}
	if !validCandidateDigest(r.WeightsHash) {
		return fmt.Errorf("%w: invalid reproducer weights hash %q", ErrArtifactInvalid, r.WeightsHash)
	}
	if !validReproducerString(r.DType, true) {
		return fmt.Errorf("%w: invalid reproducer dtype", ErrArtifactInvalid)
	}
	return nil
}

func validReproducerString(s string, required bool) bool {
	return (s != "" || !required) && len(s) <= maxReproducerString && utf8.ValidString(s)
}

// CheckKV reports whether kv, the KV pages a replay loaded or rebuilt,
// hash to r.KVHash. A mismatch is reported as ErrReproducerMismatch.
func (r *Reproducer) CheckKV(kv []byte) error {
	if sum := KVDigest(kv); sum != r.KVHash {
		return fmt.Errorf("%w: kv hash %s, recorded %s", ErrReproducerMismatch, sum, r.KVHash)
	}
	return nil
}

// DecodeReproducer decodes a JSON reproducer, refusing unknown fields and
// trailing data, and validates it.
func DecodeReproducer(data []byte) (*Reproducer, error) {
	r := new(Reproducer)
	if err := decodeStrictJSON(data, r); err != nil {
		return nil, fmt.Errorf("%w: decode reproducer: %w", ErrArtifactInvalid, err)
	}
	if err := r.Validate(); err != nil {
		return nil, err
	}
	return r, nil
}

// Reproducer returns the bundle's validated reproducer manifest entry.
// For KVPages it also checks the named KV entry against the recorded KV hash.
func (b *Bundle) Reproducer() (*Reproducer, error) {
	if b == nil || b.Manifest.Reproducer == nil {
		return nil, fmt.Errorf("%w: bundle has no reproducer", ErrArtifactInvalid)
	}
	r := b.Manifest.Reproducer
	if err := r.Validate(); err != nil {
		return nil, err
	}
	if r.KVSource == KVPages {
		kv, ok := b.Files[r.KVFile]
		if !ok {
			return nil, fmt.Errorf("%w: bundle missing reproducer kv file %q", ErrArtifactInvalid, r.KVFile)
		}
		if err := r.CheckKV(kv); err != nil {
			return nil, err
		}
	}
	return r, nil
}
