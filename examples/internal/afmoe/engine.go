// Package afmoe exposes the native CUDA AFMoE decoder.
package afmoe

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strconv"

	"github.com/tmc/lib/nvidia/x/cuda"
)

// Config describes the model and the native decoder's context ceiling.
type Config struct {
	VocabSize int
	MaxSeqLen int
}

// ContextLimit returns the per-request context ceiling for a batch capacity.
func (c Config) ContextLimit(batch int) int {
	if batch < 1 || batch > MaxBatch {
		return 0
	}
	if batch == 1 {
		return c.MaxSeqLen
	}
	return c.MaxSeqLen / (batch * pagedBlockSize) * pagedBlockSize
}

const maxNativeContext = 12032

// MaxBatch is the largest batch supported by Engine.
const MaxBatch = 8

const pagedBlockSize = 16

// Options selects a native serving context and batch capacity.
type Options struct {
	MaxContext int
	MaxBatch   int
	// Precision is "bf16" (default) or "fp8". FP8 compresses routed
	// experts while preserving BF16 storage for the rest of the model.
	Precision string
}

// LoadConfig validates the model configuration without opening CUDA.
func LoadConfig(dir string) (Config, error) {
	raw, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return Config{}, fmt.Errorf("read afmoe config: %w", err)
	}
	cfg, _, err := parseAfmoeConfigAny(raw)
	if err != nil {
		return Config{}, err
	}
	return engineConfig(cfg), nil
}

func engineConfig(cfg *afmoeConfig) Config {
	return Config{VocabSize: cfg.VocabSize, MaxSeqLen: min(cfg.MaxSeqLen, maxNativeContext)}
}

// Engine runs greedy sequences. Callers must serialize its methods.
type Engine struct {
	cfg     Config
	device  *cuda.Device
	weights *afmoeWeights
	decoder *afmoeDecoder
	paged   *afmoePagedBatchDecodeSession
	batch   int
	context int
	pos     int
	active  bool
	broken  bool
}

// Open initializes a native AFMoE engine and streams checkpoint weights to
// CUDA. A zero maxContext selects the full native context ceiling. If setup
// and cleanup both fail, Open returns the remaining owner and an error so
// the caller can retry Close.
func Open(dir string, deviceID, maxContext int) (*Engine, error) {
	return OpenWithOptions(dir, deviceID, Options{MaxContext: maxContext})
}

// OpenWithOptions permits up to MaxBatch independent sequence slots. A zero
// batch keeps the single-slot contiguous path.
func OpenWithOptions(dir string, deviceID int, opt Options) (res *Engine, err error) {
	if os.Getenv("LLAMA_AFMOE_NATIVE_ENABLE") != "1" {
		return nil, fmt.Errorf("afmoe runtime is gated: set LLAMA_AFMOE_NATIVE_ENABLE=1 only after native conformance admission")
	}
	switch opt.Precision {
	case "", "bf16", "fp8":
	default:
		return nil, fmt.Errorf("afmoe unsupported precision %q", opt.Precision)
	}
	serial, exact, mma, err := afmoePrefillEnv()
	if err != nil {
		return nil, err
	}
	if serial == "1" {
		return nil, fmt.Errorf("afmoe serving does not support serial prefill")
	}
	e := new(Engine)
	defer func() {
		if err != nil {
			res = nil
			if closeErr := e.Close(); closeErr != nil {
				err = errors.Join(err, closeErr)
				res = e
			}
		}
	}()
	ck, cfg, err := openAfmoeCheckpoint(dir)
	if ck != nil {
		defer func() {
			if closeErr := ck.Close(); closeErr != nil {
				err = errors.Join(err, fmt.Errorf("close afmoe checkpoint: %w", closeErr))
			}
		}()
	}
	if err != nil {
		return nil, err
	}
	cfgInfo := engineConfig(cfg)
	context, poolContext, batch, err := servingShape(cfgInfo, opt)
	if err != nil {
		return nil, err
	}
	e.cfg, e.context, e.batch = cfgInfo, context, batch
	e.device, err = cuda.NewDevice(deviceID)
	if err != nil {
		return nil, fmt.Errorf("open afmoe CUDA device: %w", err)
	}
	if opt.Precision == "fp8" {
		e.weights, err = streamAfmoeFP8Weights(e.device, ck, cfg)
	} else {
		e.weights, err = streamAfmoeWeights(e.device, ck, cfg)
	}
	if err != nil {
		return nil, err
	}
	e.decoder, err = newAfmoeDecoder(e.device, cfg, e.weights, poolContext, false)
	if err != nil {
		return nil, err
	}
	e.decoder.moe.prefillMMA = mma == "1"
	e.decoder.exactPrefill = exact == "1" || mma == "0"
	if e.weights.fp8 && batch == 1 && !e.decoder.exactPrefill {
		width := max(cfg.HiddenSize, cfg.NumAttentionHeads*cfg.HeadDim())
		e.decoder.lt, err = newAfmoePrefillLT(e.device, e.decoder.tile*width)
		if err != nil {
			return nil, err
		}
	}
	if batch > 1 {
		blocks := (context + pagedBlockSize - 1) / pagedBlockSize
		buckets := make([]int, batch)
		for i := range buckets {
			buckets[i] = i + 1
		}
		e.paged, err = newAfmoePagedBatchDecodeSession(e.decoder, pagedBlockSize, blocks, buckets)
		if err != nil {
			return nil, err
		}
	}
	return e, nil
}

func servingShape(cfg Config, opt Options) (context, pool, batch int, err error) {
	batch = opt.MaxBatch
	if batch == 0 {
		batch = 1
	}
	if batch < 1 || batch > MaxBatch {
		return 0, 0, 0, fmt.Errorf("afmoe batch %d is outside 1..%d", batch, MaxBatch)
	}
	limit := cfg.ContextLimit(batch)
	context = opt.MaxContext
	if context == 0 {
		context = limit
	}
	if context < 1 || context > limit {
		return 0, 0, 0, fmt.Errorf("afmoe context %d is outside 1..%d for batch %d", context, limit, batch)
	}
	pool = context
	if batch > 1 {
		pool = (context + pagedBlockSize - 1) / pagedBlockSize * pagedBlockSize * batch
	}
	return context, pool, batch, nil
}

// Config returns the model's native limits.
func (e *Engine) Config() Config { return e.cfg }

// Close releases the decoder before freeing the weights and device it uses.
func (e *Engine) Close() error {
	e.active = false
	e.broken = true
	if e.paged != nil {
		if err := e.paged.Close(); err != nil {
			return errors.Join(errReleasesHeld, fmt.Errorf("close afmoe paged session: %w", err))
		}
		e.paged = nil
	}
	if e.decoder != nil {
		if err := e.decoder.Close(); err != nil {
			return errors.Join(errReleasesHeld, fmt.Errorf("close afmoe decoder: %w", err))
		}
		e.decoder = nil
	}
	if e.weights != nil {
		if err := e.weights.Free(); err != nil {
			return errors.Join(errReleasesHeld, fmt.Errorf("free afmoe weights: %w", err))
		}
		e.weights = nil
	}
	if e.device != nil {
		if err := e.device.Close(); err != nil {
			return err
		}
		e.device = nil
	}
	return nil
}

// PrefillBatch replaces the sequences in the supplied slots and returns
// their first greedy output tokens.
func (e *Engine) PrefillBatch(slots []int32, prompts [][]int32) ([]int32, error) {
	if e.broken {
		return nil, fmt.Errorf("afmoe engine unavailable")
	}
	if e.paged != nil {
		ids, err := e.slotIDs(slots)
		if err != nil {
			return nil, err
		}
		if len(prompts) != len(ids) {
			return nil, fmt.Errorf("afmoe prefill: mismatched prompts and slots")
		}
		for _, prompt := range prompts {
			if len(prompt) == 0 || len(prompt) > e.context {
				return nil, fmt.Errorf("afmoe prefill: invalid prompt length %d", len(prompt))
			}
			for _, token := range prompt {
				if token < 0 || int(token) >= e.cfg.VocabSize {
					return nil, fmt.Errorf("afmoe prefill: invalid token %d", token)
				}
			}
		}
		out, err := e.paged.prefillSequences(ids, prompts, false)
		if err != nil {
			e.broken = true
		}
		return out, err
	}
	if e.decoder == nil || len(slots) != 1 || slots[0] != 0 || len(prompts) != 1 {
		return nil, fmt.Errorf("afmoe prefill requires one prompt in slot zero")
	}
	e.active = false
	if err := e.decoder.reset(); err != nil {
		return nil, fmt.Errorf("reset afmoe sequence: %w", err)
	}
	token, err := e.decoder.prefill(prompts[0])
	if err != nil {
		return nil, err
	}
	e.pos = len(prompts[0])
	e.active = true
	return []int32{token}, nil
}

// ForwardBatch appends one token per supplied slot and returns the next
// greedy output tokens and, when requested, their logits.
func (e *Engine) ForwardBatch(tokens, slots, positions []int32, wantLogits bool) ([]int32, [][]float32, error) {
	if e.broken {
		return nil, nil, fmt.Errorf("afmoe engine unavailable")
	}
	if e.paged != nil {
		ids, err := e.slotIDs(slots)
		if err != nil {
			return nil, nil, err
		}
		if len(tokens) != len(ids) || len(positions) != len(ids) {
			return nil, nil, fmt.Errorf("afmoe decode: mismatched tokens, slots and positions")
		}
		for i, id := range ids {
			if tokens[i] < 0 || int(tokens[i]) >= e.cfg.VocabSize {
				return nil, nil, fmt.Errorf("afmoe decode: invalid token %d", tokens[i])
			}
			length, ok := e.paged.seqLengths[id]
			if !ok || int(positions[i]) != length || length >= e.context {
				return nil, nil, fmt.Errorf("afmoe decode: invalid position %d in slot %d", positions[i], slots[i])
			}
		}
		out, err := e.paged.DecodeStep(ids, tokens, true)
		if err != nil {
			e.broken = true
			return nil, nil, err
		}
		if !wantLogits {
			return out, nil, nil
		}
		raw := make([]float32, len(ids)*e.cfg.VocabSize)
		if err := e.device.WithContext(func() error {
			return e.decoder.f32["paged_logits"].Slice(0, len(raw)).CopyToHost(raw)
		}); err != nil {
			e.broken = true
			return nil, nil, fmt.Errorf("read afmoe paged logits: %w", err)
		}
		rows := make([][]float32, len(ids))
		for i := range rows {
			rows[i] = raw[i*e.cfg.VocabSize : (i+1)*e.cfg.VocabSize : (i+1)*e.cfg.VocabSize]
		}
		return out, rows, nil
	}
	if e.decoder == nil || !e.active || len(tokens) != 1 || len(slots) != 1 || slots[0] != 0 || len(positions) != 1 || int(positions[0]) != e.pos {
		return nil, nil, fmt.Errorf("afmoe decode requires the next token position in active slot zero")
	}
	token, err := e.decoder.forward(tokens[0], e.pos, true)
	if err != nil {
		e.active = false
		return nil, nil, err
	}
	var logits [][]float32
	if wantLogits {
		row := make([]float32, e.cfg.VocabSize)
		err := e.device.WithContext(func() error {
			return e.decoder.f32["logits"].CopyToHost(row)
		})
		if err != nil {
			e.active = false
			return nil, nil, fmt.Errorf("read afmoe logits: %w", err)
		}
		logits = [][]float32{row}
	}
	e.pos++
	return []int32{token}, logits, nil
}

func (e *Engine) slotIDs(slots []int32) ([]string, error) {
	if len(slots) == 0 || len(slots) > e.batch {
		return nil, fmt.Errorf("afmoe: invalid slot count %d", len(slots))
	}
	ids := make([]string, len(slots))
	var used uint16
	for i, slot := range slots {
		if slot < 0 || int(slot) >= e.batch || used&(1<<slot) != 0 {
			return nil, fmt.Errorf("afmoe: invalid or duplicate slot %d", slot)
		}
		used |= 1 << slot
		ids[i] = strconv.Itoa(int(slot))
	}
	return ids, nil
}
