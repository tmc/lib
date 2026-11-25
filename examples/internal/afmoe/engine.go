// Package afmoe exposes the native CUDA AFMoE decoder.
package afmoe

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"

	"github.com/tmc/lib/nvidia/x/cuda"
)

// Config describes the model and the native decoder's context ceiling.
type Config struct {
	VocabSize int
	MaxSeqLen int
}

const maxNativeContext = 12032

// MaxBatch is the number of independent sequences supported by Engine.
const MaxBatch = 1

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

// Engine runs a single greedy sequence. Callers must serialize its methods.
type Engine struct {
	cfg     Config
	device  *cuda.Device
	weights *afmoeWeights
	decoder *afmoeDecoder
	pos     int
	active  bool
}

// Open initializes a native AFMoE engine and streams checkpoint weights to
// CUDA. A zero maxContext selects the full native context ceiling. If setup
// and cleanup both fail, Open returns the remaining owner and an error so
// the caller can retry Close.
func Open(dir string, deviceID, maxContext int) (res *Engine, err error) {
	if os.Getenv("LLAMA_AFMOE_NATIVE_ENABLE") != "1" {
		return nil, fmt.Errorf("afmoe runtime is gated: set LLAMA_AFMOE_NATIVE_ENABLE=1 only after native conformance admission")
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
	if maxContext == 0 {
		maxContext = cfgInfo.MaxSeqLen
	}
	if maxContext < 1 || maxContext > cfgInfo.MaxSeqLen {
		return nil, fmt.Errorf("afmoe context %d is outside 1..%d", maxContext, cfgInfo.MaxSeqLen)
	}
	e.cfg = cfgInfo
	e.device, err = cuda.NewDevice(deviceID)
	if err != nil {
		return nil, fmt.Errorf("open afmoe CUDA device: %w", err)
	}
	e.weights, err = streamAfmoeWeights(e.device, ck, cfg)
	if err != nil {
		return nil, err
	}
	e.decoder, err = newAfmoeDecoder(e.device, cfg, e.weights, maxContext, false)
	if err != nil {
		return nil, err
	}
	e.decoder.moe.prefillMMA = mma == "1"
	e.decoder.exactPrefill = exact == "1" || mma == "0"
	return e, nil
}

// Config returns the model's native limits.
func (e *Engine) Config() Config { return e.cfg }

// Close releases the decoder before freeing the weights and device it uses.
func (e *Engine) Close() error {
	e.active = false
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

// PrefillBatch replaces the sequence in slot zero and returns the first
// greedy output token.
func (e *Engine) PrefillBatch(slots []int32, prompts [][]int32) ([]int32, error) {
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

// ForwardBatch appends one token to slot zero and returns the next greedy
// output token and, when requested, its logits.
func (e *Engine) ForwardBatch(tokens, slots, positions []int32, wantLogits bool) ([]int32, [][]float32, error) {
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
