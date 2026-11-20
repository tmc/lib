package main

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"errors"
	"flag"
	"fmt"
	"math"
	"strconv"
	"strings"

	"github.com/tmc/lib/nvidia/x/host/safetensors"
)

var (
	logitsOutFlag = flag.String("logits-out", "", "teacher-force the prompt through the decode step, one token at a time, and write the logits at the -logits-at positions to this safetensors file instead of generating")
	logitsAtFlag  = flag.String("logits-at", "", "with -logits-out, the positions: comma-separated positions and start:end[:step] ranges, end exclusive (default: every position)")
	logitsRefFlag = flag.Bool("logits-ref", false, "with -logits-out, compute the logits with the float64 CPU reference instead of the GPU")
)

// parsePositions parses a -logits-at list for a prompt of n tokens. The
// positions must be in [0, n), increasing, and not repeated.
func parsePositions(spec string, n int) ([]int, error) {
	if strings.TrimSpace(spec) == "" {
		at := make([]int, n)
		for i := range at {
			at[i] = i
		}
		return at, nil
	}
	var at []int
	for _, part := range strings.Split(spec, ",") {
		f := strings.Split(strings.TrimSpace(part), ":")
		if len(f) > 3 {
			return nil, fmt.Errorf("position range %q has more than three fields", part)
		}
		v := make([]int, len(f))
		for i, s := range f {
			x, err := strconv.Atoi(s)
			if err != nil {
				return nil, fmt.Errorf("position range %q: %w", part, err)
			}
			v[i] = x
		}
		start, end, step := v[0], v[0]+1, 1
		if len(v) > 1 {
			end = v[1]
		}
		if len(v) > 2 {
			step = v[2]
		}
		if step <= 0 || end <= start {
			return nil, fmt.Errorf("position range %q is empty", part)
		}
		for p := start; p < end; p += step {
			if p < 0 || p >= n {
				return nil, fmt.Errorf("position %d outside the %d-token prompt", p, n)
			}
			if len(at) > 0 && p <= at[len(at)-1] {
				return nil, fmt.Errorf("position %d is not after %d", p, at[len(at)-1])
			}
			at = append(at, p)
		}
	}
	return at, nil
}

// teacherForce runs each prompt token through step at its position, in
// order, and after each position in at reads the logits it left. The
// logits at position p are the model's prediction of token p+1.
func teacherForce(prompt []int32, at []int, step func(tok int32, pos int) error, read func() ([]float32, error)) ([][]float32, error) {
	out := make([][]float32, 0, len(at))
	next := 0
	for pos, tok := range prompt {
		if next == len(at) {
			break
		}
		if err := step(tok, pos); err != nil {
			return nil, fmt.Errorf("decode step at position %d: %w", pos, err)
		}
		if pos != at[next] {
			continue
		}
		row, err := read()
		if err != nil {
			return nil, fmt.Errorf("read logits at position %d: %w", pos, err)
		}
		out = append(out, row)
		next++
	}
	return out, nil
}

// writeLogits writes the logits rows at positions at to path as a
// safetensors file with tensors "positions" (I32 [n]) and "logits" (F32
// or F64 [n, vocab]), and metadata naming the prompt's SHA-256 and the
// source of the logits.
func writeLogits[T float32 | float64](path string, prompt []int32, at []int, rows [][]T, source string) error {
	if len(rows) != len(at) {
		return fmt.Errorf("write logits: %d rows for %d positions", len(rows), len(at))
	}
	if len(rows) == 0 {
		return errors.New("write logits: no positions")
	}
	vocab := len(rows[0])
	pos := make([]byte, 0, 4*len(at))
	for _, p := range at {
		pos = binary.LittleEndian.AppendUint32(pos, uint32(p))
	}
	var zero T
	dtype, size := safetensors.F32, 4
	if any(zero) == any(float64(0)) {
		dtype, size = safetensors.F64, 8
	}
	data := make([]byte, 0, size*vocab*len(rows))
	for i, r := range rows {
		if len(r) != vocab {
			return fmt.Errorf("write logits: row %d has %d logits, want %d", i, len(r), vocab)
		}
		for _, v := range r {
			if size == 8 {
				data = binary.LittleEndian.AppendUint64(data, math.Float64bits(float64(v)))
			} else {
				data = binary.LittleEndian.AppendUint32(data, math.Float32bits(float32(v)))
			}
		}
	}
	h := sha256.New()
	for _, t := range prompt {
		h.Write(binary.LittleEndian.AppendUint32(nil, uint32(t)))
	}
	return safetensors.WriteFile(path, []safetensors.Tensor{
		{Name: "positions", Dtype: safetensors.I32, Shape: []int{len(at)}, Data: pos},
		{Name: "logits", Dtype: dtype, Shape: []int{len(rows), vocab}, Data: data},
	}, map[string]string{
		"prompt_tokens": strconv.Itoa(len(prompt)),
		"prompt_sha256": hex.EncodeToString(h.Sum(nil)),
		"source":        source,
	})
}

// writeRefLogits writes the -logits-ref reference for prompt.
func writeRefLogits(w *ModelWeights, cfg *ModelConfig, prompt []int32) error {
	at, err := parsePositions(*logitsAtFlag, len(prompt))
	if err != nil {
		return fmt.Errorf("-logits-at: %w", err)
	}
	// Causal attention: tokens after the last position change nothing.
	rows, err := refLogits(w, cfg, prompt[:at[len(at)-1]+1], at)
	if err != nil {
		return err
	}
	if err := writeLogits(*logitsOutFlag, prompt, at, rows, "float64 cpu reference"); err != nil {
		return err
	}
	fmt.Printf("LOGITS: %d positions of %d prompt tokens, float64 reference, to %s\n", len(at), len(prompt), *logitsOutFlag)
	return nil
}

// writeGPULogits writes the -logits-out logits of the decode step: the
// CUDA graph when there is one, else forward. Each step leaves its logits
// in sp.Logits.
func writeGPULogits(prompt []int32, vocab int, sp *GPUScratchpad, dg *DecodeGraph, forward func(tok int32, pos int) (int32, error)) error {
	if *specDraftFlag > 0 {
		return errors.New("-logits-out cannot be combined with -draft: it reads the plain decode step's logits")
	}
	at, err := parsePositions(*logitsAtFlag, len(prompt))
	if err != nil {
		return fmt.Errorf("-logits-at: %w", err)
	}
	step, read := decodeStep(vocab, sp, dg, forward)
	rows, err := teacherForce(prompt, at, step, read)
	if err != nil {
		return err
	}
	if err := writeLogits(*logitsOutFlag, prompt, at, rows, "gpu decode step"); err != nil {
		return err
	}
	fmt.Printf("LOGITS: %d positions of %d prompt tokens, decode step, to %s\n", len(at), len(prompt), *logitsOutFlag)
	return nil
}

// decodeStep returns a teacher-forced step through the decode step, the
// CUDA graph when there is one, else forward, and a read of the logits
// it leaves in sp.Logits.
func decodeStep(vocab int, sp *GPUScratchpad, dg *DecodeGraph, forward func(tok int32, pos int) (int32, error)) (step func(tok int32, pos int) error, read func() ([]float32, error)) {
	step = func(tok int32, pos int) error {
		if dg == nil {
			_, err := forward(tok, pos)
			return err
		}
		// The graph reads its input token from sp.TokenOut, where the
		// step before it left its sample.
		if err := sp.TokenOut.CopyFromHost([]int32{tok}); err != nil {
			return err
		}
		_, err := dg.Step(pos, nil)
		return err
	}
	read = func() ([]float32, error) {
		row := make([]float32, vocab)
		return row, sp.Logits.CopyToHost(row)
	}
	return step, read
}
