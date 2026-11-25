//go:build !tpu

package main

import (
	"fmt"
	"path/filepath"

	"github.com/tmc/lib/examples/llama-infer/internal/qwen35"
	"github.com/tmc/lib/hf/hftokenizer"
)

type qwen35Tokenizer struct{ *qwen35.Tokenizer }

func (t qwen35Tokenizer) Encode(text string) ([]int32, error) { return t.Tokenizer.Encode(text), nil }
func (t qwen35Tokenizer) Decode(ids []int32) (string, error)  { return t.Tokenizer.Decode(ids), nil }
func (t qwen35Tokenizer) IsSpecial(id int32) bool             { return t.IsStopToken(id) }

func runQwen35(path, addr string, maxSeq, slots int, seqSet bool) error {
	model, err := qwen35.LoadConfig(path)
	if err != nil {
		return err
	}
	maxSeq, err = contextLength(maxSeq, model.MaxPositionEmbeddings, seqSet)
	if err != nil {
		return err
	}
	if slots == 0 {
		slots = 8
	}
	if slots < 1 || slots > 8 {
		return fmt.Errorf("qwen35: -serve-slots must be between 1 and 8")
	}
	tokenizer, err := qwen35.LoadTokenizer(path)
	if err != nil {
		return err
	}
	// Routed experts use managed memory and the qualified eager decode path.
	engine, err := qwen35.NewEngine(path, qwen35.EngineOptions{MaxBatch: slots, MaxSeqLen: maxSeq, UseCUDAGraph: !model.IsMoE()})
	if err != nil {
		return err
	}
	backend := &modelFamilyBackend{
		engine: engine, tokenizer: qwen35Tokenizer{tokenizer}, used: make([]bool, slots), maxSeq: maxSeq,
		closeEngine: func() error { engine.Close(); return nil },
	}
	cfg := Config{Name: filepath.Base(filepath.Clean(path)), ModelPath: path, MaxSeqLen: maxSeq, ServeSlots: slots, ServeMode: true, HTTPAddr: addr}
	return serveModelFamily(cfg, backend, qwen35ChatPrompt)
}

func qwen35ChatPrompt(messages []ChatMessage) (string, error) {
	msgs := make([]hftokenizer.ChatMessage, len(messages))
	for i, msg := range messages {
		msgs[i] = hftokenizer.ChatMessage{Role: msg.Role, Content: msg.Content}
	}
	return hftokenizer.RenderQwen35Chat(msgs, hftokenizer.ChatOptions{AddGenerationPrompt: true})
}
