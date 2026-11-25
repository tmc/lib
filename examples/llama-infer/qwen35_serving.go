//go:build !tpu

package main

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"github.com/tmc/lib/examples/llama-infer/internal/qwen35"
)

type qwen35Tokenizer struct{ *qwen35.Tokenizer }

func (t qwen35Tokenizer) Encode(text string) ([]int32, error) { return t.Tokenizer.Encode(text), nil }
func (t qwen35Tokenizer) Decode(ids []int32) (string, error)  { return t.Tokenizer.Decode(ids), nil }
func (t qwen35Tokenizer) IsSpecial(id int32) bool             { return t.IsStopToken(id) }

func runQwen35(path, addr string, maxSeq, slots, maxTokens int, seqSet bool) error {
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
	engine, err := qwen35.NewEngine(path, qwen35.EngineOptions{MaxBatch: slots, MaxSeqLen: maxSeq, UseCUDAGraph: true})
	if err != nil {
		return err
	}
	backend := &modelFamilyBackend{engine: engine, tokenizer: qwen35Tokenizer{tokenizer}, used: make([]bool, slots), maxSeq: maxSeq}
	if addr == "" {
		addr = ":8080"
	}
	cfg := Config{Name: filepath.Base(filepath.Clean(path)), ModelPath: path, MaxSeqLen: maxSeq, GenTokens: maxTokens, ServeSlots: slots, ServeMode: true, HTTPAddr: addr}
	server, err := newModelFamilyServer(cfg, backend, backend.tokenizer, qwen35ChatPrompt, slots)
	if err != nil {
		return err
	}
	ctx, stop := notifyShutdown()
	defer stop()
	fmt.Fprintf(os.Stderr, "serving Qwen3.5 on %s\n", addr)
	return serveTelemetry(ctx, addr, server)
}

func qwen35ChatPrompt(messages []ChatMessage) string {
	var prompt strings.Builder
	for _, msg := range messages {
		fmt.Fprintf(&prompt, "<|im_start|>%s\n%s<|im_end|>\n", msg.Role, msg.Content)
	}
	prompt.WriteString("<|im_start|>assistant\n")
	return prompt.String()
}
