//go:build !tpu

package main

import (
	"errors"
	"fmt"
	"path/filepath"
	"strings"

	"github.com/tmc/lib/examples/internal/afmoe"
)

type afmoeTokenizer struct {
	*BpeTokenizer
	eos int32
}

func (t afmoeTokenizer) IsStopToken(id int32) bool { return id == t.eos }

func runAFMoE(path, addr string, maxSeq, slots int, seqSet bool, precision string) error {
	model, err := afmoe.LoadConfig(path)
	if err != nil {
		return err
	}
	if precision == "" {
		precision = "bf16"
	}
	if slots == 0 {
		slots = 1
	}
	if slots < 1 || slots > afmoe.MaxBatch {
		return fmt.Errorf("afmoe: -serve-slots must be in 1..%d", afmoe.MaxBatch)
	}
	maxSeq, err = contextLength(maxSeq, model.ContextLimit(slots), seqSet)
	if err != nil {
		return err
	}
	tokenizer, err := LoadHFTokenizer(filepath.Join(path, "tokenizer.json"))
	if err != nil {
		return fmt.Errorf("afmoe tokenizer: %w", err)
	}
	eos, err := tokenizer.Encode("<|im_end|>")
	if err != nil {
		return fmt.Errorf("afmoe stop token: %w", err)
	}
	if len(eos) != 1 || eos[0] < 0 || int(eos[0]) >= model.VocabSize || !tokenizer.IsSpecial(eos[0]) {
		return fmt.Errorf("afmoe tokenizer does not define <|im_end|> as one special token")
	}
	engine, err := afmoe.OpenWithOptions(path, 0, afmoe.Options{MaxContext: maxSeq, MaxBatch: slots, Precision: precision})
	if err != nil {
		if engine != nil {
			err = errors.Join(err, engine.Close())
		}
		return err
	}
	backend := &modelFamilyBackend{
		engine: engine, tokenizer: afmoeTokenizer{tokenizer, eos[0]}, used: make([]bool, slots),
		maxSeq: maxSeq, closeEngine: engine.Close,
	}
	cfg := Config{Precision: precision, Name: filepath.Base(filepath.Clean(path)), ModelPath: path, MaxSeqLen: maxSeq, ServeSlots: slots, ServeMode: true, HTTPAddr: addr}
	return serveModelFamily(cfg, backend, afmoeChatPrompt)
}

// afmoeChatPrompt renders the text-only Trinity-Mini chat template.
func afmoeChatPrompt(messages []ChatMessage) (string, error) {
	var prompt strings.Builder
	for i, msg := range messages {
		content := msg.Content
		switch msg.Role {
		case "system", "user":
			fmt.Fprintf(&prompt, "<|im_start|>%s\n%s<|im_end|>\n", msg.Role, content)
		case "assistant":
			if j := strings.LastIndex(content, "</think>"); j >= 0 {
				content = strings.TrimLeft(content[j+len("</think>"):], "\n")
			}
			fmt.Fprintf(&prompt, "<|im_start|>assistant\n%s<|im_end|>\n", content)
		case "tool":
			if i == 0 || messages[i-1].Role != "tool" {
				prompt.WriteString("<|im_start|>user")
			}
			fmt.Fprintf(&prompt, "\n<tool_response>\n%s\n</tool_response>", content)
			if i == len(messages)-1 || messages[i+1].Role != "tool" {
				prompt.WriteString("<|im_end|>\n")
			}
		default:
			return "", fmt.Errorf("unexpected message role %q", msg.Role)
		}
	}
	prompt.WriteString("<|im_start|>assistant\n<think>\n")
	return prompt.String(), nil
}
