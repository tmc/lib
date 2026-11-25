//go:build !tpu

package main

import "testing"

func TestAFMoEChatPrompt(t *testing.T) {
	messages := []ChatMessage{
		{Role: "system", Content: "Keep it brief."},
		{Role: "user", Content: "Hello"},
		{Role: "assistant", Content: "<think>internal</think>\nPrevious answer."},
		{Role: "user", Content: "Continue"},
	}
	want := "<|im_start|>system\nKeep it brief.<|im_end|>\n" +
		"<|im_start|>user\nHello<|im_end|>\n" +
		"<|im_start|>assistant\nPrevious answer.<|im_end|>\n" +
		"<|im_start|>user\nContinue<|im_end|>\n<|im_start|>assistant\n<think>\n"
	got, err := afmoeChatPrompt(messages)
	if err != nil || got != want {
		t.Fatalf("afmoeChatPrompt: got (%q, %v), want %q", got, err, want)
	}
}
