// SPDX-License-Identifier: Apache-2.0

package template_test

import (
	"strings"
	"testing"

	"github.com/tmc/lib/lm/template"
)

func TestRenderLlama3(t *testing.T) {
	msgs := []template.Message{
		{Role: "system", Content: "You are a helpful assistant."},
		{Role: "user", Content: "Hello!"},
	}

	rendered := template.Render(template.FormatLlama3, msgs)
	if !strings.Contains(rendered, "<|begin_of_text|>") {
		t.Error("expected begin_of_text delimiter")
	}
	if !strings.Contains(rendered, "<|start_header_id|>system<|end_header_id|>") {
		t.Error("expected system header delimiter")
	}
	if !strings.Contains(rendered, "<|start_header_id|>assistant<|end_header_id|>") {
		t.Error("expected trailing assistant prompt")
	}
}

func TestRenderChatML(t *testing.T) {
	msgs := []template.Message{
		{Role: "user", Content: "Hello!"},
	}

	rendered := template.Render(template.FormatChatML, msgs)
	if !strings.Contains(rendered, "<|im_start|>user\nHello!<|im_end|>") {
		t.Errorf("unexpected ChatML format:\n%s", rendered)
	}
}
