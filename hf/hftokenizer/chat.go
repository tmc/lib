package hftokenizer

import (
	"errors"
	"fmt"
	"strings"
)

// A ChatMessage is one message of a conversation. Its JSON form is that of
// a Hugging Face chat message with string content.
type ChatMessage struct {
	// Role is "system", "user", "assistant" or "tool".
	Role    string `json:"role"`
	Content string `json:"content"`

	// ReasoningContent, if non-nil, is the reasoning of an assistant
	// message, and Content is used unchanged. If nil, the reasoning is
	// taken from a <think>...</think> block in Content.
	ReasoningContent *string `json:"reasoning_content,omitempty"`
}

// ChatOptions controls the end of a rendered conversation.
type ChatOptions struct {
	// AddGenerationPrompt appends the header of an assistant turn.
	AddGenerationPrompt bool

	// DisableThinking makes the generation prompt close an empty think
	// block, as enable_thinking=False does.
	DisableThinking bool
}

// qwen35ChatTemplateSHA256 is the SHA-256 of the chat_template.jinja that
// RenderQwen35Chat reproduces.
const qwen35ChatTemplateSHA256 = "a4aee8afcf2e0711942cf848899be66016f8d14a889ff9ede07bca099c28f715"

// RenderQwen35Chat renders a text conversation as the Qwen 3.5 chat
// template does: chat_template.jinja of nvidia/Qwen3.5-122B-A10B-NVFP4,
// SHA-256 a4aee8afcf2e0711942cf848899be66016f8d14a889ff9ede07bca099c28f715,
// with no tools, tool calls, images or videos.
//
// As in the template, message content is trimmed of white space as
// Python's str.strip trims it (which includes U+001C through U+001F), only
// the first message may have the system role, and assistant messages after
// the last user query begin with a think block. A user message whose
// content is wrapped in <tool_response> tags is not a query. Consecutive
// tool messages form one user turn.
//
// RenderQwen35Chat returns an error where the template raises an exception:
// for no messages, no user query, a system message after the first, or an
// unknown role.
func RenderQwen35Chat(msgs []ChatMessage, opts ChatOptions) (string, error) {
	if len(msgs) == 0 {
		return "", errors.New("chat template: no messages provided")
	}
	var b strings.Builder
	if msgs[0].Role == "system" {
		b.WriteString("<|im_start|>system\n" + pyStrip(msgs[0].Content) + "<|im_end|>\n")
	}
	lastQuery := -1
	for i := len(msgs) - 1; i >= 0; i-- {
		if msgs[i].Role != "user" {
			continue
		}
		c := pyStrip(msgs[i].Content)
		if !strings.HasPrefix(c, "<tool_response>") || !strings.HasSuffix(c, "</tool_response>") {
			lastQuery = i
			break
		}
	}
	if lastQuery < 0 {
		return "", errors.New("chat template: no user query found in messages")
	}
	for i, m := range msgs {
		content := pyStrip(m.Content)
		switch m.Role {
		case "system":
			if i != 0 {
				return "", fmt.Errorf("chat template: message %d: system message must be at the beginning", i)
			}
		case "user":
			b.WriteString("<|im_start|>user\n" + content + "<|im_end|>\n")
		case "assistant":
			var reasoning string
			if m.ReasoningContent != nil {
				reasoning = *m.ReasoningContent
			} else if before, _, ok := strings.Cut(content, "</think>"); ok {
				before = strings.TrimRight(before, "\n")
				if j := strings.LastIndex(before, "<think>"); j >= 0 {
					before = before[j+len("<think>"):]
				}
				reasoning = strings.TrimLeft(before, "\n")
				content = content[strings.LastIndex(content, "</think>")+len("</think>"):]
				content = strings.TrimLeft(content, "\n")
			}
			b.WriteString("<|im_start|>assistant\n")
			if i > lastQuery {
				b.WriteString("<think>\n" + pyStrip(reasoning) + "\n</think>\n\n")
			}
			b.WriteString(content + "<|im_end|>\n")
		case "tool":
			if i > 0 && msgs[i-1].Role != "tool" {
				b.WriteString("<|im_start|>user")
			}
			b.WriteString("\n<tool_response>\n" + content + "\n</tool_response>")
			if i == len(msgs)-1 || msgs[i+1].Role != "tool" {
				b.WriteString("<|im_end|>\n")
			}
		default:
			return "", fmt.Errorf("chat template: message %d: unexpected message role %q", i, m.Role)
		}
	}
	if opts.AddGenerationPrompt {
		b.WriteString("<|im_start|>assistant\n")
		if opts.DisableThinking {
			b.WriteString("<think>\n\n</think>\n\n")
		} else {
			b.WriteString("<think>\n")
		}
	}
	return b.String(), nil
}

// pyStrip trims s as Python's str.strip does with no argument, the
// behavior of Jinja's trim filter.
func pyStrip(s string) string { return strings.TrimFunc(s, isPySpace) }

// isPySpace reports whether Python's str.isspace is true for r: the
// Unicode White_Space characters and U+001C through U+001F.
func isPySpace(r rune) bool {
	return r >= 0x9 && r <= 0xd || r >= 0x1c && r <= 0x20 || r == 0x85 || r == 0xa0 || r == 0x1680 ||
		r >= 0x2000 && r <= 0x200a || r == 0x2028 || r == 0x2029 || r == 0x202f || r == 0x205f || r == 0x3000
}
