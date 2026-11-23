package main

import (
	"encoding/json"
	"strings"
	"testing"
)

func TestProviderToolCall(t *testing.T) {
	for _, sample := range []struct{ kind, data string }{
		{"openai", `{"choices":[{"message":{"tool_calls":[{"id":"c1","type":"function","function":{"name":"vfs_list","arguments":"{}"}}]}}],"usage":{"prompt_tokens":3,"completion_tokens":2}}`},
		{"anthropic", `{"content":[{"type":"tool_use","id":"c1","name":"vfs_list","input":{}}],"usage":{"input_tokens":3,"output_tokens":2}}`},
		{"gemini", `{"candidates":[{"content":{"parts":[{"functionCall":{"id":"c1","name":"vfs_list","args":{}},"thoughtSignature":"opaque"}]}}],"usageMetadata":{"promptTokenCount":3,"candidatesTokenCount":2}}`},
	} {
		t.Run(sample.kind, func(t *testing.T) {
			p := httpProvider{kind: sample.kind, model: "offline"}
			r, err := p.decode(json.NewDecoder(strings.NewReader(sample.data)))
			if err != nil {
				t.Fatal(err)
			}
			if len(r.Calls) != 1 || r.Calls[0].Name != "vfs_list" || r.Calls[0].ID != "c1" ||
				string(r.Calls[0].Arguments) != "{}" || r.Usage == nil || r.Usage.Input == nil || *r.Usage.Input != 3 {
				t.Fatalf("decoded reply: %+v", r)
			}
			result := toolResult{Call: r.Calls[0], Raw: json.RawMessage(`{"content":[]}`)}
			_, req := p.request("prompt", nil, []turn{{reply: r, Results: []toolResult{result}}})
			raw, err := json.Marshal(req)
			if err != nil {
				t.Fatal(err)
			}
			if sample.kind == "gemini" && !strings.Contains(string(raw), `"thoughtSignature":"opaque"`) {
				t.Fatalf("Gemini request discarded call metadata: %s", raw)
			}
		})
	}
}
