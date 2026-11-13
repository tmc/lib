package sglangserver

import (
	"encoding/json"
	"strconv"
)

// metaInfo returns a response's meta_info, each value encoded as JSON.
// The gRPC API sends the values as strings, as SGLang's bridge does;
// the HTTP API embeds them. g is nil until the request finishes.
func metaInfo(id string, prompt, completion int, g *generation) map[string]json.RawMessage {
	m := map[string]json.RawMessage{
		"id":                jsonString(id),
		"prompt_tokens":     json.RawMessage(strconv.Itoa(prompt)),
		"completion_tokens": json.RawMessage(strconv.Itoa(completion)),
		"finish_reason":     json.RawMessage("null"),
	}
	if g != nil {
		m["finish_reason"] = finishReason(g)
		m["cached_tokens"] = json.RawMessage(strconv.Itoa(g.CachedTokens))
		m["e2e_latency"] = json.RawMessage(strconv.FormatFloat(g.elapsed.Seconds(), 'g', -1, 64))
	}
	return m
}

// finishReason encodes g's finish as SGLang's meta_info.finish_reason.
func finishReason(g *generation) json.RawMessage {
	var v any
	switch g.Reason {
	case FinishStop:
		v = struct {
			Type    string `json:"type"`
			Matched int32  `json:"matched"`
		}{g.Reason, g.Matched}
	case FinishLength:
		v = struct {
			Type   string `json:"type"`
			Length int    `json:"length"`
		}{g.Reason, g.completion}
	default:
		v = struct {
			Type    string `json:"type"`
			Message string `json:"message"`
		}{g.Reason, g.Message}
	}
	b, _ := json.Marshal(v) // cannot fail: fixed struct of strings and integers
	return b
}

func jsonString(s string) json.RawMessage {
	b, _ := json.Marshal(s) // cannot fail for a string
	return b
}

// metaStrings converts meta_info for a gRPC GenerateResponse.
func metaStrings(m map[string]json.RawMessage) map[string]string {
	s := make(map[string]string, len(m))
	for k, v := range m {
		s[k] = string(v)
	}
	return s
}
