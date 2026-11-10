//go:build darwin

package main

import (
	"strings"
	"testing"
)

// The Metal engine sizes its attention output by the hidden size, so it
// refuses a query wider than hidden before it compiles anything.
func TestMetalEngineRefusesWideQuery(t *testing.T) {
	cfg := Config{Name: "wide-query", Dim: 16, HiddenDim: 32, NumLayers: 1, NumHeads: 4, NumKVHeads: 2, HeadDim: 8, VocabSize: 32, MaxSeqLen: 8, TestMode: true}
	_, err := getOrCompileDarwinEngine(cfg)
	if err == nil || !strings.Contains(err.Error(), "query width 32 (4 heads of 8) is not the hidden size 16") {
		t.Fatalf("err = %v, want the query width refusal", err)
	}
}
