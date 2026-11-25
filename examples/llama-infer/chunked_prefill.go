//go:build !tpu

package main

import "flag"

var servePrefillChunkFlag = flag.Int("serve-prefill-chunk", 0,
	"maximum prompt tokens per prefill step when > 0 (e.g. 512) to interleave long prefills with active decode slots; 0 preserves existing admission")

// effectivePrefillChunk resolves the active prefill chunk cap from an explicit
// loop override (used in tests) or the -serve-prefill-chunk CLI flag.
func effectivePrefillChunk(override int) int {
	if override > 0 {
		return override
	}
	if servePrefillChunkFlag != nil && *servePrefillChunkFlag > 0 {
		return *servePrefillChunkFlag
	}
	return 0
}

// applyPrefillChunkLimit bounds a step's prompt row limit to chunkTokens when
// chunkTokens > 0 so long prefills yield between chunks and interleave cleanly
// with active decode slots. When chunkTokens <= 0 it preserves existing behavior.
func applyPrefillChunkLimit(limit int, reason string, chunkTokens int, decodeRows int) (int, string) {
	if chunkTokens <= 0 || limit <= 0 {
		return limit, reason
	}
	capRows := chunkTokens
	if decodeRows > 0 {
		capRows = min(capRows, max(1, serveMixedRows-decodeRows))
	}
	if limit <= capRows {
		return limit, reason
	}
	if reason == "" || reason == "capacity" {
		return capRows, "prefill_chunk"
	}
	return capRows, reason + ":chunk"
}
