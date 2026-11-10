package main

import (
	"fmt"
	"io"
	"os"
	"strconv"
	"strings"
	"sync"
)

// indexerTopK is the number of compressed rows the indexer selects,
// DS4_N_INDEXER_TOP_K for DeepSeek-V4-Flash (ds4.c:601 at 11e8cad).
const indexerTopK = 512

// defaultDecodeIndexerSparseThreshold is the compressed-row count a decode
// step must exceed before it attends only the indexer's selection; below it,
// decode attends every compressed row. It is ds4's default at 11e8cad
// (metal_graph_decode_indexer_sparse_threshold, ds4.c:20912-20947), which its
// CUDA build applies in the decode layer (ds4.c:24260-24265). Layer-major
// prefill selects past indexerTopK regardless (ds4.c:31014).
const defaultDecodeIndexerSparseThreshold = 1024

// decodeIndexerSparseThresholdEnv overrides the default, as in ds4, which
// reads the Metal name on its CUDA build too.
const decodeIndexerSparseThresholdEnv = "DS4_METAL_DECODE_INDEXER_SPARSE_THRESHOLD"

// decodeIndexerSparseThreshold is resolved once per process, as ds4 does.
var decodeIndexerSparseThreshold = sync.OnceValue(func() int {
	return parseDecodeIndexerSparseThreshold(os.Getenv(decodeIndexerSparseThresholdEnv), os.Stderr)
})

// parseDecodeIndexerSparseThreshold returns the threshold env selects: a
// base-10 power of two from 64 to 4096, optionally surrounded by white space.
// An empty env gives the default; an invalid one is reported to w and gives
// the default, as in ds4.
func parseDecodeIndexerSparseThreshold(env string, w io.Writer) int {
	if env == "" {
		return defaultDecodeIndexerSparseThreshold
	}
	v, err := strconv.Atoi(strings.TrimPrefix(strings.TrimSpace(env), "+"))
	if err == nil && v >= 64 && v <= 4096 && v&(v-1) == 0 {
		return v
	}
	fmt.Fprintf(w, "ds4: invalid %s=%s; expected 64, 128, 256, 512, 1024, 2048, or 4096\n", decodeIndexerSparseThresholdEnv, env)
	return defaultDecodeIndexerSparseThreshold
}

// An indexerRoute is the rule a compress step applies to the indexer. It is
// chosen by the operation that reached compress, matched to the ds4 path that
// operation corresponds to, not by whether the step's projections were batched.
type indexerRoute int

const (
	// indexerRoutePrefill selects past indexerTopK indexer rows: ds4's
	// layer-major batch (metal_graph_encode_layer_attention_batch,
	// ds4.c:31014).
	indexerRoutePrefill indexerRoute = iota
	// indexerRouteDecode selects past the decode threshold: ds4's decode
	// layer (metal_graph_encode_decode_layer_phase, ds4.c:24260-24265).
	indexerRouteDecode
)

// resumePrefillMinTokens is ds4's DS4_METAL_RESUME_PREFILL_MIN default
// (ds4.c:38026-38039). A session that extends its checkpoint by fewer tokens
// evaluates each through the decode graph (ds4.c:70962-70975).
const resumePrefillMinTokens = 4

// prefillTokenRoute is the route ds4 gives each token of a prefill run of n
// tokens starting at start, for a run evaluated one token at a time.
// streamingMax is ds4's decode-style limit for a streamed-expert prefill
// (metal_graph_streaming_decode_prefill_max_tokens, ds4.c:32595-32622), or
// zero when experts are not streamed. A run within it takes ds4's decode
// graph, as does a short checkpoint extension; anything else, including a
// final chunk of one token, is layer-major prefill.
func prefillTokenRoute(start, n, streamingMax int) indexerRoute {
	if start > 0 && n < resumePrefillMinTokens || streamingMax > 0 && n <= streamingMax {
		return indexerRouteDecode
	}
	return indexerRoutePrefill
}

// indexerSparse reports whether a compress step on route attends only the
// indexer's selection, given the layer's attention and indexer row counts
// after this step's emits and the decode threshold.
func indexerSparse(route indexerRoute, nComp, nIndexComp, threshold int) bool {
	if route == indexerRouteDecode && nComp <= threshold {
		return false
	}
	return nIndexComp > indexerTopK
}
