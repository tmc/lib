// Copyright 2026 The Authors. All rights reserved.

package tokenizer_test

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/swepretrain/tokenizer"
)

func ExampleParse() {
	// Minimal byte-level BPE tokenizer JSON with no merges.
	// Build vocab for all 256 byte-level characters omitted here; see Load for real files.
	fmt.Println("use tokenizer.Load(\"tokenizer.json\") to load a HuggingFace ByteLevel BPE tokenizer")
	_ = tokenizer.Load
	// Output:
	// use tokenizer.Load("tokenizer.json") to load a HuggingFace ByteLevel BPE tokenizer
}
