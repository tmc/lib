package main

import (
	"bytes"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"flag"
	"fmt"
	"os"

	"github.com/tmc/lib/examples/internal/continuousbatch"
)

var servePrefillSplitFlag = flag.String("serve-prefill-split", "", "JSONL file of {\"prompt_sha256\", \"split\"}: end a prefill chunk of each named prompt at its split, to reproduce a chunk boundary another run computed the prompt with")

// A prefillSplit is one line of a -serve-prefill-split file.
type prefillSplit struct {
	PromptSHA256 string `json:"prompt_sha256"`
	Split        int    `json:"split"`
}

// readPrefillSplits reads a -serve-prefill-split file into a map from
// prompt key to split position.
func readPrefillSplits(path string) (map[string]int, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	splits := make(map[string]int)
	for i, line := range bytes.Split(data, []byte("\n")) {
		if len(bytes.TrimSpace(line)) == 0 {
			continue
		}
		var s prefillSplit
		if err := json.Unmarshal(line, &s); err != nil {
			return nil, fmt.Errorf("%s:%d: %w", path, i+1, err)
		}
		if len(s.PromptSHA256) != 64 || s.Split <= 0 {
			return nil, fmt.Errorf("%s:%d: want a hex SHA-256 and a positive split", path, i+1)
		}
		if _, dup := splits[s.PromptSHA256]; dup {
			return nil, fmt.Errorf("%s:%d: prompt %s repeated", path, i+1, s.PromptSHA256)
		}
		splits[s.PromptSHA256] = s.Split
	}
	return splits, nil
}

// promptKey returns the key a -serve-prefill-split file names st's prompt
// by: the SHA-256 of its text, or of its token IDs as little-endian
// int32s when it has no text.
func promptKey(st *continuousbatch.State) string {
	h := sha256.New()
	if st.Prompt != "" || len(st.PromptTokenIDs) == 0 {
		h.Write([]byte(st.Prompt))
	} else {
		for _, t := range st.PromptTokenIDs {
			h.Write(binary.LittleEndian.AppendUint32(nil, uint32(t)))
		}
	}
	return hex.EncodeToString(h.Sum(nil))
}

func prefillTokens(cfg Config, tokenizer Tokenizer, state *continuousbatch.State) ([]int32, error) {
	if len(state.PromptTokenIDs) != 0 {
		return append([]int32(nil), state.PromptTokenIDs...), nil
	}
	tokens, err := tokenizer.Encode(state.Prompt)
	if err != nil {
		return nil, fmt.Errorf("prefill tokenize: %w", err)
	}
	if cfg.BOSTokenID != 0 && (len(tokens) == 0 || tokens[0] != cfg.BOSTokenID) {
		tokens = append([]int32{cfg.BOSTokenID}, tokens...)
	}
	return tokens, nil
}
