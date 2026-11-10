// Package hftokenizer reads deterministic byte-level BPE tokenizer.json files.
// It supports GPT-2, Qwen2, Qwen3.5 and Llama3 pre-tokenization, optional NFC normalization,
// ignore_merges, literal added tokens, and single-input template processing, alone or in
// a Sequence post-processor with ByteLevel. Unicode categories are pinned to 16.0.0 and NFC
// data to 9.0.0, matching tokenizers 0.22.2. Unsupported pipeline options, and unknown or
// malformed components or Sequence members, return errors. It does not tokenize input pairs.
//
// RenderQwen35Chat renders a text conversation as the Qwen3.5 chat template does.
// It does not evaluate other chat templates.
//
// Encode applies the file's post-processor, including any declared BOS tokens.
// Decode and DecodeBytes omit added tokens marked special. No token IDs or
// vocabulary conventions are inferred from model names.
//
// This package is experimental. Its API may change in any release.
package hftokenizer
