# Hugging Face byte-level BPE

`hftokenizer.New` reads `tokenizer.json` from an `io.Reader`. The tokenizer is
immutable and supports concurrent encoding and decoding. It has no runtime
module dependencies and does not fetch model files.

Supported pipelines use deterministic byte-level BPE, optionally with
`ignore_merges`, the GPT-2, Qwen2, Qwen3.5 or Llama3 split pattern, no
normalization or NFC, literal added tokens, and no post-processor, ByteLevel
processing, a single-input TemplateProcessing sequence, or a Sequence of those
two, as Llama 3 has. The file controls BOS insertion. Unknown pipeline options, padding,
truncation, stochastic merges, byte fallback, and added-token normalization,
word-boundary or stripping policies return errors.

`Decode` omits added tokens marked special and performs lossy UTF-8 decoding.
`DecodeBytes` returns the bytes before that conversion: a streaming caller must
retain incomplete UTF-8 across token boundaries. `AppendToken` appends one
token's bytes, including a special token's content. Unknown IDs return errors.
`MaxTokenID` permits checking the tokenizer against an embedding table; it is
not a count of contiguous vocabulary entries.

Unicode letter, mark and number categories are pinned to version 16.0.0. NFC
uses version 9.0.0, as used by `unicode-normalization-alignments` 0.1.12 in Hugging Face
`tokenizers` 0.22.2. This intentionally differs from using the installed Go
version's Unicode data. The generated data comes from the Unicode Consortium;
input URLs and SHA-256 hashes are in `internal/genunicode/sources.json`.
`go generate` verifies those hashes before regenerating the tables.

Portable tests compare six synthetic pipelines with `tokenizers` 0.22.2.
Their generator and provenance are in `testdata`. Optional reference tests use
`HF_TOKENIZER_REFERENCE_DIR`, `HF_SPLITTER_REFERENCE`,
`HF_NORMALIZATION_REFERENCE_DIR`, and `HF_NORMALIZATION_TEST` for larger local
corpora. A pinned Qwen2.5-0.5B tokenizer has been checked with the first test;
the GPT-2 and Llama3 pipeline tests use synthetic vocabularies.
`testdata/llama3_pretokenize.json` holds the pieces `tokenizers` 0.23.3
splits about 31,000 strings into with the Llama 3 pattern; its generator is
`testdata/gen_llama3_pretokenize.py`.

`RenderQwen35Chat` renders a text conversation (system, user, assistant and
tool messages, with no tool definitions or images) as the Qwen3.5
`chat_template.jinja` does, including its errors. The Qwen3.5 fixtures in
`testdata`, written by `testdata/gen_qwen35.py`, compare the split pattern and
the chat rendering offline; set `QWEN35_TOKENIZER` to the real
`tokenizer.json` to compare token IDs as well. This package does not evaluate
other chat templates or provide pair encodings, offsets, padding, truncation
or SentencePiece tokenization.
