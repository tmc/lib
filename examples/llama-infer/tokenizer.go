package main

import (
	"bytes"
	"container/heap"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"

	"github.com/tmc/lib/hf/hftokenizer"
)

// Tokenizer represents an interface for encoding text and decoding token arrays.
type Tokenizer interface {
	Encode(text string) ([]int32, error)
	Decode(tokens []int32) (string, error)
}

// BpeTokenizer implements a Byte-Pair Encoding tokenizer compatible with Hugging Face tokenizer.json
// and SentencePiece tokenizer.model files.
type BpeTokenizer struct {
	vocab        map[string]int32
	invVocab     map[int32]string
	merges       map[string]int
	scores       map[string]float32
	byteTokens   map[byte]string
	special      map[string]int32
	specialNames []string
	// skip holds the special tokens IsSpecial reports. special also
	// holds added tokens that are ordinary text.
	skip map[int32]bool

	// hf is set for a byte-level BPE tokenizer.json, such as Llama 3's
	// or Qwen's. It replaces every other field.
	hf *hftokenizer.Tokenizer
}

type hfTokenizerSchema struct {
	PreTokenizer json.RawMessage `json:"pre_tokenizer"`
	Model        struct {
		Vocab  map[string]int32 `json:"vocab"`
		Merges []any            `json:"merges"`
	} `json:"model"`
	AddedTokens []struct {
		ID      int32  `json:"id"`
		Content string `json:"content"`
		Special bool   `json:"special"`
	} `json:"added_tokens"`
}

// LoadHFTokenizer parses a Hugging Face tokenizer.json file, falling back to
// a sibling SentencePiece tokenizer.model when tokenizer.json is absent.
// A byte-level BPE file is loaded with hftokenizer, which returns an error
// for a pipeline it does not support.
func LoadHFTokenizer(path string) (*BpeTokenizer, error) {
	if strings.HasSuffix(path, ".model") {
		return LoadSentencePieceTokenizer(path)
	}
	data, err := os.ReadFile(path)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) && filepath.Base(path) == "tokenizer.json" {
			spPath := filepath.Join(filepath.Dir(path), "tokenizer.model")
			if _, spErr := os.Stat(spPath); spErr == nil {
				return LoadSentencePieceTokenizer(spPath)
			}
		}
		return nil, fmt.Errorf("tokenizer: read file: %w", err)
	}

	var schema hfTokenizerSchema
	if err := json.Unmarshal(data, &schema); err != nil {
		return nil, fmt.Errorf("tokenizer: unmarshal json: %w", err)
	}
	if hasByteLevel(schema.PreTokenizer) {
		hf, err := hftokenizer.New(bytes.NewReader(data))
		if err != nil {
			return nil, fmt.Errorf("%s: %w", path, err)
		}
		return &BpeTokenizer{hf: hf}, nil
	}

	vocab := schema.Model.Vocab
	if vocab == nil {
		vocab = make(map[string]int32)
	}
	invVocab := make(map[int32]string, len(vocab))
	for k, v := range vocab {
		invVocab[v] = k
	}

	// Add special/added tokens
	special := make(map[string]int32, len(schema.AddedTokens))
	skip := make(map[int32]bool)
	for _, at := range schema.AddedTokens {
		vocab[at.Content] = at.ID
		invVocab[at.ID] = at.Content
		special[at.Content] = at.ID
		if at.Special {
			skip[at.ID] = true
		}
	}
	specialNames := make([]string, 0, len(special))
	for s := range special {
		specialNames = append(specialNames, s)
	}
	sort.Slice(specialNames, func(i, j int) bool {
		return len(specialNames[i]) > len(specialNames[j])
	})

	merges := make(map[string]int, len(schema.Model.Merges))
	for rank, item := range schema.Model.Merges {
		switch v := item.(type) {
		case string:
			merges[v] = rank
		case []any:
			if len(v) == 2 {
				s0, ok0 := v[0].(string)
				s1, ok1 := v[1].(string)
				if ok0 && ok1 {
					merges[s0+" "+s1] = rank
				}
			}
		}
	}

	byteTokens := make(map[byte]string, 256)
	for b := 0; b < 256; b++ {
		byteTokens[byte(b)] = fmt.Sprintf("<0x%02X>", b)
	}

	return &BpeTokenizer{
		vocab:        vocab,
		invVocab:     invVocab,
		merges:       merges,
		byteTokens:   byteTokens,
		special:      special,
		specialNames: specialNames,
		skip:         skip,
	}, nil
}

// hasByteLevel reports whether a pre_tokenizer is ByteLevel or a
// Sequence that contains it.
func hasByteLevel(raw json.RawMessage) bool {
	var pt struct {
		Type          string            `json:"type"`
		PreTokenizers []json.RawMessage `json:"pretokenizers"`
	}
	if json.Unmarshal(raw, &pt) != nil {
		return false
	}
	if pt.Type == "ByteLevel" {
		return true
	}
	for _, p := range pt.PreTokenizers {
		if hasByteLevel(p) {
			return true
		}
	}
	return false
}

// loadModelTokenizer loads the tokenizer.json, or else the tokenizer.model,
// of the model directory dir. With no dir, or a dir that has neither file,
// it returns the byte tokenizer; any other failure is an error.
func loadModelTokenizer(dir string) (*BpeTokenizer, error) {
	if dir == "" {
		return NewByteTokenizer(), nil
	}
	tok, err := LoadHFTokenizer(filepath.Join(dir, "tokenizer.json"))
	if errors.Is(err, os.ErrNotExist) {
		return NewByteTokenizer(), nil
	}
	if err != nil {
		return nil, fmt.Errorf("load tokenizer: %w", err)
	}
	return tok, nil
}

// LoadSentencePieceTokenizer parses a SentencePiece ModelProto file (tokenizer.model).
func LoadSentencePieceTokenizer(path string) (*BpeTokenizer, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("tokenizer: read sentencepiece model: %w", err)
	}
	return parseSentencePieceModelProto(data)
}

func parseSentencePieceModelProto(data []byte) (*BpeTokenizer, error) {
	vocab := make(map[string]int32)
	invVocab := make(map[int32]string)
	scores := make(map[string]float32)
	special := make(map[string]int32)
	skip := make(map[int32]bool)
	byteTokens := make(map[byte]string, 256)
	for b := 0; b < 256; b++ {
		byteTokens[byte(b)] = fmt.Sprintf("<0x%02X>", b)
	}

	var id int32
	i := 0
	for i < len(data) {
		tag, n := binary.Uvarint(data[i:])
		if n <= 0 {
			return nil, errors.New("tokenizer: invalid sentencepiece protobuf tag")
		}
		i += n
		fieldNum := tag >> 3
		wireType := tag & 7
		switch wireType {
		case 0:
			_, vn := binary.Uvarint(data[i:])
			if vn <= 0 {
				return nil, errors.New("tokenizer: invalid sentencepiece varint")
			}
			i += vn
		case 1:
			if i+8 > len(data) {
				return nil, errors.New("tokenizer: truncated sentencepiece fixed64")
			}
			i += 8
		case 2:
			length, ln := binary.Uvarint(data[i:])
			if ln <= 0 || length > uint64(len(data)-i-ln) {
				return nil, errors.New("tokenizer: truncated sentencepiece length-delimited field")
			}
			i += ln
			sub := data[i : i+int(length)]
			i += int(length)
			if fieldNum == 1 {
				piece, score, ptype, ok := parseSentencePieceEntry(sub)
				if !ok {
					return nil, errors.New("tokenizer: malformed sentencepiece entry")
				}
				vocab[piece] = id
				invVocab[id] = piece
				// Normal (1) and user-defined (4) pieces participate in BPE merges.
				if ptype == 1 || ptype == 4 {
					scores[piece] = score
				}
				// Unknown (2), control (3), and user-defined (4) pieces are matched as special tokens.
				if piece != "" && (ptype == 2 || ptype == 3 || ptype == 4) {
					special[piece] = id
				}
				// Unknown and control pieces are the special tokens a
				// response omits; user-defined pieces are text.
				if ptype == 2 || ptype == 3 {
					skip[id] = true
				}
				id++
			}
		case 5:
			if i+4 > len(data) {
				return nil, errors.New("tokenizer: truncated sentencepiece fixed32")
			}
			i += 4
		default:
			return nil, fmt.Errorf("tokenizer: unsupported protobuf wire type %d", wireType)
		}
	}
	if len(vocab) == 0 {
		return nil, errors.New("tokenizer: sentencepiece model contains no vocabulary pieces")
	}
	specialNames := make([]string, 0, len(special))
	for s := range special {
		specialNames = append(specialNames, s)
	}
	sort.Slice(specialNames, func(i, j int) bool {
		if len(specialNames[i]) != len(specialNames[j]) {
			return len(specialNames[i]) > len(specialNames[j])
		}
		return specialNames[i] < specialNames[j]
	})
	return &BpeTokenizer{
		vocab:        vocab,
		invVocab:     invVocab,
		merges:       make(map[string]int),
		scores:       scores,
		byteTokens:   byteTokens,
		special:      special,
		specialNames: specialNames,
		skip:         skip,
	}, nil
}

func parseSentencePieceEntry(sub []byte) (piece string, score float32, ptype uint64, ok bool) {
	ptype = 1
	j := 0
	for j < len(sub) {
		tag, n := binary.Uvarint(sub[j:])
		if n <= 0 {
			return "", 0, 0, false
		}
		j += n
		fnum := tag >> 3
		wtype := tag & 7
		switch wtype {
		case 0:
			v, vn := binary.Uvarint(sub[j:])
			if vn <= 0 {
				return "", 0, 0, false
			}
			j += vn
			if fnum == 3 {
				ptype = v
			}
		case 1:
			if j+8 > len(sub) {
				return "", 0, 0, false
			}
			j += 8
		case 2:
			l, ln := binary.Uvarint(sub[j:])
			if ln <= 0 || l > uint64(len(sub)-j-ln) {
				return "", 0, 0, false
			}
			j += ln
			if fnum == 1 {
				piece = string(sub[j : j+int(l)])
			}
			j += int(l)
		case 5:
			if j+4 > len(sub) {
				return "", 0, 0, false
			}
			if fnum == 2 {
				score = math.Float32frombits(binary.LittleEndian.Uint32(sub[j : j+4]))
			}
			j += 4
		default:
			return "", 0, 0, false
		}
	}
	return piece, score, ptype, true
}

// NewByteTokenizer creates a default byte-level fallback tokenizer mapping raw bytes 0..255.
func NewByteTokenizer() *BpeTokenizer {
	vocab := make(map[string]int32, 256)
	invVocab := make(map[int32]string, 256)
	byteTokens := make(map[byte]string, 256)

	for b := 0; b < 256; b++ {
		str := string([]byte{byte(b)})
		vocab[str] = int32(b)
		invVocab[int32(b)] = str
		byteTokens[byte(b)] = str
	}

	return &BpeTokenizer{
		vocab:      vocab,
		invVocab:   invVocab,
		merges:     make(map[string]int),
		byteTokens: byteTokens,
	}
}

// Encode converts a string prompt into an array of token IDs. For a
// byte-level tokenizer it matches Hugging Face's add_special_tokens=False:
// callers add BOS.
func (tok *BpeTokenizer) Encode(text string) ([]int32, error) {
	if tok.hf != nil {
		return tok.hf.EncodeRaw(text)
	}
	var tokens []int32
	if len(tok.merges) > 0 || len(tok.scores) > 0 {
		if bosID, ok := tok.vocab["<s>"]; ok {
			tokens = append(tokens, bosID)
		}
	}
	if len(tok.specialNames) > 0 {
		remaining := text
		for len(remaining) > 0 {
			earliestIdx := -1
			var matchedToken string
			for _, st := range tok.specialNames {
				idx := strings.Index(remaining, st)
				if idx != -1 && (earliestIdx == -1 || idx < earliestIdx) {
					earliestIdx = idx
					matchedToken = st
				}
			}
			if earliestIdx == -1 {
				subTokens, err := tok.encodeTextChunk(remaining)
				if err != nil {
					return nil, err
				}
				tokens = append(tokens, subTokens...)
				break
			}
			if earliestIdx > 0 {
				subTokens, err := tok.encodeTextChunk(remaining[:earliestIdx])
				if err != nil {
					return nil, err
				}
				tokens = append(tokens, subTokens...)
			}
			tokens = append(tokens, tok.special[matchedToken])
			remaining = remaining[earliestIdx+len(matchedToken):]
		}
		return tokens, nil
	}
	subTokens, err := tok.encodeTextChunk(text)
	if err != nil {
		return nil, err
	}
	return append(tokens, subTokens...), nil
}

func (tok *BpeTokenizer) encodeTextChunk(text string) ([]int32, error) {
	if len(tok.merges) == 0 && len(tok.scores) == 0 {
		// Fast-path byte tokenizer
		bytes := []byte(text)
		tokens := make([]int32, len(bytes))
		for i, b := range bytes {
			if id, ok := tok.vocab[string([]byte{b})]; ok {
				tokens[i] = id
			} else {
				tokens[i] = int32(b)
			}
		}
		return tokens, nil
	}
	var tokens []int32

	// Check for SentencePiece prefix (\u2581) or GPT-2 prefix (Ġ)
	spPrefix := ""
	if len(tok.scores) > 0 {
		spPrefix = "\u2581"
	} else if _, ok := tok.vocab["\u2581The"]; ok {
		spPrefix = "\u2581"
	} else if _, ok := tok.vocab["ĠThe"]; ok {
		spPrefix = "Ġ"
	}

	words := strings.Fields(text)
	for i, w := range words {
		if spPrefix != "" {
			w = spPrefix + w
		} else if i > 0 {
			w = " " + w
		}

		pieces := tok.bpe(w)
		for _, p := range pieces {
			if id, ok := tok.vocab[p]; ok {
				tokens = append(tokens, id)
			} else {
				// Byte fallback
				for _, b := range []byte(p) {
					hexKey := fmt.Sprintf("<0x%02X>", b)
					if id, ok := tok.vocab[hexKey]; ok {
						tokens = append(tokens, id)
					} else {
						tokens = append(tokens, int32(b))
					}
				}
			}
		}
	}

	return tokens, nil
}

// bpe splits w into runes and merges adjacent pieces, lowest merge rank
// (or highest SentencePiece score) first, leftmost on a tie, until no
// merge applies. A heap of candidate pairs keeps it O(n log n) in the
// runes of w.
func (tok *BpeTokenizer) bpe(w string) []string {
	var nodes []bpeNode
	for _, r := range w {
		nodes = append(nodes, bpeNode{s: string(r), prev: len(nodes) - 1, next: len(nodes) + 1})
	}
	if len(nodes) == 0 {
		return nil
	}
	nodes[len(nodes)-1].next = -1
	var q bpeQueue
	add := func(l, r int) {
		if l < 0 || r < 0 {
			return
		}
		c := bpeCandidate{left: l, right: r, ls: nodes[l].s, rs: nodes[r].s}
		if len(tok.merges) > 0 {
			rank, ok := tok.merges[c.ls+" "+c.rs]
			if !ok {
				return
			}
			c.priority = float64(rank)
		} else {
			score, ok := tok.scores[c.ls+c.rs]
			if !ok || !(score > float32(math.Inf(-1))) {
				return
			}
			c.priority = -float64(score)
		}
		heap.Push(&q, c)
	}
	for i := 0; i+1 < len(nodes); i++ {
		add(i, i+1)
	}
	for q.Len() > 0 {
		c := heap.Pop(&q).(bpeCandidate)
		l, r := &nodes[c.left], &nodes[c.right]
		if l.next != c.right || l.s != c.ls || r.s != c.rs {
			continue // stale: a neighbor merged first
		}
		l.s += r.s
		l.next = r.next
		r.s = ""
		if l.next >= 0 {
			nodes[l.next].prev = c.left
		}
		add(l.prev, c.left)
		add(c.left, l.next)
	}
	var pieces []string
	for i := 0; i >= 0; i = nodes[i].next {
		pieces = append(pieces, nodes[i].s)
	}
	return pieces
}

type bpeNode struct {
	s          string
	prev, next int
}

type bpeCandidate struct {
	priority    float64 // merge rank, or negated score
	left, right int
	ls, rs      string
}

type bpeQueue []bpeCandidate

func (q bpeQueue) Len() int { return len(q) }
func (q bpeQueue) Less(i, j int) bool {
	return q[i].priority < q[j].priority || q[i].priority == q[j].priority && q[i].left < q[j].left
}
func (q bpeQueue) Swap(i, j int) { q[i], q[j] = q[j], q[i] }
func (q *bpeQueue) Push(v any)   { *q = append(*q, v.(bpeCandidate)) }
func (q *bpeQueue) Pop() any {
	old := *q
	v := old[len(old)-1]
	*q = old[:len(old)-1]
	return v
}

// Decode converts token IDs back into a reconstructed text string.
func (tok *BpeTokenizer) Decode(tokens []int32) (string, error) {
	if tok.hf != nil {
		return tok.decodeHF(tokens), nil
	}
	var sb strings.Builder
	for _, id := range tokens {
		if s, ok := tok.invVocab[id]; ok {
			if s == "<s>" || s == "</s>" {
				continue
			}
			// Handle byte fallback <0xNN>
			if strings.HasPrefix(s, "<0x") && strings.HasSuffix(s, ">") && len(s) == 6 {
				if b, err := strconv.ParseUint(s[3:5], 16, 8); err == nil {
					sb.WriteByte(byte(b))
					continue
				}
			}
			// Replace sentencepiece   prefix with space, and GPT-2 Ġ with space, Ċ with newline
			clean := strings.ReplaceAll(s, "\u2581", " ")
			clean = strings.ReplaceAll(clean, " ", " ")
			clean = strings.ReplaceAll(clean, "Ġ", " ")
			clean = strings.ReplaceAll(clean, "Ċ", "\n")
			sb.WriteString(clean)
		} else if id >= 0 && id < 256 {
			sb.WriteByte(byte(id))
		} else {
			sb.WriteString(fmt.Sprintf("<unk:%d>", id))
		}
	}
	return sb.String(), nil
}

// decodeHF returns the bytes of tokens. Special tokens decode to their
// content and unknown IDs to <unk:N>. A token can end inside a UTF-8
// sequence, so decoding tokens one at a time can return invalid UTF-8
// that only their concatenation completes; stopFilter holds such a
// suffix back from a stream.
func (tok *BpeTokenizer) decodeHF(tokens []int32) string {
	var b []byte
	for _, id := range tokens {
		var ok bool
		if b, ok = tok.hf.AppendToken(b, id); !ok {
			b = fmt.Appendf(b, "<unk:%d>", id)
		}
	}
	return string(b)
}

// IsSpecial reports whether id is a special token, which a response
// omits: an added token marked special in tokenizer.json, or a
// SentencePiece control or unknown piece.
func (tok *BpeTokenizer) IsSpecial(id int32) bool {
	if tok.hf != nil {
		return tok.hf.IsSpecial(id)
	}
	return tok.skip[id]
}

// VocabSize returns the total vocabulary size.

func (tok *BpeTokenizer) VocabSize() int {
	if tok.hf != nil {
		return int(tok.hf.MaxTokenID()) + 1
	}
	return len(tok.vocab)
}
