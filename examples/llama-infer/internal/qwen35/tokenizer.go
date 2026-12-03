package qwen35

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"unicode"
	"unicode/utf8"
)

// Tokenizer implements pure-Go ByteLevel BPE encoding and decoding compatible
// with Qwen3.5 / Qwen3.8 HuggingFace tokenizer.json files.
type Tokenizer struct {
	vocab        map[string]int32
	idToToken    []string
	merges       map[bpePair]int
	addedTokens  map[string]int32
	addedOrdered []string // sorted longest-first for greedy matching
	specialIDs   map[int32]bool
	eosID        int32
	bosID        int32
}

type bpePair struct {
	a, b string
}

type rawTokenizerJSON struct {
	AddedTokens []struct {
		ID      int32  `json:"id"`
		Content string `json:"content"`
		Special bool   `json:"special"`
	} `json:"added_tokens"`
	Model struct {
		Type   string            `json:"type"`
		Vocab  map[string]int32  `json:"vocab"`
		Merges []json.RawMessage `json:"merges"`
	} `json:"model"`
}

// ByteLevel GPT-2 / Qwen bijection between bytes [0..255] and Unicode runes.
var (
	byteToRune [256]rune
	runeToByte map[rune]byte
)

func init() {
	runeToByte = make(map[rune]byte, 256)
	used := make([]bool, 256)
	var bs []int
	for b := int('!'); b <= int('~'); b++ {
		bs = append(bs, b)
		used[b] = true
	}
	for b := 0xA1; b <= 0xAC; b++ {
		bs = append(bs, b)
		used[b] = true
	}
	for b := 0xAE; b <= 0xFF; b++ {
		bs = append(bs, b)
		used[b] = true
	}
	cs := make([]int, len(bs))
	copy(cs, bs)
	n := 0
	for b := 0; b < 256; b++ {
		if !used[b] {
			bs = append(bs, b)
			cs = append(cs, 256+n)
			n++
		}
	}
	for i, b := range bs {
		r := rune(cs[i])
		byteToRune[b] = r
		runeToByte[r] = byte(b)
	}
}

// LoadTokenizer loads tokenizer.json from modelDir.
func LoadTokenizer(modelDir string) (*Tokenizer, error) {
	data, err := os.ReadFile(filepath.Join(modelDir, "tokenizer.json"))
	if err != nil {
		return nil, fmt.Errorf("qwen35: read tokenizer.json: %w", err)
	}
	return ParseTokenizer(data)
}

// ParseTokenizer parses a HuggingFace ByteLevel BPE tokenizer.json payload.
func ParseTokenizer(data []byte) (*Tokenizer, error) {
	var raw rawTokenizerJSON
	if err := json.Unmarshal(data, &raw); err != nil {
		return nil, fmt.Errorf("qwen35: parse tokenizer.json: %w", err)
	}
	maxID := int32(0)
	for _, id := range raw.Model.Vocab {
		if id > maxID {
			maxID = id
		}
	}
	for _, at := range raw.AddedTokens {
		if at.ID > maxID {
			maxID = at.ID
		}
	}

	idToToken := make([]string, maxID+1)
	vocab := make(map[string]int32, len(raw.Model.Vocab)+len(raw.AddedTokens))
	for tok, id := range raw.Model.Vocab {
		vocab[tok] = id
		if int(id) < len(idToToken) {
			idToToken[id] = tok
		}
	}

	added := make(map[string]int32, len(raw.AddedTokens))
	addedOrdered := make([]string, 0, len(raw.AddedTokens))
	specialIDs := make(map[int32]bool)
	var eosID, bosID int32 = -1, -1
	for _, at := range raw.AddedTokens {
		vocab[at.Content] = at.ID
		added[at.Content] = at.ID
		addedOrdered = append(addedOrdered, at.Content)
		if int(at.ID) < len(idToToken) {
			idToToken[at.ID] = at.Content
		}
		if at.Special {
			specialIDs[at.ID] = true
		}
		if at.Content == "<|endoftext|>" {
			if eosID < 0 {
				eosID = at.ID
			}
			if bosID < 0 {
				bosID = at.ID
			}
		}
		if at.Content == "<|im_end|>" {
			specialIDs[at.ID] = true
		}
	}
	sort.Slice(addedOrdered, func(i, j int) bool {
		if len(addedOrdered[i]) != len(addedOrdered[j]) {
			return len(addedOrdered[i]) > len(addedOrdered[j])
		}
		return addedOrdered[i] < addedOrdered[j]
	})

	merges := make(map[bpePair]int, len(raw.Model.Merges))
	for rank, m := range raw.Model.Merges {
		var s string
		if err := json.Unmarshal(m, &s); err == nil {
			a, b, ok := strings.Cut(s, " ")
			if ok {
				merges[bpePair{a, b}] = rank
			}
			continue
		}
		var pair []string
		if err := json.Unmarshal(m, &pair); err == nil && len(pair) == 2 {
			merges[bpePair{pair[0], pair[1]}] = rank
		}
	}

	return &Tokenizer{
		vocab:        vocab,
		idToToken:    idToToken,
		merges:       merges,
		addedTokens:  added,
		addedOrdered: addedOrdered,
		specialIDs:   specialIDs,
		eosID:        eosID,
		bosID:        bosID,
	}, nil
}

// EOSID returns the <|endoftext|> token ID, or -1 if absent.
func (t *Tokenizer) EOSID() int32 { return t.eosID }

// IsStopToken reports whether id is <|endoftext|> or <|im_end|>.
func (t *Tokenizer) IsStopToken(id int32) bool {
	if id == t.eosID {
		return true
	}
	if int(id) >= 0 && int(id) < len(t.idToToken) {
		tok := t.idToToken[id]
		return tok == "<|endoftext|>" || tok == "<|im_end|>"
	}
	return false
}

// Encode encodes text into token IDs using Qwen3.5 pre-tokenization and BPE.
func (t *Tokenizer) Encode(text string) []int32 {
	if text == "" {
		return nil
	}
	var ids []int32
	// Split around added/special tokens first.
	pos := 0
	for pos < len(text) {
		bestIdx := -1
		var bestTok string
		for _, tok := range t.addedOrdered {
			idx := strings.Index(text[pos:], tok)
			if idx >= 0 {
				abs := pos + idx
				if bestIdx < 0 || abs < bestIdx || (abs == bestIdx && len(tok) > len(bestTok)) {
					bestIdx = abs
					bestTok = tok
				}
			}
		}
		if bestIdx < 0 {
			ids = t.encodeSegment(ids, text[pos:])
			break
		}
		if bestIdx > pos {
			ids = t.encodeSegment(ids, text[pos:bestIdx])
		}
		ids = append(ids, t.addedTokens[bestTok])
		pos = bestIdx + len(bestTok)
	}
	return ids
}

func (t *Tokenizer) encodeSegment(dst []int32, seg string) []int32 {
	for _, piece := range qwenPreTokenize(seg) {
		dst = t.encodePiece(dst, piece)
	}
	return dst
}

func (t *Tokenizer) encodePiece(dst []int32, piece string) []int32 {
	// ByteLevel encode raw UTF-8 bytes to GPT-2 unicode characters.
	tokens := make([]string, len(piece))
	for i := 0; i < len(piece); i++ {
		tokens[i] = string(byteToRune[piece[i]])
	}
	if len(tokens) == 1 {
		if id, ok := t.vocab[tokens[0]]; ok {
			return append(dst, id)
		}
	}

	// Iteratively apply the lowest-rank BPE merge.
	for len(tokens) > 1 {
		bestRank := int(^uint(0) >> 1)
		bestIdx := -1
		for i := 0; i < len(tokens)-1; i++ {
			if r, ok := t.merges[bpePair{tokens[i], tokens[i+1]}]; ok && r < bestRank {
				bestRank = r
				bestIdx = i
			}
		}
		if bestIdx < 0 {
			break
		}
		merged := tokens[bestIdx] + tokens[bestIdx+1]
		tokens[bestIdx] = merged
		copy(tokens[bestIdx+1:], tokens[bestIdx+2:])
		tokens = tokens[:len(tokens)-1]
	}

	for _, tok := range tokens {
		if id, ok := t.vocab[tok]; ok {
			dst = append(dst, id)
		}
	}
	return dst
}

// Decode decodes token IDs back into a UTF-8 string.
func (t *Tokenizer) Decode(ids []int32) string {
	var buf []byte
	for _, id := range ids {
		if id < 0 || int(id) >= len(t.idToToken) {
			continue
		}
		tok := t.idToToken[id]
		if _, isAdded := t.addedTokens[tok]; isAdded {
			buf = append(buf, tok...)
			continue
		}
		for _, r := range tok {
			if b, ok := runeToByte[r]; ok {
				buf = append(buf, b)
			} else {
				var tmp [utf8.UTFMax]byte
				n := utf8.EncodeRune(tmp[:], r)
				buf = append(buf, tmp[:n]...)
			}
		}
	}
	return string(buf)
}

// qwenPreTokenize implements Qwen's GPT-4/tiktoken-style pre-tokenization regex:
//
//	(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
func qwenPreTokenize(s string) []string {
	var out []string
	i := 0
	for i < len(s) {
		// 1. Contractions: (?i:'s|'t|'re|'ve|'m|'ll|'d)
		if s[i] == '\'' {
			if n := matchContraction(s[i:]); n > 0 {
				out = append(out, s[i:i+n])
				i += n
				continue
			}
		}

		r, sz := utf8.DecodeRuneInString(s[i:])

		// 2. [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
		if isLetterOrMark(r) {
			j := i + sz
			for j < len(s) {
				r2, sz2 := utf8.DecodeRuneInString(s[j:])
				if !isLetterOrMark(r2) {
					break
				}
				j += sz2
			}
			out = append(out, s[i:j])
			i = j
			continue
		}
		if r != '\r' && r != '\n' && !unicode.IsNumber(r) && i+sz < len(s) {
			rNext, szNext := utf8.DecodeRuneInString(s[i+sz:])
			if isLetterOrMark(rNext) {
				j := i + sz + szNext
				for j < len(s) {
					r2, sz2 := utf8.DecodeRuneInString(s[j:])
					if !isLetterOrMark(r2) {
						break
					}
					j += sz2
				}
				out = append(out, s[i:j])
				i = j
				continue
			}
		}

		// 3. Single digit: \p{N}
		if unicode.IsNumber(r) {
			out = append(out, s[i:i+sz])
			i += sz
			continue
		}

		// 4.  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
		if r == ' ' && i+1 < len(s) {
			rNext, szNext := utf8.DecodeRuneInString(s[i+1:])
			if isPunctLike(rNext) {
				j := i + 1 + szNext
				for j < len(s) {
					r2, sz2 := utf8.DecodeRuneInString(s[j:])
					if !isPunctLike(r2) {
						break
					}
					j += sz2
				}
				for j < len(s) && (s[j] == '\r' || s[j] == '\n') {
					j++
				}
				out = append(out, s[i:j])
				i = j
				continue
			}
		}
		if isPunctLike(r) {
			j := i + sz
			for j < len(s) {
				r2, sz2 := utf8.DecodeRuneInString(s[j:])
				if !isPunctLike(r2) {
					break
				}
				j += sz2
			}
			for j < len(s) && (s[j] == '\r' || s[j] == '\n') {
				j++
			}
			out = append(out, s[i:j])
			i = j
			continue
		}

		// 5. Whitespace: \s*[\r\n]+ | \s+(?!\S) | \s+
		if unicode.IsSpace(r) {
			j := i
			lastNL := -1
			for j < len(s) {
				r2, sz2 := utf8.DecodeRuneInString(s[j:])
				if !unicode.IsSpace(r2) {
					break
				}
				if r2 == '\r' || r2 == '\n' {
					lastNL = j + sz2
				}
				j += sz2
			}
			if lastNL >= 0 {
				out = append(out, s[i:lastNL])
				i = lastNL
				continue
			}
			// No newlines in this whitespace run [i, j).
			// If followed by non-space and length > 1, \s+(?!\S) stops 1 rune before j.
			if j < len(s) {
				_, lastSz := utf8.DecodeLastRuneInString(s[i:j])
				if j-lastSz > i {
					out = append(out, s[i:j-lastSz])
					i = j - lastSz
					continue
				}
			}
			out = append(out, s[i:j])
			i = j
			continue
		}

		// Fallback single rune.
		out = append(out, s[i:i+sz])
		i += sz
	}
	return out
}

func matchContraction(s string) int {
	if len(s) < 2 || s[0] != '\'' {
		return 0
	}
	if len(s) >= 3 {
		switch strings.ToLower(s[1:3]) {
		case "re", "ve", "ll":
			return 3
		}
	}
	switch s[1] {
	case 's', 'S', 't', 'T', 'm', 'M', 'd', 'D':
		return 2
	}
	return 0
}

func isLetterOrMark(r rune) bool { return unicode.IsLetter(r) || unicode.IsMark(r) }

func isPunctLike(r rune) bool {
	return !unicode.IsSpace(r) && !unicode.IsLetter(r) && !unicode.IsMark(r) && !unicode.IsNumber(r)
}
