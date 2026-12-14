// Copyright 2026 The Authors. All rights reserved.

package tokenizer

import (
	"encoding/json"
	"fmt"
	"os"
	"strings"
	"sync"
	"unicode/utf8"
)

// Offset is a half-open [Start, End) character (Unicode code point / rune)
// range within the input string, matching HuggingFace tokenizers' enc.offsets.
type Offset struct {
	Start int
	End   int
}

type mergePair struct {
	a, b int32
}

type mergeVal struct {
	rank int32
	id   int32
}

type specialNode struct {
	children map[byte]*specialNode
	id       int32
	hasID    bool
}

// Tokenizer is a ByteLevel BPE tokenizer loaded from a HuggingFace
// tokenizer.json file. It is safe for concurrent use by multiple goroutines.
type Tokenizer struct {
	vocab        map[string]int32
	idToToken    []string
	idToBytes    [][]byte // decoded raw bytes for regular tokens; UTF-8 bytes for special tokens
	byteToID     [256]int32
	merges       map[mergePair]mergeVal
	ignoreMerges bool
	useLlama3    bool

	specialRoot  *specialNode
	specialStart [256]bool

	cacheMu sync.RWMutex
	cache   map[string][]int32
}

// Load reads and parses a HuggingFace tokenizer.json file.
func Load(path string) (*Tokenizer, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("tokenizer: read %s: %w", path, err)
	}
	return Parse(data)
}

type rawTokenizerJSON struct {
	AddedTokens []struct {
		ID      int32  `json:"id"`
		Content string `json:"content"`
		Special bool   `json:"special"`
	} `json:"added_tokens"`
	PreTokenizer json.RawMessage `json:"pre_tokenizer"`
	Model        struct {
		Type         string            `json:"type"`
		IgnoreMerges bool              `json:"ignore_merges"`
		Vocab        map[string]int32  `json:"vocab"`
		Merges       []json.RawMessage `json:"merges"`
	} `json:"model"`
}

// byteLevelTables returns the standard GPT-2 / Llama-3 byte <-> rune tables.
func byteLevelTables() (b2r [256]rune, r2b map[rune]byte) {
	r2b = make(map[rune]byte, 256)
	used := [256]bool{}
	for b := 33; b <= 126; b++ {
		b2r[b] = rune(b)
		r2b[rune(b)] = byte(b)
		used[b] = true
	}
	for b := 161; b <= 172; b++ {
		b2r[b] = rune(b)
		r2b[rune(b)] = byte(b)
		used[b] = true
	}
	for b := 174; b <= 255; b++ {
		b2r[b] = rune(b)
		r2b[rune(b)] = byte(b)
		used[b] = true
	}
	next := rune(256)
	for b := 0; b < 256; b++ {
		if !used[b] {
			b2r[b] = next
			r2b[next] = byte(b)
			next++
		}
	}
	return b2r, r2b
}

var (
	blByteToRune, blRuneToByte = byteLevelTables()
)

func encodeByteLevel(s string) string {
	var b strings.Builder
	b.Grow(len(s) * 2)
	for i := 0; i < len(s); i++ {
		b.WriteRune(blByteToRune[s[i]])
	}
	return b.String()
}

func decodeByteLevel(tok string) ([]byte, bool) {
	out := make([]byte, 0, len(tok))
	for _, r := range tok {
		b, ok := blRuneToByte[r]
		if !ok {
			return nil, false
		}
		out = append(out, b)
	}
	return out, true
}

// Parse constructs a [Tokenizer] from raw tokenizer.json bytes.
func Parse(data []byte) (*Tokenizer, error) {
	var raw rawTokenizerJSON
	if err := json.Unmarshal(data, &raw); err != nil {
		return nil, fmt.Errorf("tokenizer: parse json: %w", err)
	}
	if raw.Model.Type != "" && raw.Model.Type != "BPE" {
		return nil, fmt.Errorf("tokenizer: unsupported model type %q", raw.Model.Type)
	}

	maxID := int32(-1)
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
	if maxID < 0 {
		return nil, fmt.Errorf("tokenizer: empty vocab")
	}

	t := &Tokenizer{
		vocab:        make(map[string]int32, len(raw.Model.Vocab)+len(raw.AddedTokens)),
		idToToken:    make([]string, maxID+1),
		idToBytes:    make([][]byte, maxID+1),
		merges:       make(map[mergePair]mergeVal, len(raw.Model.Merges)),
		ignoreMerges: raw.Model.IgnoreMerges,
		useLlama3:    strings.Contains(string(raw.PreTokenizer), `(?i:'s|'t|'re|'ve|'m|'ll|'d)`),
		specialRoot:  &specialNode{},
		cache:        make(map[string][]int32, 16384),
	}

	for tok, id := range raw.Model.Vocab {
		if id < 0 {
			return nil, fmt.Errorf("tokenizer: negative vocab id %d for %q", id, tok)
		}
		t.vocab[tok] = id
		t.idToToken[id] = tok
		if dec, ok := decodeByteLevel(tok); ok {
			t.idToBytes[id] = dec
		} else {
			t.idToBytes[id] = []byte(tok)
		}
	}

	for b := 0; b < 256; b++ {
		s := string(blByteToRune[b])
		id, ok := t.vocab[s]
		if !ok {
			return nil, fmt.Errorf("tokenizer: missing byte-level token for byte 0x%02x (%q)", b, s)
		}
		t.byteToID[b] = id
	}

	for rank, rm := range raw.Model.Merges {
		var a, b string
		if len(rm) > 0 && rm[0] == '[' {
			var pair []string
			if err := json.Unmarshal(rm, &pair); err != nil || len(pair) != 2 {
				return nil, fmt.Errorf("tokenizer: invalid merge pair at %d", rank)
			}
			a, b = pair[0], pair[1]
		} else {
			var line string
			if err := json.Unmarshal(rm, &line); err != nil {
				return nil, fmt.Errorf("tokenizer: invalid merge string at %d", rank)
			}
			sp := strings.IndexByte(line, ' ')
			if sp <= 0 || sp >= len(line)-1 {
				return nil, fmt.Errorf("tokenizer: invalid merge string %q at %d", line, rank)
			}
			a, b = line[:sp], line[sp+1:]
		}
		idA, okA := t.vocab[a]
		idB, okB := t.vocab[b]
		idAB, okAB := t.vocab[a+b]
		if !okA || !okB || !okAB {
			continue
		}
		p := mergePair{a: idA, b: idB}
		if _, exists := t.merges[p]; !exists {
			t.merges[p] = mergeVal{rank: int32(rank), id: idAB}
		}
	}

	for _, at := range raw.AddedTokens {
		if at.Content == "" {
			continue
		}
		t.vocab[at.Content] = at.ID
		t.idToToken[at.ID] = at.Content
		t.idToBytes[at.ID] = []byte(at.Content)
		t.addSpecial(at.Content, at.ID)
	}

	return t, nil
}

func (t *Tokenizer) addSpecial(s string, id int32) {
	t.specialStart[s[0]] = true
	cur := t.specialRoot
	for i := 0; i < len(s); i++ {
		c := s[i]
		if cur.children == nil {
			cur.children = make(map[byte]*specialNode)
		}
		nxt := cur.children[c]
		if nxt == nil {
			nxt = &specialNode{}
			cur.children[c] = nxt
		}
		cur = nxt
	}
	cur.id = id
	cur.hasID = true
}

func (t *Tokenizer) matchSpecial(s string) (id int32, length int, ok bool) {
	if len(s) == 0 || !t.specialStart[s[0]] {
		return 0, 0, false
	}
	cur := t.specialRoot
	for i := 0; i < len(s); i++ {
		if cur.children == nil {
			break
		}
		nxt := cur.children[s[i]]
		if nxt == nil {
			break
		}
		cur = nxt
		if cur.hasID {
			id = cur.id
			length = i + 1
			ok = true
		}
	}
	return id, length, ok
}

// VocabSize returns the total number of token IDs (base vocab + added tokens).
func (t *Tokenizer) VocabSize() int {
	return len(t.idToToken)
}

// TokenToID looks up the token ID for tok.
func (t *Tokenizer) TokenToID(tok string) (int32, bool) {
	id, ok := t.vocab[tok]
	return id, ok
}

// IDToToken returns the raw vocabulary string for id.
func (t *Tokenizer) IDToToken(id int32) (string, bool) {
	if id < 0 || int(id) >= len(t.idToToken) {
		return "", false
	}
	return t.idToToken[id], true
}

// Encode tokenizes text with add_special_tokens=False semantics (matching
// HuggingFace tok.encode(text, add_special_tokens=False).ids).
func (t *Tokenizer) Encode(text string) []int32 {
	ids, _ := t.encode(text, false)
	return ids
}

// EncodeWithOffsets tokenizes text and returns both token IDs and character
// (rune) offsets matching HuggingFace tok.encode(text, add_special_tokens=False).
func (t *Tokenizer) EncodeWithOffsets(text string) ([]int32, []Offset) {
	return t.encode(text, true)
}

// TokenOffsets returns the character [Offset] for each token of text.
func (t *Tokenizer) TokenOffsets(text string) []Offset {
	_, off := t.encode(text, true)
	return off
}

// Decode converts token IDs back into a UTF-8 string with
// skip_special_tokens=False semantics.
func (t *Tokenizer) Decode(ids []int32) string {
	total := 0
	for _, id := range ids {
		if id >= 0 && int(id) < len(t.idToBytes) {
			total += len(t.idToBytes[id])
		}
	}
	buf := make([]byte, 0, total)
	for _, id := range ids {
		if id >= 0 && int(id) < len(t.idToBytes) {
			buf = append(buf, t.idToBytes[id]...)
		}
	}
	return string(buf)
}

func (t *Tokenizer) encode(text string, wantOffsets bool) ([]int32, []Offset) {
	if len(text) == 0 {
		return nil, nil
	}
	ids := make([]int32, 0, len(text)/3+16)
	var offsets []Offset
	if wantOffsets {
		offsets = make([]Offset, 0, cap(ids))
	}

	runePos := 0
	segStart := 0
	i := 0
	for i < len(text) {
		if t.specialStart[text[i]] {
			if sid, slen, ok := t.matchSpecial(text[i:]); ok {
				if i > segStart {
					ids, offsets, runePos = t.encodeSegment(text[segStart:i], runePos, wantOffsets, ids, offsets)
				}
				sRunes := utf8.RuneCountInString(text[i : i+slen])
				ids = append(ids, sid)
				if wantOffsets {
					offsets = append(offsets, Offset{Start: runePos, End: runePos + sRunes})
				}
				runePos += sRunes
				i += slen
				segStart = i
				continue
			}
		}
		i++
	}
	if segStart < len(text) {
		ids, offsets, _ = t.encodeSegment(text[segStart:], runePos, wantOffsets, ids, offsets)
	}
	return ids, offsets
}

func (t *Tokenizer) encodeSegment(seg string, runePos int, wantOffsets bool, ids []int32, offsets []Offset) ([]int32, []Offset, int) {
	if !t.useLlama3 {
		// ByteLevel with use_regex=false: treat the whole segment as one chunk.
		return t.encodeChunk(seg, runePos, wantOffsets, ids, offsets)
	}
	pos := 0
	for pos < len(seg) {
		clen := nextLlama3Token(seg[pos:])
		if clen <= 0 {
			_, clen = utf8.DecodeRuneInString(seg[pos:])
		}
		chunk := seg[pos : pos+clen]
		ids, offsets, runePos = t.encodeChunk(chunk, runePos, wantOffsets, ids, offsets)
		pos += clen
	}
	return ids, offsets, runePos
}

func (t *Tokenizer) encodeChunk(chunk string, runePos int, wantOffsets bool, ids []int32, offsets []Offset) ([]int32, []Offset, int) {
	toks := t.bpeEncode(chunk)
	ids = append(ids, toks...)
	if !wantOffsets {
		return ids, offsets, runePos
	}

	// Map each byte in chunk to its rune index relative to runePos.
	// Fast path: pure ASCII chunk (common for code).
	chunkRunes := utf8.RuneCountInString(chunk)
	if chunkRunes == len(chunk) {
		bOff := 0
		for _, id := range toks {
			blen := len(t.idToBytes[id])
			offsets = append(offsets, Offset{
				Start: runePos + bOff,
				End:   runePos + bOff + blen,
			})
			bOff += blen
		}
		return ids, offsets, runePos + chunkRunes
	}

	// General UTF-8 path: byteToRune[b] is the rune index containing byte b.
	b2r := make([]int, len(chunk))
	ri := 0
	for bi := 0; bi < len(chunk); {
		_, sz := utf8.DecodeRuneInString(chunk[bi:])
		for k := 0; k < sz && bi+k < len(chunk); k++ {
			b2r[bi+k] = ri
		}
		bi += sz
		ri++
	}
	bOff := 0
	for _, id := range toks {
		blen := len(t.idToBytes[id])
		if blen == 0 {
			r := runePos
			if bOff < len(b2r) {
				r += b2r[bOff]
			} else {
				r += chunkRunes
			}
			offsets = append(offsets, Offset{Start: r, End: r})
			continue
		}
		startR := runePos + b2r[bOff]
		endIdx := bOff + blen - 1
		if endIdx >= len(b2r) {
			endIdx = len(b2r) - 1
		}
		endR := runePos + b2r[endIdx] + 1
		offsets = append(offsets, Offset{Start: startR, End: endR})
		bOff += blen
	}
	return ids, offsets, runePos + chunkRunes
}

func (t *Tokenizer) bpeEncode(chunk string) []int32 {
	if len(chunk) == 0 {
		return nil
	}
	if len(chunk) == 1 {
		return []int32{t.byteToID[chunk[0]]}
	}

	t.cacheMu.RLock()
	if cached, ok := t.cache[chunk]; ok {
		t.cacheMu.RUnlock()
		return cached
	}
	t.cacheMu.RUnlock()

	if t.ignoreMerges {
		bl := encodeByteLevel(chunk)
		if id, ok := t.vocab[bl]; ok {
			res := []int32{id}
			t.putCache(chunk, res)
			return res
		}
	}

	work := make([]int32, len(chunk))
	for i := 0; i < len(chunk); i++ {
		work[i] = t.byteToID[chunk[i]]
	}

	for len(work) > 1 {
		bestRank := int32(1<<31 - 1)
		bestIdx := -1
		var bestID int32
		for i := 0; i < len(work)-1; i++ {
			if mv, ok := t.merges[mergePair{work[i], work[i+1]}]; ok && mv.rank < bestRank {
				bestRank = mv.rank
				bestIdx = i
				bestID = mv.id
			}
		}
		if bestIdx < 0 {
			break
		}
		a, b := work[bestIdx], work[bestIdx+1]
		dst := 0
		for i := 0; i < len(work); {
			if i < len(work)-1 && work[i] == a && work[i+1] == b {
				work[dst] = bestID
				dst++
				i += 2
			} else {
				work[dst] = work[i]
				dst++
				i++
			}
		}
		work = work[:dst]
	}

	res := make([]int32, len(work))
	copy(res, work)
	if len(chunk) <= 128 {
		t.putCache(chunk, res)
	}
	return res
}

func (t *Tokenizer) putCache(chunk string, res []int32) {
	t.cacheMu.Lock()
	if len(t.cache) < 262144 {
		t.cache[chunk] = res
	}
	t.cacheMu.Unlock()
}
