// Copyright 2026 The Authors. All rights reserved.
// Ported from wenhaochai/swe-pretrain (MIT License, commit 5e2639e).

package data

import (
	"encoding/binary"
	"fmt"
	"os"
	"path/filepath"
)

// Standard SWE-PreTrain Llama-3/Marin BOS and EOS token IDs.
const (
	BOSID int32 = 128000
	EOSID int32 = 128001
)

// Tokens provides random-access reads over a packed uint32 little-endian
// tokens.bin file without loading the entire file into memory.
type Tokens struct {
	f *os.File
	n int64
}

// OpenTokens opens a tokens.bin file (packed uint32 little-endian token IDs).
func OpenTokens(path string) (*Tokens, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, fmt.Errorf("data: open %s: %w", path, err)
	}
	st, err := f.Stat()
	if err != nil {
		f.Close()
		return nil, fmt.Errorf("data: stat %s: %w", path, err)
	}
	if st.Size()%4 != 0 {
		f.Close()
		return nil, fmt.Errorf("data: %s size %d is not a multiple of 4", path, st.Size())
	}
	return &Tokens{f: f, n: st.Size() / 4}, nil
}

// Close closes the underlying file.
func (t *Tokens) Close() error {
	if t == nil || t.f == nil {
		return nil
	}
	return t.f.Close()
}

// Len returns the total number of uint32 tokens in the file.
func (t *Tokens) Len() int64 {
	return t.n
}

// ReadSlice reads dstLen tokens starting at token index start into dst.
func (t *Tokens) ReadSlice(start int64, dst []int32) error {
	if start < 0 || start+int64(len(dst)) > t.n {
		return fmt.Errorf("data: slice [%d:%d] out of range [0:%d]", start, start+int64(len(dst)), t.n)
	}
	if len(dst) == 0 {
		return nil
	}
	buf := make([]byte, len(dst)*4)
	if _, err := t.f.ReadAt(buf, start*4); err != nil {
		return fmt.Errorf("data: readAt %d: %w", start*4, err)
	}
	for i := range dst {
		dst[i] = int32(binary.LittleEndian.Uint32(buf[i*4 : i*4+4]))
	}
	return nil
}

// LoadSplit opens <splitDir>/tokens.bin and <splitDir>/offsets.npy, verifying
// that the first min(N, 64) sessions start with BOSID and end with EOSID
// (matching baselines/qwen3_130m/train.py:load_tokens).
func LoadSplit(splitDir string) (*Tokens, [][2]int64, error) {
	return LoadSplitWithBounds(splitDir, BOSID, EOSID)
}

// LoadSplitWithBounds opens <splitDir>/tokens.bin and <splitDir>/offsets.npy,
// verifying that the first min(N, 64) sessions start with bosID and end with
// eosID. Use this for custom-vocab splits (e.g. 32K domain BPE where bosID=0,
// eosID=1).
func LoadSplitWithBounds(splitDir string, bosID, eosID int32) (*Tokens, [][2]int64, error) {
	toks, err := OpenTokens(filepath.Join(splitDir, "tokens.bin"))
	if err != nil {
		return nil, nil, err
	}
	offs, err := LoadOffsets(filepath.Join(splitDir, "offsets.npy"))
	if err != nil {
		toks.Close()
		return nil, nil, err
	}
	k := len(offs)
	if k > 64 {
		k = 64
	}
	var one [1]int32
	for i := 0; i < k; i++ {
		s, e := offs[i][0], offs[i][1]
		if e <= s || s < 0 || e > toks.Len() {
			toks.Close()
			return nil, nil, fmt.Errorf("data: invalid session %d offset [%d, %d)", i, s, e)
		}
		if err := toks.ReadSlice(s, one[:]); err != nil {
			toks.Close()
			return nil, nil, err
		}
		if one[0] != bosID {
			toks.Close()
			return nil, nil, fmt.Errorf("data: session %d starts with %d, want BOS %d", i, one[0], bosID)
		}
		if err := toks.ReadSlice(e-1, one[:]); err != nil {
			toks.Close()
			return nil, nil, err
		}
		if one[0] != eosID {
			toks.Close()
			return nil, nil, fmt.Errorf("data: session %d ends with %d, want EOS %d", i, one[0], eosID)
		}
	}
	return toks, offs, nil
}
