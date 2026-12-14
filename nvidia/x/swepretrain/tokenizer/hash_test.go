// Copyright 2026 The Authors. All rights reserved.

package tokenizer

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
)

func sha256Int32(ids []int32) string {
	h := sha256.New()
	var buf [4]byte
	for _, id := range ids {
		binary.LittleEndian.PutUint32(buf[:], uint32(id))
		h.Write(buf[:])
	}
	return hex.EncodeToString(h.Sum(nil))
}

func sha256Offsets(offs []Offset) string {
	h := sha256.New()
	var buf [16]byte
	for _, o := range offs {
		binary.LittleEndian.PutUint64(buf[0:8], uint64(o.Start))
		binary.LittleEndian.PutUint64(buf[8:16], uint64(o.End))
		h.Write(buf[:])
	}
	return hex.EncodeToString(h.Sum(nil))
}
