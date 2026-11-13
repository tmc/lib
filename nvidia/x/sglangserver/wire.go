package sglangserver

import (
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"sort"
)

// Protocol buffer wire types used by sglang.runtime.v1.
const (
	wireVarint  = 0
	wireFixed64 = 1
	wireBytes   = 2
	wireFixed32 = 5
)

var errTruncated = errors.New("truncated message")

// A field is one decoded protocol buffer field.
// For wireVarint, wireFixed32 and wireFixed64, the value is in n.
// For wireBytes, it is in b, which aliases the input.
type field struct {
	num int
	typ int
	n   uint64
	b   []byte
}

// fields calls f for each field of the encoded message b, in order.
func fields(b []byte, f func(field) error) error {
	for len(b) > 0 {
		key, k := binary.Uvarint(b)
		if k <= 0 {
			return errTruncated
		}
		b = b[k:]
		fd := field{num: int(key >> 3), typ: int(key & 7)}
		if fd.num <= 0 || key>>3 > math.MaxInt32 {
			return fmt.Errorf("invalid field number %d", key>>3)
		}
		switch fd.typ {
		case wireVarint:
			v, k := binary.Uvarint(b)
			if k <= 0 {
				return errTruncated
			}
			fd.n, b = v, b[k:]
		case wireFixed64:
			if len(b) < 8 {
				return errTruncated
			}
			fd.n, b = binary.LittleEndian.Uint64(b), b[8:]
		case wireFixed32:
			if len(b) < 4 {
				return errTruncated
			}
			fd.n, b = uint64(binary.LittleEndian.Uint32(b)), b[4:]
		case wireBytes:
			n, k := binary.Uvarint(b)
			if k <= 0 || n > uint64(len(b)-k) {
				return errTruncated
			}
			fd.b, b = b[k:k+int(n)], b[k+int(n):]
		default:
			return fmt.Errorf("field %d: unsupported wire type %d", fd.num, fd.typ)
		}
		if err := f(fd); err != nil {
			return err
		}
	}
	return nil
}

// want reports an error unless fd has wire type typ.
func (fd field) want(typ int) error {
	if fd.typ != typ {
		return fmt.Errorf("field %d: wire type %d, want %d", fd.num, fd.typ, typ)
	}
	return nil
}

func (fd field) int32() (int32, error) {
	if err := fd.want(wireVarint); err != nil {
		return 0, err
	}
	return int32(fd.n), nil // proto int32 truncates the sign-extended varint
}

func (fd field) bool() (bool, error) {
	if err := fd.want(wireVarint); err != nil {
		return false, err
	}
	return fd.n != 0, nil
}

func (fd field) float32() (float32, error) {
	if err := fd.want(wireFixed32); err != nil {
		return 0, err
	}
	return math.Float32frombits(uint32(fd.n)), nil
}

func (fd field) string() (string, error) {
	if err := fd.want(wireBytes); err != nil {
		return "", err
	}
	return string(fd.b), nil
}

// int32s appends the values of a repeated int32 field, packed or not.
func (fd field) int32s(dst []int32) ([]int32, error) {
	switch fd.typ {
	case wireVarint:
		return append(dst, int32(fd.n)), nil
	case wireBytes:
		b := fd.b
		for len(b) > 0 {
			v, k := binary.Uvarint(b)
			if k <= 0 {
				return dst, errTruncated
			}
			dst, b = append(dst, int32(v)), b[k:]
		}
		return dst, nil
	}
	return dst, fmt.Errorf("field %d: wire type %d for repeated int32", fd.num, fd.typ)
}

// mapEntry decodes a map<string, string> entry.
func (fd field) mapEntry() (key, value string, err error) {
	if err := fd.want(wireBytes); err != nil {
		return "", "", err
	}
	err = fields(fd.b, func(e field) error {
		var err error
		switch e.num {
		case 1:
			key, err = e.string()
		case 2:
			value, err = e.string()
		}
		return err
	})
	return key, value, err
}

// An encoder appends protocol buffer fields to buf.
// It writes fields in the order its methods are called,
// so callers call them in field-number order, as protoc does.
type encoder struct {
	buf []byte
}

func (e *encoder) key(num, typ int) {
	e.buf = binary.AppendUvarint(e.buf, uint64(num)<<3|uint64(typ))
}

// varint writes a varint field, omitting it when v is zero (proto3 implicit presence).
func (e *encoder) varint(num int, v uint64) {
	if v != 0 {
		e.key(num, wireVarint)
		e.buf = binary.AppendUvarint(e.buf, v)
	}
}

// int32 writes an int32 field. Negative values are sign-extended to 64 bits.
func (e *encoder) int32(num int, v int32) {
	e.varint(num, uint64(int64(v)))
}

// optInt32 writes an int32 field with explicit presence, even when zero.
func (e *encoder) optInt32(num int, v int32) {
	e.key(num, wireVarint)
	e.buf = binary.AppendUvarint(e.buf, uint64(int64(v)))
}

func (e *encoder) bool(num int, v bool) {
	if v {
		e.varint(num, 1)
	}
}

func (e *encoder) bytes(num int, b []byte) {
	e.key(num, wireBytes)
	e.buf = binary.AppendUvarint(e.buf, uint64(len(b)))
	e.buf = append(e.buf, b...)
}

// string writes a string field, omitting it when empty.
func (e *encoder) string(num int, s string) {
	if s != "" {
		e.optString(num, s)
	}
}

// optString writes a string field with explicit presence, even when empty.
func (e *encoder) optString(num int, s string) {
	e.key(num, wireBytes)
	e.buf = binary.AppendUvarint(e.buf, uint64(len(s)))
	e.buf = append(e.buf, s...)
}

// int32s writes a packed repeated int32 field, omitting it when empty.
func (e *encoder) int32s(num int, v []int32) {
	if len(v) == 0 {
		return
	}
	var p []byte
	for _, x := range v {
		p = binary.AppendUvarint(p, uint64(int64(x)))
	}
	e.bytes(num, p)
}

// stringMap writes a map<string, string> field with keys in sorted order,
// matching protoc --deterministic_output.
func (e *encoder) stringMap(num int, m map[string]string) {
	keys := make([]string, 0, len(m))
	for k := range m {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	for _, k := range keys {
		var entry encoder // protoc writes both entry fields, even when empty
		entry.optString(1, k)
		entry.optString(2, m[k])
		e.bytes(num, entry.buf)
	}
}
