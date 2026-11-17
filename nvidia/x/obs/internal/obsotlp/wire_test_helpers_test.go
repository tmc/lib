package obsotlp

import (
	"encoding/binary"
	"errors"
	"fmt"
	"math"

	"github.com/tmc/lib/nvidia/x/host/otlp"
)

const (
	fieldResourceSpans = 1 // ExportTraceServiceRequest
	fieldRSResource    = 1 // ResourceSpans
	fieldRSScope       = 2
	fieldResourceAttrs = 1 // Resource
	fieldSSScope       = 1 // ScopeSpans
	fieldSSSpans       = 2
	fieldScopeName     = 1 // InstrumentationScope

	fieldSpanTraceID  = 1 // Span
	fieldSpanSpanID   = 2
	fieldSpanParentID = 4
	fieldSpanName     = 5
	fieldSpanKind     = 6
	fieldSpanStart    = 7
	fieldSpanEnd      = 8
	fieldSpanAttrs    = 9
	fieldSpanEvents   = 11
	fieldSpanLinks    = 13
	fieldSpanStatus   = 15

	fieldEventTime  = 1 // Span.Event
	fieldEventName  = 2
	fieldEventAttrs = 3

	fieldStatusMessage = 2 // Status
	fieldStatusCode    = 3

	fieldKVKey   = 1 // KeyValue
	fieldKVValue = 2

	fieldAnyString = 1 // AnyValue
	fieldAnyBool   = 2
	fieldAnyInt    = 3
	fieldAnyDouble = 4

	spanKindInternal = 1
)

func walkProto(b []byte, fn func(field int, v uint64, data []byte) error) error {
	for len(b) > 0 {
		tag, n := binary.Uvarint(b)
		if n <= 0 {
			return errors.New("bad tag")
		}
		b = b[n:]
		field, wire := int(tag>>3), int(tag&7)
		switch wire {
		case 0:
			v, n := binary.Uvarint(b)
			if n <= 0 {
				return errors.New("bad varint")
			}
			b = b[n:]
			if err := fn(field, v, nil); err != nil {
				return err
			}
		case 1:
			if len(b) < 8 {
				return errors.New("short fixed64")
			}
			v := binary.LittleEndian.Uint64(b[:8])
			b = b[8:]
			if err := fn(field, v, nil); err != nil {
				return err
			}
		case 2:
			l, n := binary.Uvarint(b)
			if n <= 0 || uint64(len(b)-n) < l {
				return errors.New("bad length")
			}
			data := b[n : n+int(l)]
			b = b[n+int(l):]
			if err := fn(field, 0, data); err != nil {
				return err
			}
		case 5:
			if len(b) < 4 {
				return errors.New("short fixed32")
			}
			b = b[4:]
		default:
			return fmt.Errorf("wire type %d", wire)
		}
	}
	return nil
}

type encoder struct{ buf []byte }

func (e *encoder) tag(field, wire int) { e.uvarint(uint64(field)<<3 | uint64(wire)) }

func (e *encoder) uvarint(v uint64) { e.buf = binary.AppendUvarint(e.buf, v) }

func (e *encoder) varint(field int, v uint64) {
	e.tag(field, 0)
	e.uvarint(v)
}

func (e *encoder) fixed64(field int, v uint64) {
	e.tag(field, 1)
	e.buf = binary.LittleEndian.AppendUint64(e.buf, v)
}

func (e *encoder) double(field int, v float64) { e.fixed64(field, math.Float64bits(v)) }

func (e *encoder) string(field int, s string) {
	e.tag(field, 2)
	e.uvarint(uint64(len(s)))
	e.buf = append(e.buf, s...)
}

func (e *encoder) bytes(field int, b []byte) {
	e.tag(field, 2)
	e.uvarint(uint64(len(b)))
	e.buf = append(e.buf, b...)
}

func (e *encoder) message(field int, fn func(*encoder)) {
	e.tag(field, 2)
	start := len(e.buf)
	fn(e)
	size := len(e.buf) - start
	var lenBuf [binary.MaxVarintLen64]byte
	n := binary.PutUvarint(lenBuf[:], uint64(size))
	e.buf = append(e.buf, lenBuf[:n]...)
	copy(e.buf[start+n:], e.buf[start:start+size])
	copy(e.buf[start:], lenBuf[:n])
}

func encodeSpan(e *encoder, s *Span) error {
	wire, err := otlp.MarshalTraces([]Span{*s}, nil)
	if err != nil {
		return err
	}
	var got []byte
	err = walkProto(wire, func(f int, _ uint64, rs []byte) error {
		if f != fieldResourceSpans {
			return nil
		}
		return walkProto(rs, func(f int, _ uint64, scope []byte) error {
			if f != fieldRSScope {
				return nil
			}
			return walkProto(scope, func(f int, _ uint64, span []byte) error {
				if f == fieldSSSpans && got == nil {
					got = append([]byte(nil), span...)
				}
				return nil
			})
		})
	})
	if err != nil {
		return err
	}
	if got == nil {
		return errors.New("missing encoded span")
	}
	e.buf = append(e.buf, got...)
	return nil
}
