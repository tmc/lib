package otlpsendcmd

import (
	"bytes"
	"encoding/binary"
)

// protoText returns the length-delimited fields of the protobuf message b,
// at every depth, one per line. Scanning the fields apart keeps a tag byte
// next to a value, such as the 'J' that starts the next attribute, from
// hiding the value from a detector that wants a word boundary. A field
// that parses as a message is both listed and descended into. If b is not
// a well-formed message, protoText returns b.
func protoText(b []byte) []byte {
	var fields [][]byte
	if !protoFields(b, &fields, 0) {
		return b
	}
	return bytes.Join(fields, []byte{'\n'})
}

// protoFields appends the length-delimited fields of b to fields and
// reports whether b is a well-formed message.
func protoFields(b []byte, fields *[][]byte, depth int) bool {
	if depth > 64 {
		return false
	}
	for len(b) > 0 {
		key, n := binary.Uvarint(b)
		if n <= 0 || key>>3 == 0 {
			return false
		}
		b = b[n:]
		switch key & 7 {
		case 0:
			if _, n = binary.Uvarint(b); n <= 0 {
				return false
			}
			b = b[n:]
		case 1:
			if len(b) < 8 {
				return false
			}
			b = b[8:]
		case 5:
			if len(b) < 4 {
				return false
			}
			b = b[4:]
		case 2:
			l, n := binary.Uvarint(b)
			if n <= 0 || l > uint64(len(b)-n) {
				return false
			}
			v := b[n : n+int(l)]
			b = b[n+int(l):]
			*fields = append(*fields, v)
			var sub [][]byte
			if len(v) > 0 && protoFields(v, &sub, depth+1) {
				*fields = append(*fields, sub...)
			}
		default:
			return false
		}
	}
	return true
}
