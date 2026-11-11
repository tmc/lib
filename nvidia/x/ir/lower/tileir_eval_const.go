package lower

import (
	"encoding/binary"
	"encoding/hex"
	"errors"
	"fmt"
	"strings"

	"github.com/tmc/lib/nvidia/x/isa/tileir"
)

// constSteps returns the operations that make a value from nothing.
func constSteps() []stepOp {
	return []stepOp{
		{name: "constant", step: func(c *call) ([]*tileValue, error) { return one(constant(c.op, c.rt)) }},
		{name: "get_tile_block_id", step: blockID, result: anyResults},
	}
}

func blockID(c *call) ([]*tileValue, error) {
	var out []*tileValue
	for i, t := range c.types {
		tt, err := tileOf(t)
		if err != nil {
			return nil, err
		}
		v := newValue(tt)
		v.i[0] = int64(c.block[i])
		out = append(out, v)
	}
	return out, nil
}

// constant decodes the dense payload that the bytecode decoder prints:
// value = dense<"0x...">, either one element (a splat) or every element.
func constant(op *tileir.Operation, t *tileir.TileType) (*tileValue, error) {
	text := tileAttr(op, "value")
	if !strings.HasPrefix(text, `dense<"0x`) || !strings.HasSuffix(text, `">`) {
		return nil, fmt.Errorf("constant payload %q is not dense hexadecimal", text)
	}
	raw, err := hex.DecodeString(text[len(`dense<"0x`) : len(text)-2])
	if err != nil {
		return nil, fmt.Errorf("constant payload: %v", err)
	}
	v := newValue(t)
	n := elements(t)
	k := t.ElementType.Kind()
	if k == tileir.KindInt1 {
		for i := range n {
			switch {
			case len(raw) == 1 && (raw[0] == 0 || raw[0] == 0xff):
				v.i[i] = int64(raw[0] & 1)
			case i/8 < len(raw):
				v.i[i] = int64(raw[i/8] >> (i % 8) & 1)
			default:
				return nil, errors.New("short i1 constant")
			}
		}
		return v, nil
	}
	width := int(elemBits(k)) / 8
	if width == 0 {
		return nil, fmt.Errorf("constant element type %v", t.ElementType)
	}
	if len(raw) != width && len(raw) != n*width {
		return nil, errors.New("constant payload length disagrees with its type")
	}
	for i := range n {
		b := raw
		if len(raw) != width {
			b = raw[i*width:]
		}
		var bits [8]byte
		copy(bits[:], b[:width])
		v.setBits(i, binary.LittleEndian.Uint64(bits[:]))
	}
	return v, nil
}
