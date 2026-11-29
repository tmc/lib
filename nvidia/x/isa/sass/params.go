package sass

import (
	"encoding/binary"
	"fmt"
	"slices"
)

// A Param is one kernel parameter as the cubin records it.
type Param struct {
	Ordinal int // position in the kernel's signature
	Offset  int // byte offset in the parameter block
	Size    int // bytes
}

// A ParamLayout is where a kernel's parameters sit in constant bank 0.
// Parameter p is read from c[0x0][Base+p.Offset].
type ParamLayout struct {
	Base   int     // bank offset of the parameter block
	Size   int     // bytes in the parameter block
	Params []Param // in ordinal order
}

// Param returns the parameter whose bytes include block offset off.
func (l ParamLayout) Param(off int) (Param, bool) {
	for _, p := range l.Params {
		if p.Offset <= off && off < p.Offset+p.Size {
			return p, true
		}
	}
	return Param{}, false
}

// word returns what the 32-bit word at block offset off holds: the lower or
// upper half of an 8-byte parameter, or nothing a pointer can come from. A
// layout with no Params treats every word in the block as a lower half.
func (l ParamLayout) word(off int) origin {
	if off < 0 {
		return noParam
	}
	if len(l.Params) == 0 {
		return origin{param: off}
	}
	p, ok := l.Param(off)
	if !ok || p.Size != 8 {
		return noParam
	}
	return origin{param: p.Offset, hi: off-p.Offset == 4}
}

// EIATTR attribute codes in a .nv.info.<kernel> section.
const (
	eiattrParamCBank   = 0x0a // [symbol u32][offset u16][size u16]
	eiattrKParamInfo   = 0x17 // [index u32][ordinal u16][offset u16][flags u32]
	eiattrKParamInfoV2 = 0x45 // [index u32][ordinal u16][offset u16][size u16][pointee metadata u16]
)

// ParamLayout reads the parameter layout of kernel from its .nv.info
// section: the block's place in the bank from EIATTR_PARAM_CBANK, and each
// parameter from EIATTR_KPARAM_INFO or EIATTR_KPARAM_INFO_V2. A kernel
// with no parameters has a layout with none.
func (im *CubinImage) ParamLayout(kernel string) (ParamLayout, error) {
	sec := im.file.Section(".nv.info." + kernel)
	if sec == nil {
		return ParamLayout{}, fmt.Errorf("param layout: no .nv.info.%s section", kernel)
	}
	data, err := sec.Data()
	if err != nil {
		return ParamLayout{}, fmt.Errorf("param layout: %w", err)
	}
	return parseParamLayout(kernel, data)
}

func parseParamLayout(kernel string, data []byte) (ParamLayout, error) {
	var l ParamLayout
	banks := 0
	v2 := false
	for len(data) >= 4 {
		format, attr := data[0], data[1]
		if attr == eiattrKParamInfoV2 && format != 0x04 {
			return ParamLayout{}, fmt.Errorf("param layout: %s: EIATTR_KPARAM_INFO_V2 has format %#x, want %#x", kernel, format, 0x04)
		}
		var payload []byte
		switch format {
		case 0x01, 0x02, 0x03: // no value, a byte or a half word, in two bytes
			data = data[4:]
			continue
		case 0x04: // sized
			n := int(binary.LittleEndian.Uint16(data[2:]))
			if len(data) < 4+n {
				return ParamLayout{}, fmt.Errorf("param layout: %s: attribute %#x overruns its section", kernel, attr)
			}
			payload, data = data[4:4+n], data[4+n:]
		default:
			return ParamLayout{}, fmt.Errorf("param layout: %s: unknown attribute format %#x", kernel, format)
		}
		switch attr {
		case eiattrParamCBank:
			if len(payload) != 8 {
				return ParamLayout{}, fmt.Errorf("param layout: %s: EIATTR_PARAM_CBANK has %d bytes, want 8", kernel, len(payload))
			}
			l.Base = int(binary.LittleEndian.Uint16(payload[4:]))
			l.Size = int(binary.LittleEndian.Uint16(payload[6:]))
			banks++
		case eiattrKParamInfo, eiattrKParamInfoV2:
			paramV2 := attr == eiattrKParamInfoV2
			v2 = v2 || paramV2
			if len(payload) != 12 {
				name := "EIATTR_KPARAM_INFO"
				if paramV2 {
					name = "EIATTR_KPARAM_INFO_V2"
				}
				return ParamLayout{}, fmt.Errorf("param layout: %s: %s has %d bytes, want 12", kernel, name, len(payload))
			}
			sz := int(binary.LittleEndian.Uint32(payload[8:]) >> 18)
			if paramV2 {
				// The final two bytes describe the pointee, separate from
				// the size of the parameter itself.
				sz = int(binary.LittleEndian.Uint16(payload[8:]))
			}
			l.Params = append(l.Params, Param{
				Ordinal: int(binary.LittleEndian.Uint16(payload[4:])),
				Offset:  int(binary.LittleEndian.Uint16(payload[6:])),
				Size:    sz,
			})
		}
	}
	if len(data) >= 2 && data[1] == eiattrKParamInfoV2 {
		return ParamLayout{}, fmt.Errorf("param layout: %s: truncated EIATTR_KPARAM_INFO_V2 header", kernel)
	}
	if len(l.Params) > 0 && banks == 0 {
		return ParamLayout{}, fmt.Errorf("param layout: %s: parameters but no EIATTR_PARAM_CBANK", kernel)
	}
	slices.SortFunc(l.Params, func(a, b Param) int { return a.Ordinal - b.Ordinal })
	for i, p := range l.Params {
		if p.Ordinal != i || p.Size <= 0 || p.Offset+p.Size > l.Size {
			return ParamLayout{}, fmt.Errorf("param layout: %s: parameter %d at %d+%d does not fit a %d-byte block", kernel, p.Ordinal, p.Offset, p.Size, l.Size)
		}
	}
	if v2 {
		if banks != 1 {
			return ParamLayout{}, fmt.Errorf("param layout: %s: multiple EIATTR_PARAM_CBANK records", kernel)
		}
		byOffset := slices.Clone(l.Params)
		slices.SortFunc(byOffset, func(a, b Param) int { return a.Offset - b.Offset })
		for i := 1; i < len(byOffset); i++ {
			prev, p := byOffset[i-1], byOffset[i]
			if p.Offset < prev.Offset+prev.Size {
				return ParamLayout{}, fmt.Errorf("param layout: %s: parameters %d and %d overlap", kernel, prev.Ordinal, p.Ordinal)
			}
		}
	}
	return l, nil
}
