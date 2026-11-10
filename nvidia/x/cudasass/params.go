package cudasass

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
	eiattrParamCBank = 0x0a // [symbol u32][offset u16][size u16]
	eiattrKParamInfo = 0x17 // [index u32][ordinal u16][offset u16][flags u32]
)

// ParamLayout reads the parameter layout of kernel from its .nv.info
// section: the block's place in the bank from EIATTR_PARAM_CBANK, and each
// parameter from EIATTR_KPARAM_INFO, whose flags carry the size in bits
// 18 to 31. A kernel with no parameters has a layout with none.
func (im *CubinImage) ParamLayout(kernel string) (ParamLayout, error) {
	sec := im.file.Section(".nv.info." + kernel)
	if sec == nil {
		return ParamLayout{}, fmt.Errorf("param layout: no .nv.info.%s section", kernel)
	}
	data, err := sec.Data()
	if err != nil {
		return ParamLayout{}, fmt.Errorf("param layout: %w", err)
	}
	var l ParamLayout
	bank := false
	for len(data) >= 4 {
		format, attr := data[0], data[1]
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
			bank = true
		case eiattrKParamInfo:
			if len(payload) != 12 {
				return ParamLayout{}, fmt.Errorf("param layout: %s: EIATTR_KPARAM_INFO has %d bytes, want 12", kernel, len(payload))
			}
			l.Params = append(l.Params, Param{
				Ordinal: int(binary.LittleEndian.Uint16(payload[4:])),
				Offset:  int(binary.LittleEndian.Uint16(payload[6:])),
				Size:    int(binary.LittleEndian.Uint32(payload[8:]) >> 18),
			})
		}
	}
	if len(l.Params) > 0 && !bank {
		return ParamLayout{}, fmt.Errorf("param layout: %s: parameters but no EIATTR_PARAM_CBANK", kernel)
	}
	slices.SortFunc(l.Params, func(a, b Param) int { return a.Ordinal - b.Ordinal })
	for i, p := range l.Params {
		if p.Ordinal != i || p.Size <= 0 || p.Offset+p.Size > l.Size {
			return ParamLayout{}, fmt.Errorf("param layout: %s: parameter %d at %d+%d does not fit a %d-byte block", kernel, p.Ordinal, p.Offset, p.Size, l.Size)
		}
	}
	return l, nil
}

// Target returns the architecture in the cubin's ELF header, such as
// "sm_90". ABI version 8 and later record it in bits 8 to 15 of e_flags,
// earlier versions in bits 0 to 7.
func (im *CubinImage) Target() (string, error) {
	if len(im.data) < 52 {
		return "", fmt.Errorf("cubin target: header too short")
	}
	flags := binary.LittleEndian.Uint32(im.data[48:])
	sm := flags & 0xff
	if im.data[8] >= 8 {
		sm = flags >> 8 & 0xff
	}
	if sm == 0 {
		return "", fmt.Errorf("cubin target: e_flags %#x names no architecture", flags)
	}
	return fmt.Sprintf("sm_%d", sm), nil
}
