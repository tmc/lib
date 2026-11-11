package cudakernel

import (
	"encoding/binary"
	"testing"
)

func allocationRecord(attr byte, values ...uint32) []byte {
	b := make([]byte, 4+4*len(values))
	b[0], b[1] = 4, attr
	binary.LittleEndian.PutUint16(b[2:], uint16(len(b)-4))
	for i, v := range values {
		binary.LittleEndian.PutUint32(b[4+4*i:], v)
	}
	return b
}

// registerImage is a CPU ELF fixture with two raw function symbols and independent
// global/per-function attributes. No compiler, driver or disassembler is invoked.
func registerImage(global, local []byte) []byte {
	names := []string{"", ".shstrtab", ".strtab", ".symtab", ".text.kernel", ".text.helper", ".nv.info", ".nv.info.kernel"}
	offsets := make([]uint32, len(names))
	shstrings := []byte{0}
	for i := 1; i < len(names); i++ {
		offsets[i] = uint32(len(shstrings))
		shstrings = append(shstrings, append([]byte(names[i]), 0)...)
	}
	symbols := make([]byte, 72)
	for i := 1; i <= 2; i++ {
		s := symbols[24*i:]
		name := uint32(1)
		if i == 2 {
			name = 8
		}
		binary.LittleEndian.PutUint32(s, name)
		s[4] = 0x12
		binary.LittleEndian.PutUint16(s[6:], uint16(3+i))
		binary.LittleEndian.PutUint64(s[16:], 1)
	}
	data := [][]byte{nil, shstrings, []byte("\x00kernel\x00helper\x00"), symbols, {0}, {0}, global, local}
	b := make([]byte, 64+64*len(names))
	copy(b, "\x7fELF")
	b[4], b[5], b[6], b[7], b[8] = 2, 1, 1, 0x33, 8
	binary.LittleEndian.PutUint16(b[16:], 2)
	binary.LittleEndian.PutUint16(b[18:], 190)
	binary.LittleEndian.PutUint32(b[20:], 1)
	binary.LittleEndian.PutUint64(b[40:], 64)
	binary.LittleEndian.PutUint32(b[48:], 0x5a04)
	binary.LittleEndian.PutUint16(b[52:], 64)
	binary.LittleEndian.PutUint16(b[58:], 64)
	binary.LittleEndian.PutUint16(b[60:], uint16(len(names)))
	binary.LittleEndian.PutUint16(b[62:], 1)
	for i := 1; i < len(names); i++ {
		s := b[64+64*i:]
		binary.LittleEndian.PutUint32(s, offsets[i])
		kind := uint32(1)
		if i == 1 || i == 2 {
			kind = 3
		}
		if i == 3 {
			kind = 2
			binary.LittleEndian.PutUint32(s[40:], 2)
			binary.LittleEndian.PutUint32(s[44:], 1)
			binary.LittleEndian.PutUint64(s[56:], 24)
		}
		binary.LittleEndian.PutUint32(s[4:], kind)
		binary.LittleEndian.PutUint64(s[24:], uint64(len(b)))
		binary.LittleEndian.PutUint64(s[32:], uint64(len(data[i])))
		b = append(b, data[i]...)
	}
	return b
}
func TestCUBINAllocationPresence(t *testing.T) {
	reg := func(v uint32) []byte { return allocationRecord(0x2f, 1, v) }
	for _, tt := range []struct {
		name          string
		global, local []byte
		known         bool
		value         uint32
	}{
		{"present", reg(80), nil, true, 80}, {"zero", reg(0), nil, true, 0}, {"absent", nil, nil, false, 0},
		{"compiler_ceiling", nil, allocationRecord(0x1b, 255), false, 0},
		{"legacy_wrong_header", nil, []byte{4, 2, 4, 0, 255, 0, 0, 0}, false, 0},
		{"conflict", append(reg(80), reg(104)...), nil, false, 0},
		{"same_duplicate", append(reg(80), reg(80)...), nil, true, 80},
		{"local_conflict", reg(80), allocationRecord(0x2f, 104), false, 0},
		{"local_zero", nil, allocationRecord(0x2f, 0), true, 0},
		{"oversize_supported_prefix", allocationRecord(0x2f, 1, 80, 999), nil, true, 80},
		{"unknown_attribute", append(reg(80), allocationRecord(0x7f, 99)...), nil, true, 80},
		{"short_global", allocationRecord(0x2f, 1), nil, false, 0},
		{"bad_symbol", allocationRecord(0x2f, 99, 80), nil, false, 0},
		{"truncated", []byte{4, 0x2f, 8, 0, 1, 0, 0, 0}, nil, false, 0},
	} {
		t.Run(tt.name, func(t *testing.T) {
			image := registerImage(tt.global, tt.local)
			r, e := ParseCUBIN(image)
			if e != nil {
				t.Fatal(e)
			}
			v, ok := r.AllocatedRegisters["kernel"]
			if ok != tt.known || v != tt.value {
				t.Fatalf("allocation=%d/%t, want %d/%t", v, ok, tt.value, tt.known)
			}
			if _, ok := r.AllocatedRegisters["helper"]; ok {
				t.Fatal("unowned helper inherited global allocation")
			}
			if len(r.Symbols) != 2 {
				t.Fatal("raw symbol cohort changed")
			}
		})
	}
}
