package kernel

import (
	"debug/elf"
	"encoding/binary"
	elfinspect "github.com/tmc/lib/nvidia/x/host/elf"
	"strings"
)

// decodedRegisters is local parser state, not a hardware-callability judgment.
type decodedRegisters struct {
	value            uint32
	present, invalid bool
}

// readAllocatedRegisters decodes only EIATTR_REGCOUNT (0x2f). Compiler register
// ceilings, parameter-bank metadata and PTX virtual registers are not allocations.
// Supported format 4 prefixes are symbol-index/value globally and value locally.
// Longer payloads retain prefix compatibility. Conflicting or unsupported register
// records make their allocation unavailable; unknown unrelated attributes do not.
func readAllocatedRegisters(f *elf.File, syms []elf.Symbol) map[string]uint32 {
	rows := map[string]*decodedRegisters{}
	observe := func(name string, value uint32) {
		r := rows[name]
		if r == nil {
			r = &decodedRegisters{}
			rows[name] = r
		}
		if r.present && r.value != value {
			r.invalid = true
		}
		r.value = value
		r.present = true
	}
	invalidate := func(name string) {
		r := rows[name]
		if r == nil {
			r = &decodedRegisters{}
			rows[name] = r
		}
		r.invalid = true
	}
	allInvalid := false
	for _, section := range f.Sections {
		global := section.Name == ".nv.info"
		if !global && !strings.HasPrefix(section.Name, ".nv.info.") {
			continue
		}
		name := strings.TrimPrefix(section.Name, ".nv.info.")
		data, err := section.Data()
		if err != nil {
			if global {
				allInvalid = true
			} else {
				invalidate(name)
			}
			continue
		}
		records, framingErr := elfinspect.NVInfoRecords(data)
		for _, record := range records {
			format, attr, payload := record.Format, record.Attr, record.Value
			if attr != elfinspect.AttrRegCount {
				continue
			}
			min := 4
			if global {
				min = 8
			}
			if format != elfinspect.FormatSVal || len(payload) < min {
				if global {
					allInvalid = true
				} else {
					invalidate(name)
				}
				continue
			}
			if global {
				index := binary.LittleEndian.Uint32(payload[:4])
				// debug/elf omits STN_UNDEF. Do not assign an unowned record to all symbols.
				if index == 0 || uint64(index) > uint64(len(syms)) {
					allInvalid = true
					continue
				}
				symName := syms[index-1].Name
				if symName == "" {
					allInvalid = true
					continue
				}
				observe(symName, binary.LittleEndian.Uint32(payload[4:8]))
			} else {
				observe(name, binary.LittleEndian.Uint32(payload[:4]))
			}
		}
		if framingErr != nil {
			if global {
				allInvalid = true
			} else {
				invalidate(name)
			}
		}
	}
	result := map[string]uint32{}
	if !allInvalid {
		for name, row := range rows {
			if row.present && !row.invalid {
				result[name] = row.value
			}
		}
	}
	return result
}
