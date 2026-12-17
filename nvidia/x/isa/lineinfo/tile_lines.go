package lineinfo

import (
	"bytes"
	"debug/dwarf"
	"debug/elf"
	"encoding/binary"
	"fmt"
	"io"
	"path"
	"sort"
	"strings"
)

type tileSpan struct {
	start, end uint64
	file       string
	line       int
	source     string
}

func tileAt(rows []tileSpan, pc uint64) (tileSpan, bool) {
	i := sort.Search(len(rows), func(i int) bool { return rows[i].end > pc })
	if i < len(rows) && rows[i].start <= pc {
		return rows[i], true
	}
	return tileSpan{}, false
}

// ptxas emits a second DWARF line program for .loc_intermediate.
// Each function has its own zero-based PC space. Relocate set_address
// into disjoint ranges before running the line program so two kernels
// with the same PC can never share a row.
func readTileLines(f *elf.File) (map[string][]tileSpan, error) {
	const name = ".nv.tileir.debug_line"
	sec := f.Section(name)
	if sec == nil {
		return nil, nil
	}
	rel := f.Section(".rela" + name)
	if f.Class != elf.ELFCLASS64 || f.ByteOrder != binary.LittleEndian || rel == nil ||
		rel.Type != elf.SHT_RELA || rel.Entsize != 24 || rel.Size%24 != 0 ||
		int(rel.Info) >= len(f.Sections) || f.Sections[rel.Info] != sec ||
		int(rel.Link) >= len(f.Sections) || f.Sections[rel.Link] != f.SectionByType(elf.SHT_SYMTAB) {
		return nil, fmt.Errorf("unsupported %s relocations", name)
	}
	data, err := sec.Data()
	if err != nil {
		return nil, err
	}
	rs, err := rel.Data()
	if err != nil {
		return nil, err
	}
	syms, err := f.Symbols()
	if err != nil {
		return nil, err
	}
	funcs := make(map[uint32]elf.Symbol)
	order := f.ByteOrder
	for len(rs) > 0 {
		off, info, add := order.Uint64(rs), order.Uint64(rs[8:]), order.Uint64(rs[16:])
		rs = rs[24:]
		id := elf.R_SYM64(info)
		if id == 0 || int(id) > len(syms) || elf.R_TYPE64(info) != 2 ||
			off < 3 || off > uint64(len(data)) || uint64(len(data))-off < 8 ||
			!bytes.Equal(data[off-3:off], []byte{0, 9, 2}) || order.Uint64(data[off:]) != 0 {
			return nil, fmt.Errorf("invalid line relocation at %#x", off)
		}
		sym := syms[id-1]
		if sym.Name == "" || elf.ST_TYPE(sym.Info) != elf.STT_FUNC ||
			int(sym.Section) >= len(f.Sections) || f.Sections[sym.Section].Name != ".text."+sym.Name ||
			sym.Size >= 1<<32 || add >= sym.Size {
			return nil, fmt.Errorf("invalid line symbol %q", sym.Name)
		}
		funcs[id] = sym
		order.PutUint64(data[off:], uint64(id)<<32|add)
	}
	sources := make(map[string][]string)
	const prefix = ".nv.tileir.debug_txt."
	for _, s := range f.Sections {
		if !strings.HasPrefix(s.Name, prefix) {
			continue
		}
		if sources[s.Name] != nil {
			return nil, fmt.Errorf("duplicate %s", s.Name)
		}
		b, err := s.Data()
		if err != nil {
			return nil, err
		}
		sources[s.Name] = strings.Split(strings.TrimSuffix(strings.TrimSuffix(string(b), "\x00"), "\n"), "\n")
	}
	rows := make(map[string][]tileSpan)
	for len(data) > 0 {
		if len(data) < 4 {
			return nil, io.ErrUnexpectedEOF
		}
		n := uint64(order.Uint32(data)) + 4
		if n > uint64(len(data)) {
			return nil, io.ErrUnexpectedEOF
		}
		err := tileProgram(data[:n], func(prev dwarf.LineEntry, end uint64) error {
			sym, ok := funcs[uint32(prev.Address>>32)]
			if !ok || end>>32 != prev.Address>>32 || end < prev.Address || uint64(uint32(end)) > sym.Size {
				return fmt.Errorf("invalid line range %#x..%#x", prev.Address, end)
			}
			if prev.File == nil || prev.Line <= 0 || prev.Address == end {
				return nil
			}
			file := prev.File.Name
			key := path.Base(file)
			if !strings.HasPrefix(key, prefix) {
				return nil
			}
			row := tileSpan{start: uint64(uint32(prev.Address)), end: uint64(uint32(end)), file: path.Join(path.Dir(file), strings.TrimPrefix(key, prefix)), line: prev.Line}
			if lines := sources[key]; prev.Line <= len(lines) {
				row.source = lines[prev.Line-1]
			}
			rows[sym.Name] = append(rows[sym.Name], row)
			return nil
		})
		if err != nil {
			return nil, err
		}
		data = data[n:]
	}
	for fn, list := range rows {
		sort.Slice(list, func(i, j int) bool { return list[i].start < list[j].start })
		for i := 1; i < len(list); i++ {
			if list[i].start < list[i-1].end {
				return nil, fmt.Errorf("overlapping lines for %s", fn)
			}
		}
	}
	return rows, nil
}

// CUBINs omit .debug_info. Supply the minimal DWARF v3 compile unit
// (address size 8, DW_AT_stmt_list at offset 0) needed by debug/dwarf.
func tileProgram(data []byte, emit func(dwarf.LineEntry, uint64) error) error {
	abbrev := []byte{1, 0x11, 0, 0x10, 6, 0, 0, 0}
	info := []byte{12, 0, 0, 0, 3, 0, 0, 0, 0, 0, 8, 1, 0, 0, 0, 0}
	d, err := dwarf.New(abbrev, nil, nil, info, data, nil, nil, nil)
	if err != nil {
		return err
	}
	cu, err := d.Reader().Next()
	if err != nil {
		return err
	}
	r, err := d.LineReader(cu)
	if err != nil {
		return err
	}
	var prev, row dwarf.LineEntry
	active := false
	for {
		err := r.Next(&row)
		if err == io.EOF {
			if active {
				return io.ErrUnexpectedEOF
			}
			return nil
		}
		if err != nil {
			return err
		}
		if active {
			if err := emit(prev, row.Address); err != nil {
				return err
			}
		}
		prev, active = row, !row.EndSequence
	}
}
