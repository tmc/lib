package ebpfhost

import (
	"bytes"
	"crypto/sha256"
	"debug/elf"
	"encoding/binary"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"os"
	"strings"
)

// ResolveSymbol returns the executable file offset of an ELF symbol.
func ResolveSymbol(path, name string) (uint64, error) {
	image, err := ResolveImage(path, name)
	return image.Offset, err
}

// Image records the exact file used to resolve a probe.
type Image struct {
	Path, BuildID, SHA256 string
	Symbol, SymbolVersion string
	Size                  int64
	Offset                uint64
}

// ResolveImage resolves a regular function and records the image identity.
func ResolveImage(path, symbol string) (Image, error) {
	return ResolveImageVersion(path, symbol, "")
}

// ResolveImageVersion resolves an exact GNU ELF symbol version. An empty version
// selects the default dynamic version, or an unversioned symbol. SymbolVersion
// in the returned Image is read from the file, not copied from the request.
// PLT stubs and indirect functions are refused rather than followed.
func ResolveImageVersion(path, symbol, version string) (Image, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return Image{}, fmt.Errorf("resolve symbol %q: %w", symbol, err)
	}
	return resolveImageData(path, symbol, version, data)
}

const maxResolvedImageBytes int64 = 256 << 20

// ResolveImageFile is like ResolveImageVersion but reads a held regular file.
// maxBytes must be in 1..256 MiB. Reads use ReaderAt, preserving the
// descriptor offset and ownership; the file is never reopened or closed. Path
// is file.Name(), which may describe a pathname that has since been replaced.
// Identity and offsets refer only to the bounded byte snapshot read from this
// descriptor. Changes in file size or modification time during capture are
// refused; this is not a lock against concurrent in-place modification after
// resolution.
func ResolveImageFile(file *os.File, symbol, version string, maxBytes int64) (Image, error) {
	images, err := resolveImagesFile(file, []string{symbol}, version, maxBytes)
	if err != nil {
		return Image{}, err
	}
	image, ok := images[symbol]
	if !ok {
		return Image{}, fmt.Errorf("no executable symbol %q with version %q", symbol, version)
	}
	return image, nil
}

// ResolveImagesFile resolves up to 256 distinct, nonempty symbol names, each
// at its default version as ResolveImage does, from one bounded descriptor
// snapshot. ELF parsing, SHA256 and build-ID extraction run once. Missing or
// undefined symbols are absent from the returned map; malformed or ambiguous
// requested definitions return an error. File limits, descriptor ownership
// and concurrent-change restrictions match ResolveImageFile.
func ResolveImagesFile(file *os.File, symbols []string, maxBytes int64) (map[string]Image, error) {
	return resolveImagesFile(file, symbols, "", maxBytes)
}

func resolveImagesFile(file *os.File, symbols []string, version string, maxBytes int64) (map[string]Image, error) {
	if _, err := imageSymbolSet(symbols); err != nil {
		return nil, err
	}
	if file == nil {
		return nil, errors.New("resolve image: nil file")
	}
	if maxBytes < 1 || maxBytes > maxResolvedImageBytes {
		return nil, errors.New("resolve image: byte limit outside 1..256 MiB")
	}
	info, err := file.Stat()
	if err != nil {
		return nil, fmt.Errorf("resolve image: stat file: %w", err)
	}
	if !info.Mode().IsRegular() {
		return nil, errors.New("resolve image: regular file required")
	}
	images, err := resolveImagesReader(file.Name(), file, info.Size(), maxBytes, symbols, version)
	if err != nil {
		return nil, err
	}
	after, err := file.Stat()
	if err != nil {
		return nil, fmt.Errorf("resolve image: final stat: %w", err)
	}
	if after.Size() != info.Size() || !after.ModTime().Equal(info.ModTime()) {
		return nil, errors.New("resolve image: file changed during read")
	}
	return images, nil
}

func resolveImagesReader(path string, file io.ReaderAt, size, maxBytes int64, symbols []string, version string) (map[string]Image, error) {
	data, err := readImageSnapshot(file, size, maxBytes)
	if err != nil {
		return nil, err
	}
	return resolveImagesData(path, symbols, version, data)
}

func imageSymbolSet(symbols []string) (map[string]bool, error) {
	if len(symbols) < 1 || len(symbols) > 256 {
		return nil, errors.New("resolve image: symbol count outside 1..256")
	}
	requested := make(map[string]bool, len(symbols))
	for _, symbol := range symbols {
		if symbol == "" || requested[symbol] {
			return nil, errors.New("resolve image: empty or duplicate symbol")
		}
		requested[symbol] = true
	}
	return requested, nil
}

func readImageSnapshot(file io.ReaderAt, size, maxBytes int64) ([]byte, error) {
	if size < 0 || size > maxBytes {
		return nil, errors.New("resolve image: file exceeds byte limit")
	}
	data := make([]byte, int(size))
	if _, err := io.ReadFull(io.NewSectionReader(file, 0, size), data); err != nil {
		return nil, fmt.Errorf("resolve image: read snapshot: %w", err)
	}
	var extra [1]byte
	n, err := file.ReadAt(extra[:], size)
	if n != 0 {
		return nil, errors.New("resolve image: file grew during read")
	}
	if err != io.EOF {
		if err == nil {
			err = io.ErrNoProgress
		}
		return nil, fmt.Errorf("resolve image: check end: %w", err)
	}
	return data, nil
}

func resolveImageData(path, symbol, version string, data []byte) (Image, error) {
	images, err := resolveImagesData(path, []string{symbol}, version, data)
	if err != nil {
		return Image{}, err
	}
	image, ok := images[symbol]
	if !ok {
		return Image{}, fmt.Errorf("no executable symbol %q with version %q", symbol, version)
	}
	return image, nil
}

// resolveImagesData resolves each requested symbol at version from one parse
// of data. Requested names without a selected definition are omitted.
func resolveImagesData(path string, symbols []string, version string, data []byte) (map[string]Image, error) {
	if _, err := imageSymbolSet(symbols); err != nil {
		return nil, err
	}
	// Image-level errors name a single requested symbol, as ResolveImage did.
	prefix := "resolve image"
	if len(symbols) == 1 {
		prefix = fmt.Sprintf("resolve symbol %q", symbols[0])
	}
	if err := checkELFNameTable(data); err != nil {
		return nil, fmt.Errorf("%s: %w", prefix, err)
	}
	f, err := elf.NewFile(bytes.NewReader(data))
	if err != nil {
		return nil, fmt.Errorf("%s: %w", prefix, err)
	}
	defer f.Close()
	if err := checkImageSections(f, len(data)); err != nil {
		return nil, fmt.Errorf("%s: %w", prefix, err)
	}
	tables, err := loadImageSymbols(f)
	if err != nil {
		return nil, fmt.Errorf("%s: %w", prefix, err)
	}
	type selected struct {
		offset  uint64
		version string
	}
	found := make(map[string]selected, len(symbols))
	for _, symbol := range symbols {
		hits, err := tables.lookup(symbol, version)
		if err != nil {
			return nil, fmt.Errorf("resolve symbol %q: %w", symbol, err)
		}
		var sel selected
		ok := false
		for _, s := range hits {
			if elf.ST_TYPE(s.Info) != elf.STT_FUNC {
				return nil, fmt.Errorf("symbol %q is not a regular function", symbol)
			}
			if int(s.Section) >= len(f.Sections) {
				return nil, fmt.Errorf("symbol %q has no ordinary section", symbol)
			}
			section := f.Sections[s.Section]
			if section.Type == elf.SHT_NOBITS || section.Flags&elf.SHF_EXECINSTR == 0 || strings.HasPrefix(section.Name, ".plt") || section.Name == ".iplt" {
				return nil, fmt.Errorf("symbol %q is not ordinary executable code", symbol)
			}
			if s.Value < section.Addr || s.Value-section.Addr >= section.Size {
				return nil, fmt.Errorf("symbol %q lies outside its section", symbol)
			}
			for _, p := range f.Progs {
				if p.Type == elf.PT_LOAD && p.Flags&elf.PF_X != 0 && s.Value >= p.Vaddr && s.Value-p.Vaddr < p.Filesz {
					rel := s.Value - p.Vaddr
					if p.Off >= uint64(len(data)) || rel >= uint64(len(data))-p.Off {
						return nil, fmt.Errorf("symbol %q lies outside the file", symbol)
					}
					v := selected{p.Off + rel, s.Version}
					if ok && v != sel {
						return nil, fmt.Errorf("ambiguous ELF symbol %q", symbol)
					}
					sel, ok = v, true
				}
			}
		}
		if len(hits) > 0 && !ok {
			return nil, fmt.Errorf("symbol %q lies outside executable segments", symbol)
		}
		if ok {
			found[symbol] = sel
		}
	}
	sum := sha256.Sum256(data)
	result := Image{Path: path, SHA256: hex.EncodeToString(sum[:]), Size: int64(len(data))}
	if sec := f.Section(".note.gnu.build-id"); sec != nil {
		note, e := sec.Data()
		if e != nil {
			return nil, fmt.Errorf("%s: build ID: %w", prefix, e)
		}
		for len(note) >= 12 {
			ns := uint64(f.ByteOrder.Uint32(note))
			ds := uint64(f.ByteOrder.Uint32(note[4:]))
			kind := f.ByteOrder.Uint32(note[8:])
			na := (ns + 3) &^ 3
			da := (ds + 3) &^ 3
			if 12+na+da > uint64(len(note)) {
				return nil, fmt.Errorf("%s: truncated build ID note", prefix)
			}
			if kind == 3 && ns == 4 && string(note[12:16]) == "GNU\x00" {
				result.BuildID = hex.EncodeToString(note[12+na : 12+na+ds])
				break
			}
			note = note[12+na+da:]
		}
	}
	images := make(map[string]Image, len(found))
	for symbol, sel := range found {
		image := result
		image.Symbol, image.SymbolVersion, image.Offset = symbol, sel.version, sel.offset
		images[symbol] = image
	}
	return images, nil
}

// checkImageSections refuses compressed or out-of-file sections that symbol,
// version and build-ID reads would otherwise decompress or allocate.
func checkImageSections(f *elf.File, size int) error {
	checked := make(map[*elf.Section]bool)
	check := func(sec *elf.Section) error {
		if checked[sec] {
			return nil
		}
		checked[sec] = true
		if sec.Flags&elf.SHF_COMPRESSED != 0 || sec.Offset > uint64(size) || sec.Size > uint64(size)-sec.Offset {
			return errors.New("unbounded ELF section")
		}
		return nil
	}
	for _, sec := range f.Sections {
		switch sec.Type {
		case elf.SHT_SYMTAB, elf.SHT_DYNSYM, elf.SHT_GNU_VERSYM, elf.SHT_GNU_VERDEF, elf.SHT_GNU_VERNEED:
			if err := check(sec); err != nil {
				return err
			}
			if uint64(sec.Link) >= uint64(len(f.Sections)) {
				return errors.New("invalid ELF section link")
			}
			if err := check(f.Sections[sec.Link]); err != nil {
				return err
			}
		}
	}
	if sec := f.Section(".note.gnu.build-id"); sec != nil {
		if err := check(sec); err != nil {
			return err
		}
	}
	return nil
}

// imageSymbols holds an image's symbol tables, read once for many lookups.
type imageSymbols struct {
	f            *elf.File
	dynamic      []elf.Symbol
	versioned    bool
	static       []elf.Symbol
	staticLoaded bool
	staticErr    error
}

func loadImageSymbols(f *elf.File) (*imageSymbols, error) {
	if err := checkVersionMetadata(f); err != nil {
		return nil, err
	}
	symbols, err := f.DynamicSymbols()
	if err != nil && !errors.Is(err, elf.ErrNoSymbols) {
		return nil, err
	}
	versions := f.SectionByType(elf.SHT_GNU_VERSYM)
	if versions != nil {
		data, err := versions.Data()
		if err != nil {
			return nil, err
		}
		if len(data)/2 != len(symbols)+1 || len(data)%2 != 0 {
			return nil, errors.New("ELF version table does not cover the dynamic symbols")
		}
	} else if f.SectionByType(elf.SHT_GNU_VERDEF) != nil || f.SectionByType(elf.SHT_GNU_VERNEED) != nil {
		return nil, errors.New("ELF version definitions lack a symbol version table")
	}
	return &imageSymbols{f: f, dynamic: symbols, versioned: versions != nil}, nil
}

// lookup returns the definitions of name selected by version.
func (t *imageSymbols) lookup(name, version string) ([]elf.Symbol, error) {
	var hits []elf.Symbol
	dynamicName := false
	for _, s := range t.dynamic {
		if s.Name != name || s.Section == elf.SHN_UNDEF {
			continue
		}
		dynamicName = true
		if t.versioned && (!s.HasVersion || s.VersionIndex.Index() > 1 && s.Version == "") {
			return nil, errors.New("ELF symbol version is unresolved")
		}
		if version != "" {
			if !s.HasVersion || s.Version != version {
				continue
			}
		} else if s.HasVersion && (s.VersionIndex.IsHidden() || s.VersionIndex.Index() == 0) {
			continue
		}
		hits = append(hits, s)
	}
	// A static alias must not bypass dynamic version selection.
	if dynamicName || version != "" {
		return hits, nil
	}
	if !t.staticLoaded {
		t.staticLoaded = true
		t.static, t.staticErr = t.f.Symbols()
		if errors.Is(t.staticErr, elf.ErrNoSymbols) {
			t.staticErr = nil
		}
	}
	if t.staticErr != nil {
		return nil, t.staticErr
	}
	for _, s := range t.static {
		if s.Name == name && s.Section != elf.SHN_UNDEF {
			hits = append(hits, s)
		}
	}
	return hits, nil
}

// elf.NewFile reads the section-name table before returning. Bound that one
// eager read before asking debug/elf to interpret potentially compressed data.
func checkELFNameTable(data []byte) error {
	invalid := errors.New("invalid ELF section names")
	if len(data) < 16 || string(data[:4]) != "\x7fELF" {
		return invalid
	}
	var order binary.ByteOrder
	switch elf.Data(data[5]) {
	case elf.ELFDATA2LSB:
		order = binary.LittleEndian
	case elf.ELFDATA2MSB:
		order = binary.BigEndian
	default:
		return invalid
	}
	var offset, count, names, stride uint64
	var section func(uint64) (flags, off, size, link uint64)
	switch elf.Class(data[4]) {
	case elf.ELFCLASS64:
		if len(data) < 64 {
			return invalid
		}
		offset = order.Uint64(data[40:])
		stride = uint64(order.Uint16(data[58:]))
		count = uint64(order.Uint16(data[60:]))
		names = uint64(order.Uint16(data[62:]))
		if stride != 64 {
			return invalid
		}
		section = func(at uint64) (uint64, uint64, uint64, uint64) {
			b := data[at:]
			return order.Uint64(b[8:]), order.Uint64(b[24:]), order.Uint64(b[32:]), uint64(order.Uint32(b[40:]))
		}
	case elf.ELFCLASS32:
		if len(data) < 52 {
			return invalid
		}
		offset = uint64(order.Uint32(data[32:]))
		stride = uint64(order.Uint16(data[46:]))
		count = uint64(order.Uint16(data[48:]))
		names = uint64(order.Uint16(data[50:]))
		if stride != 40 {
			return invalid
		}
		section = func(at uint64) (uint64, uint64, uint64, uint64) {
			b := data[at:]
			return uint64(order.Uint32(b[8:])), uint64(order.Uint32(b[16:])), uint64(order.Uint32(b[20:])), uint64(order.Uint32(b[24:]))
		}
	default:
		return invalid
	}
	if offset > uint64(len(data)) || stride > uint64(len(data))-offset {
		return invalid
	}
	if count == 0 || names == uint64(elf.SHN_XINDEX) {
		_, _, extendedCount, extendedNames := section(offset)
		if count == 0 {
			count = extendedCount
		}
		if names == uint64(elf.SHN_XINDEX) {
			names = extendedNames
		}
	}
	if count == 0 || count > (uint64(len(data))-offset)/stride || names >= count {
		return invalid
	}
	if names == 0 {
		return nil
	}
	flags, off, size, _ := section(offset + names*stride)
	if flags&uint64(elf.SHF_COMPRESSED) != 0 || off > uint64(len(data)) || size > uint64(len(data))-off {
		return invalid
	}
	return nil
}

// checkVersionMetadata validates the links and record counts that debug/elf
// does not use when looking up GNU version names.
func checkVersionMetadata(f *elf.File) error {
	var dynamic, versions *elf.Section
	var definitions []*elf.Section
	for _, s := range f.Sections {
		switch s.Type {
		case elf.SHT_DYNSYM:
			if dynamic != nil {
				return errors.New("multiple ELF dynamic symbol tables")
			}
			dynamic = s
		case elf.SHT_GNU_VERSYM:
			if versions != nil {
				return errors.New("multiple ELF symbol version tables")
			}
			versions = s
		case elf.SHT_GNU_VERDEF, elf.SHT_GNU_VERNEED:
			for _, old := range definitions {
				if old.Type == s.Type {
					return errors.New("multiple ELF version definition tables")
				}
			}
			definitions = append(definitions, s)
		}
	}
	if versions == nil && len(definitions) == 0 {
		return nil
	}
	if dynamic == nil || versions == nil || uint64(dynamic.Link) >= uint64(len(f.Sections)) || f.Sections[dynamic.Link].Type != elf.SHT_STRTAB {
		return errors.New("ELF version tables lack a dynamic symbol string table")
	}
	if uint64(versions.Link) >= uint64(len(f.Sections)) || f.Sections[versions.Link] != dynamic || versions.Entsize != 2 {
		return errors.New("invalid ELF symbol version table link or entry size")
	}
	strings, err := f.Sections[dynamic.Link].Data()
	if err != nil {
		return err
	}
	nameOK := func(off uint32) bool {
		return uint64(off) < uint64(len(strings)) && bytes.IndexByte(strings[off:], 0) > 0
	}
	indices := make(map[uint16]bool)
	for _, s := range definitions {
		if s.Link != dynamic.Link {
			return errors.New("invalid ELF version definition string table link")
		}
		data, err := s.Data()
		if err != nil {
			return err
		}
		need := s.Type == elf.SHT_GNU_VERNEED
		header, auxSize := uint64(20), uint64(8)
		if need {
			header, auxSize = 16, 16
		}
		off := uint64(0)
		for record := uint32(0); ; record++ {
			if record >= s.Info || off > uint64(len(data)) || header > uint64(len(data))-off {
				return errors.New("ELF version definition count conflicts with records")
			}
			b := data[off:]
			if f.ByteOrder.Uint16(b) != 1 {
				return errors.New("unsupported ELF version definition format")
			}
			var count uint16
			var aux, next uint64
			if need {
				count = f.ByteOrder.Uint16(b[2:])
				aux = uint64(f.ByteOrder.Uint32(b[8:]))
				next = uint64(f.ByteOrder.Uint32(b[12:]))
				if !nameOK(f.ByteOrder.Uint32(b[4:])) {
					return errors.New("invalid ELF version dependency name")
				}
			} else {
				count = f.ByteOrder.Uint16(b[6:])
				aux = uint64(f.ByteOrder.Uint32(b[12:]))
				next = uint64(f.ByteOrder.Uint32(b[16:]))
				index := f.ByteOrder.Uint16(b[4:])
				if index == 0 || index >= 0x8000 || indices[index] {
					return errors.New("duplicate or invalid ELF version index")
				}
				indices[index] = true
			}
			limit := uint64(len(data)) - off
			if next != 0 {
				if next < header || next > limit {
					return errors.New("invalid ELF version definition chain")
				}
				limit = next
			}
			if count == 0 || aux < header {
				return errors.New("invalid ELF version auxiliary count or offset")
			}
			for i := uint16(0); i < count; i++ {
				if aux > limit || auxSize > limit-aux {
					return errors.New("ELF version auxiliary records exceed definition")
				}
				a := b[aux:]
				name, step := f.ByteOrder.Uint32(a), uint64(f.ByteOrder.Uint32(a[4:]))
				if need {
					index := f.ByteOrder.Uint16(a[6:]) & 0x7fff
					if index < 2 || indices[index] {
						return errors.New("duplicate or invalid ELF version dependency index")
					}
					indices[index] = true
					name, step = f.ByteOrder.Uint32(a[8:]), uint64(f.ByteOrder.Uint32(a[12:]))
				}
				if !nameOK(name) || (i == count-1) != (step == 0) || step != 0 && (step < auxSize || step > limit-aux) {
					return errors.New("ELF version auxiliary count or name conflicts with records")
				}
				aux += step
			}
			if next == 0 {
				if record+1 != s.Info {
					return errors.New("ELF version definition count conflicts with records")
				}
				break
			}
			off += next
		}
	}
	return nil
}
