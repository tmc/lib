package tileir

import (
	"encoding/binary"
	"errors"
	"fmt"
	"path"
)

// Source locations in bytecode.
//
// A module whose functions carry a [Location] is written with a Debug
// section, which tileiras --lineinfo turns into the line table of the
// CUBIN. The section holds a table of debug attributes and, for each
// function that has a location, a list of attribute indices: the
// function's own, then one for each operation of its body in the order
// the body is written, an operation before the operations of its region
// (cuda-tile lib/Bytecode/Writer/BytecodeWriter.cpp:746-761, 1126-1132,
// 1489-1490). Index 0 is no location; attribute i has index i+1.
//
// The encoder writes one shape of debug information, the one upstream
// cuTile writes for a kernel with no inlined calls: a function's location
// is a di_loc in a di_subprogram whose linkage name is the function's
// name, and an operation's location is a di_loc in the same subprogram.
// That is what the dialect's verifier requires (CudaTile.cpp:1330-1410):
// an operation has a scope only if its function has, and the same one.
// The decoder reads that shape and refuses lexical blocks and call
// sites.

// Tags of the debug attributes (cuda-tile lib/Bytecode/BytecodeEnums.h:67).
const (
	debugUnknown      = 0
	debugCompileUnit  = 1
	debugFile         = 2
	debugLexicalBlock = 3
	debugLoc          = 4
	debugSubprogram   = 5
	debugCallSite     = 6
)

// subprogramFlagsVersion is the version from which a di_subprogram ends
// with a flags field (cuda-tile lib/Bytecode/Common/Version.cpp:96).
var subprogramFlagsVersion = BytecodeVersion{Major: 13, Minor: 5}

// A debugTable collects the Debug section of a module being encoded.
type debugTable struct {
	attrs [][]byte          // encoded attributes; attribute i has index i+1
	index map[string]uint64 // index of an attribute, by its encoding
	funcs [][]uint64        // for each function with a location: its attribute index, then one per operation
}

// attr returns the index of the attribute with tag and the fields.
func (d *debugTable) attr(tag byte, fields ...uint64) uint64 {
	enc := []byte{tag}
	for _, f := range fields {
		enc = appendVarInt(enc, f)
	}
	if i, ok := d.index[string(enc)]; ok {
		return i
	}
	if d.index == nil {
		d.index = make(map[string]uint64)
	}
	d.attrs = append(d.attrs, enc)
	i := uint64(len(d.attrs))
	d.index[string(enc)] = i
	return i
}

// function starts the list of fn, which has a location, and returns
// the index of its subprogram.
func (d *debugTable) function(bm *BytecodeModule, fn *Function) (scope uint64, err error) {
	loc := fn.Loc
	if loc.File == "" || loc.Line <= 0 || loc.Column < 0 {
		return 0, astUnsupported("function %s location %q has no file or line", fn.Name, loc)
	}
	name := loc.Scope
	if name == "" {
		name = fn.Name
	}
	dir, base := path.Split(loc.File)
	file := d.attr(debugFile, uint64(registerString(&bm.Strings, base)), uint64(registerString(&bm.Strings, path.Clean(dir))))
	unit := d.attr(debugCompileUnit, file)
	fields := []uint64{
		file, uint64(loc.Line),
		uint64(registerString(&bm.Strings, name)), uint64(registerString(&bm.Strings, fn.Name)),
		unit, uint64(loc.Line),
	}
	if versionAtLeast(bm.Version, subprogramFlagsVersion) {
		fields = append(fields, 0)
	}
	scope = d.attr(debugSubprogram, fields...)
	d.funcs = append(d.funcs, []uint64{d.loc(bm, scope, loc)})
	return scope, nil
}

// loc returns the index of the di_loc of loc in scope.
func (d *debugTable) loc(bm *BytecodeModule, scope uint64, loc Location) uint64 {
	return d.attr(debugLoc, scope, uint64(registerString(&bm.Strings, loc.File)), uint64(loc.Line), uint64(loc.Column))
}

// loc records the location of op, the next operation of the body.
func (e *astEncoder) loc(op *Operation) error {
	if op.LocRef != "" {
		return astUnsupported("location reference %s", op.LocRef)
	}
	if e.subprogram == 0 {
		if op.Loc != (Location{}) {
			return astUnsupported("%s has a location and its function has none", op.OpCode)
		}
		return nil
	}
	var id uint64
	if op.Loc != (Location{}) {
		if op.Loc.File == "" || op.Loc.Line <= 0 || op.Loc.Column < 0 {
			return astUnsupported("%s location %q has no file or line", op.OpCode, op.Loc)
		}
		id = e.bm.debug.loc(e.bm, e.subprogram, op.Loc)
	}
	list := &e.bm.debug.funcs[len(e.bm.debug.funcs)-1]
	*list = append(*list, id)
	return nil
}

// padTo appends alignment bytes until len(b) is a multiple of n.
func padTo(b []byte, n int) []byte {
	for len(b)%n != 0 {
		b = append(b, alignByte)
	}
	return b
}

// encode returns the payload of the Debug section.
func (d *debugTable) encode() []byte {
	p := appendVarInt(nil, uint64(len(d.funcs)))
	p = padTo(p, 4)
	total := 0
	for _, f := range d.funcs {
		p = binary.LittleEndian.AppendUint32(p, uint32(total))
		total += len(f)
	}
	p = appendVarInt(p, uint64(total))
	p = padTo(p, 8)
	for _, f := range d.funcs {
		for _, id := range f {
			p = binary.LittleEndian.AppendUint64(p, id)
		}
	}
	p = appendVarInt(p, uint64(len(d.attrs)))
	p = padTo(p, 4)
	off := 0
	for _, a := range d.attrs {
		p = binary.LittleEndian.AppendUint32(p, uint32(off))
		off += len(a)
	}
	for _, a := range d.attrs {
		p = append(p, a...)
	}
	return p
}

// parseDebugSection reads the payload of a Debug section and gives each
// function of bm that has a location index its location and those of
// its operations. It returns an error matching ErrUnsupportedASTEncoding
// for debug information outside the shape the encoder writes.
func parseDebugSection(payload []byte, bm *BytecodeModule) error {
	c := astCursor{data: payload}
	align := func(n int) error {
		for c.off%n != 0 {
			if c.off >= len(payload) || payload[c.off] != alignByte {
				return errors.New("invalid debug section padding")
			}
			c.off++
		}
		return nil
	}
	count := func(size int) (int, error) {
		n, err := c.uint()
		if err != nil || n > uint64(len(payload)) {
			return 0, errors.New("invalid debug section count")
		}
		if err := align(size); err != nil {
			return 0, err
		}
		if int(n)*size > len(payload)-c.off {
			return 0, errors.New("debug section table exceeds section")
		}
		return int(n), nil
	}
	nfuncs, err := count(4)
	if err != nil {
		return err
	}
	starts := make([]int, nfuncs)
	for i := range starts {
		starts[i] = int(binary.LittleEndian.Uint32(payload[c.off:]))
		c.off += 4
	}
	nids, err := count(8)
	if err != nil {
		return err
	}
	ids := make([]uint64, nids)
	for i := range ids {
		ids[i] = binary.LittleEndian.Uint64(payload[c.off:])
		c.off += 8
	}
	nattrs, err := count(4)
	if err != nil {
		return err
	}
	offs := make([]int, nattrs+1)
	for i := range nattrs {
		offs[i] = int(binary.LittleEndian.Uint32(payload[c.off:]))
		c.off += 4
	}
	data := payload[c.off:]
	offs[nattrs] = len(data)
	for i := range nattrs {
		if offs[i] > offs[i+1] {
			return errors.New("debug attribute offsets out of order")
		}
	}

	// field reads the fields of attribute id, which must have the tag.
	field := func(id uint64, tag uint64, n int) ([]uint64, error) {
		if id == 0 || id > uint64(nattrs) {
			return nil, fmt.Errorf("debug attribute index %d out of range", id)
		}
		a := astCursor{data: data[offs[id-1]:offs[id]]}
		got, err := a.uint()
		if err != nil {
			return nil, errors.New("truncated debug attribute")
		}
		if got != tag {
			if got > debugCallSite {
				return nil, fmt.Errorf("unknown debug attribute tag %d", got)
			}
			return nil, astUnsupported("debug attribute tag %d where %d is expected", got, tag)
		}
		f := make([]uint64, n)
		for i := range f {
			if f[i], err = a.uint(); err != nil {
				return nil, errors.New("truncated debug attribute")
			}
		}
		if a.off != len(a.data) {
			return nil, errors.New("trailing bytes in debug attribute")
		}
		return f, nil
	}
	str := func(i uint64) (string, error) {
		if i >= uint64(len(bm.Strings)) {
			return "", errors.New("debug string index out of range")
		}
		return bm.Strings[i], nil
	}
	// location reads the di_loc id and returns it with its subprogram.
	location := func(id uint64) (Location, uint64, error) {
		f, err := field(id, debugLoc, 4)
		if err != nil {
			return Location{}, 0, err
		}
		file, err := str(f[1])
		if err != nil {
			return Location{}, 0, err
		}
		if f[2] > 1<<31 || f[3] > 1<<31 {
			return Location{}, 0, errors.New("debug line or column out of range")
		}
		return Location{File: file, Line: int(f[2]), Column: int(f[3])}, f[0], nil
	}

	for _, fn := range bm.Functions {
		if fn.LocIndex == 0 {
			continue
		}
		if fn.LocIndex > nfuncs {
			return fmt.Errorf("function %s location index %d out of range", fn.Name, fn.LocIndex)
		}
		start, end := starts[fn.LocIndex-1], nids
		if fn.LocIndex < nfuncs {
			end = starts[fn.LocIndex]
		}
		if start > end || end > nids {
			return errors.New("debug index offsets out of order")
		}
		list := ids[start:end]
		if fn.BodyDecodeError != nil {
			continue
		}
		ops := (&Function{Operations: fn.Operations}).AllOperations()
		if len(list) != 1+len(ops) {
			return fmt.Errorf("function %s has %d operations and %d locations", fn.Name, len(ops), len(list)-1)
		}
		var scope uint64
		if list[0] != 0 {
			if fn.Loc, scope, err = location(list[0]); err != nil {
				return err
			}
			nfields := 6
			if versionAtLeast(bm.Version, subprogramFlagsVersion) {
				nfields = 7
			}
			sp, err := field(scope, debugSubprogram, nfields)
			if err != nil {
				return err
			}
			if nfields == 7 && sp[6] != 0 {
				return astUnsupported("debug subprogram flags %#x", sp[6])
			}
			if _, err := field(sp[0], debugFile, 2); err != nil {
				return err
			}
			if _, err := field(sp[4], debugCompileUnit, 1); err != nil {
				return err
			}
			name, err := str(sp[2])
			if err != nil {
				return err
			}
			linkage, err := str(sp[3])
			if err != nil {
				return err
			}
			if linkage != fn.Name {
				return fmt.Errorf("function %s has the debug linkage name %s", fn.Name, linkage)
			}
			if name != fn.Name {
				fn.Loc.Scope = name
			}
		}
		for i, op := range ops {
			if list[1+i] == 0 {
				continue
			}
			var s uint64
			if op.Loc, s, err = location(list[1+i]); err != nil {
				return err
			}
			if s != scope {
				return astUnsupported("operation location in another scope than its function")
			}
		}
	}
	return nil
}
