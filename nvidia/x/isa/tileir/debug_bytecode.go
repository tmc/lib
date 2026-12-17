package tileir

import (
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"path"
	"slices"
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
// The decoder also understands lexical blocks and inlined calls. The
// dialect verifier (CudaTile.cpp:1330-1440) walks the outermost caller's
// lexical scopes to compare its subprogram with the function's. The AST
// cannot preserve these richer scopes, but the original bytecode can.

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
	attrs     [][]byte          // encoded attributes; attribute i has index i+1
	index     map[string]uint64 // index of an attribute, by its encoding
	funcs     [][]uint64        // for each function with a location: its attribute index, then one per operation
	scopeName string            // subprogram name of the current function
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
	if uint64(loc.Line) > math.MaxUint32 || uint64(loc.Column) > math.MaxUint32 {
		return 0, astUnsupported("function %s debug line or column out of range", fn.Name)
	}
	name := loc.Scope
	if name == "" {
		name = fn.Name
	}
	bm.debugVersion = bm.Version
	d.scopeName = name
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
	if err := checkLocationRef(e.locations, op.LocRef, op.Loc); err != nil {
		return err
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
		if uint64(op.Loc.Line) > math.MaxUint32 || uint64(op.Loc.Column) > math.MaxUint32 {
			return astUnsupported("%s debug line or column out of range", op.OpCode)
		}
		if op.Loc.Scope != "" && op.Loc.Scope != e.bm.debug.scopeName {
			return astUnsupported("%s scope %q does not match function scope %q", op.OpCode, op.Loc.Scope, e.bm.debug.scopeName)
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
		if int(n) > (len(payload)-c.off)/size {
			return 0, errors.New("debug section table exceeds section")
		}
		return int(n), nil
	}
	nfuncs, err := count(4)
	if err != nil {
		return err
	}
	starts := make([]int, nfuncs+1)
	for i := range nfuncs {
		starts[i] = int(binary.LittleEndian.Uint32(payload[c.off:]))
		c.off += 4
	}
	nids, err := count(8)
	if err != nil {
		return err
	}
	starts[nfuncs] = nids
	if !validDebugOffsets(starts) {
		return errors.New("invalid debug index offsets")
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
	if !validDebugOffsets(offs) {
		return errors.New("invalid debug attribute offsets")
	}

	d := &debugReader{
		bm: bm, data: data, offsets: offs,
		cache: map[uint64]*debugRecord{0: {tag: debugUnknown, frames: 1}},
	}
	for _, fn := range bm.Functions {
		if fn.LocIndex == 0 {
			continue
		}
		if fn.LocIndex < 0 || fn.LocIndex > nfuncs {
			return fmt.Errorf("function %s location index %d out of range", fn.Name, fn.LocIndex)
		}
		start, end := starts[fn.LocIndex-1], starts[fn.LocIndex]
		if err := d.function(fn, ids[start:end]); err != nil {
			return fmt.Errorf("function %s: %w", fn.Name, err)
		}
	}
	if d.rich {
		return errDebugMetadata
	}
	return nil
}

// The last offset is the table length. Each function has at least its
// own location index and each attribute has at least a tag.
func validDebugOffsets(offsets []int) bool {
	if offsets[0] != 0 {
		return false
	}
	for i := 1; i < len(offsets); i++ {
		if offsets[i] <= offsets[i-1] {
			return false
		}
	}
	return true
}

// errDebugMetadata distinguishes a verified debug section that only the
// raw codec can preserve from unsupported or malformed module metadata.
var errDebugMetadata = astUnsupported("debug scopes cannot be represented by a single source location")

// A debugRecord is one resolved attribute. The subprogram of a call site
// is the one enclosing its outermost caller, not the inlined callee.
type debugRecord struct {
	tag                      uint64
	name, directory, linkage string
	file, subprogram         *debugRecord
	line, scopeLine          uint64
	lexical                  bool
	loc                      Location
	callee, caller           *debugRecord
	frames                   int
}

// SourceLocations returns the source coordinates of an operation of fn,
// starting with the inlined callee and ending with its outermost caller.
// An unknown frame is a zero [Location]. An operation without debug
// information has no frames.
func (fn *BytecodeFunction) SourceLocations(op *Operation) []Location {
	if fn == nil || op == nil {
		return nil
	}
	if site := fn.debugLocations[op]; site != nil {
		return site.appendLocations(make([]Location, 0, site.frames))
	}
	loc := op.Loc
	if loc == (Location{}) {
		return nil
	}
	if loc.Scope == "" {
		loc.Scope = fn.Loc.Scope
		if loc.Scope == "" {
			loc.Scope = fn.Name
		}
	}
	return []Location{loc}
}

// A function, lexical block or inlined frame can name a file relative
// to its DIFile.
func (r *debugRecord) frame() Location {
	loc := r.loc
	if f := r.file; f != nil && f.directory != "" && loc.File == f.name && path.Base(loc.File) == loc.File {
		loc.File = path.Join(f.directory, loc.File)
	}
	return loc
}

func (r *debugRecord) appendLocations(dst []Location) []Location {
	if r.tag != debugCallSite {
		return append(dst, r.frame())
	}
	dst = r.callee.appendLocations(dst)
	return r.caller.appendLocations(dst)
}

type debugReader struct {
	bm      *BytecodeModule
	data    []byte
	offsets []int
	cache   map[uint64]*debugRecord
	depth   int
	rich    bool
}

func (d *debugReader) function(fn *BytecodeFunction, ids []uint64) error {
	f, err := d.get(ids[0], debugLoc, debugUnknown)
	if err != nil {
		return err
	}
	if f.lexical {
		return errors.New("function location has a lexical block scope")
	}
	if sp := f.subprogram; sp != nil {
		if sp.linkage != fn.Name {
			return fmt.Errorf("debug linkage name is %s", sp.linkage)
		}
		fn.Loc = f.frame()
		if sp.name == fn.Name {
			fn.Loc.Scope = ""
		}
		dir, base := path.Split(f.loc.File)
		if sp.file.name != base || path.Clean(sp.file.directory) != path.Clean(dir) ||
			sp.line != uint64(fn.Loc.Line) || sp.scopeLine != sp.line {
			d.rich = true
		}
	}
	ops := (&Function{Operations: fn.Operations}).AllOperations()
	if fn.BodyDecodeError == nil && len(ids)-1 != len(ops) {
		return fmt.Errorf("%d operations and %d locations", len(ops), len(ids)-1)
	}
	for i, id := range ids[1:] {
		if id == 0 {
			continue
		}
		r, err := d.get(id, debugLoc, debugCallSite, debugUnknown)
		if err != nil {
			return err
		}
		if r.subprogram != nil && r.subprogram != f.subprogram {
			return errors.New("operation location in another scope than its function")
		}
		if fn.BodyDecodeError != nil {
			continue
		}
		op := ops[i]
		op.Loc = r.loc
		if r.tag == debugCallSite || r.lexical {
			if fn.debugLocations == nil {
				fn.debugLocations = make(map[*Operation]*debugRecord)
			}
			fn.debugLocations[op] = r
			op.Loc = r.frame()
		} else {
			// Ordinary operations inherit the function's directory
			// only when the two raw filenames are identical.
			if op.Loc.File == f.loc.File {
				op.Loc.File = fn.Loc.File
			}
			op.Loc.Scope = ""
		}
	}
	return nil
}

// Bound both the descent through attributes and the expanded stack.
// A call site may refer to the same nested call site on both sides.
const maxDebugFrames = 1024

func (d *debugReader) get(id uint64, tags ...uint64) (*debugRecord, error) {
	if id >= uint64(len(d.offsets)) {
		return nil, fmt.Errorf("debug attribute index %d out of range", id)
	}
	r, seen := d.cache[id]
	if !seen {
		if d.depth >= maxDebugFrames {
			return nil, errors.New("debug attribute nesting too deep")
		}
		d.cache[id] = nil // visiting
		d.depth++
		var err error
		r, err = d.read(d.data[d.offsets[id-1]:d.offsets[id]])
		d.depth--
		if err != nil {
			return nil, fmt.Errorf("debug attribute %d: %w", id, err)
		}
		d.cache[id] = r
	} else if r == nil {
		return nil, fmt.Errorf("cycle at debug attribute %d", id)
	}
	if !slices.Contains(tags, r.tag) {
		return nil, fmt.Errorf("debug attribute tag %d where %d is expected", r.tag, tags[0])
	}
	return r, nil
}

func (d *debugReader) str(i uint64) (string, error) {
	if i >= uint64(len(d.bm.Strings)) {
		return "", errors.New("debug string index out of range")
	}
	return d.bm.Strings[i], nil
}

func (d *debugReader) read(data []byte) (*debugRecord, error) {
	c := astCursor{data: data}
	tag, err := c.uint()
	if err != nil {
		return nil, errors.New("truncated debug attribute")
	}
	// BytecodeWriter.cpp:939-1034, in DebugTag order. Subprogram
	// flags are a required seventh field starting at version 13.5.
	counts := [...]int{0, 1, 2, 4, 4, 6, 2}
	if tag >= uint64(len(counts)) {
		return nil, fmt.Errorf("unknown debug attribute tag %d", tag)
	}
	n := counts[tag]
	if tag == debugSubprogram && versionAtLeast(d.bm.Version, subprogramFlagsVersion) {
		n++
	}
	var f [7]uint64
	for i := range n {
		if f[i], err = c.uint(); err != nil {
			return nil, errors.New("truncated debug attribute")
		}
	}
	if c.off != len(data) {
		return nil, errors.New("trailing bytes in debug attribute")
	}
	r := &debugRecord{tag: tag}
	switch tag {
	case debugUnknown:
		r.frames = 1
	case debugFile:
		if r.name, err = d.str(f[0]); err != nil {
			return nil, err
		}
		if r.directory, err = d.str(f[1]); err != nil {
			return nil, err
		}
	case debugCompileUnit:
		if r.file, err = d.get(f[0], debugFile); err != nil {
			return nil, err
		}
	case debugSubprogram:
		if r.file, err = d.get(f[0], debugFile); err != nil {
			return nil, err
		}
		if r.name, err = d.str(f[2]); err != nil {
			return nil, err
		}
		if r.linkage, err = d.str(f[3]); err != nil {
			return nil, err
		}
		unit, err := d.get(f[4], debugCompileUnit)
		if err != nil {
			return nil, err
		}
		if f[1] > math.MaxUint32 || f[5] > math.MaxUint32 {
			return nil, errors.New("debug subprogram line out of range")
		}
		if f[6] > 1 {
			return nil, fmt.Errorf("unknown debug subprogram flags %#x", f[6])
		}
		if f[6] == 1 || r.file != unit.file {
			d.rich = true // declaration, or a separate compilation file
		}
		r.line, r.scopeLine = f[1], f[5]
		r.subprogram = r
	case debugLexicalBlock, debugLoc:
		scope, err := d.get(f[0], debugSubprogram, debugLexicalBlock)
		if err != nil {
			return nil, err
		}
		if f[2] > math.MaxUint32 || f[3] > math.MaxUint32 || f[2] > math.MaxInt || f[3] > math.MaxInt {
			return nil, errors.New("debug line or column out of range")
		}
		r.subprogram = scope.subprogram
		if tag == debugLexicalBlock {
			d.rich = true
			if r.file, err = d.get(f[1], debugFile); err != nil {
				return nil, err
			}
			break
		}
		file, err := d.str(f[1])
		if err != nil {
			return nil, err
		}
		if file == "" || f[2] == 0 {
			return nil, errors.New("debug location has no file or line")
		}
		r.lexical = scope.tag == debugLexicalBlock
		r.file = scope.file
		r.loc = Location{File: file, Line: int(f[2]), Column: int(f[3]), Scope: r.subprogram.name}
		r.frames = 1
	case debugCallSite:
		d.rich = true
		if r.callee, err = d.get(f[0], debugLoc, debugCallSite, debugUnknown); err != nil {
			return nil, err
		}
		if r.caller, err = d.get(f[1], debugLoc, debugCallSite, debugUnknown); err != nil {
			return nil, err
		}
		r.frames = r.callee.frames + r.caller.frames
		if r.frames > maxDebugFrames {
			return nil, errors.New("too many inline debug frames")
		}
		r.loc = r.callee.frame()
		r.subprogram = r.caller.subprogram
	}
	return r, nil
}
