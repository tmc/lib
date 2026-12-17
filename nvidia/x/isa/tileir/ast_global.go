package tileir

import (
	"errors"
	"fmt"
	"regexp"
	"slices"
	"strconv"
	"strings"
)

// globalFlagsVersion is the first version whose global section holds the
// symbol visibility and the constant flag of a global
// (BytecodeWriter.cpp:1793-1813).
var globalFlagsVersion = BytecodeVersion{Major: 13, Minor: 3}

// A symbol in the textual IR is @ followed by a suffix-id or string
// literal. The bytecode string table stores the name without quotes.
var bareSymbol = regexp.MustCompile(`^([0-9]+|[A-Za-z_$.-][A-Za-z0-9_$.-]*)$`)

func symbolName(ref string) (string, bool) {
	s, ok := strings.CutPrefix(ref, "@")
	if !ok {
		return "", false
	}
	if strings.HasPrefix(s, "\"") {
		name, err := strconv.Unquote(s)
		return name, err == nil && name != ""
	}
	return s, bareSymbol.MatchString(s)
}

func symbolSuffix(name string) string {
	if bareSymbol.MatchString(name) {
		return name
	}
	return strconv.Quote(name)
}

// String returns g as a line of a printed module, without indentation.
func (g *Global) String() string {
	var attrs []string
	if g.Alignment != 0 {
		attrs = append(attrs, fmt.Sprintf("alignment = %d", g.Alignment))
	}
	if g.Constant {
		attrs = append(attrs, "constant")
	}
	if g.Private {
		attrs = append(attrs, "symbol_visibility = private")
	}
	attrs = append(attrs, "value = "+g.Value)
	typ := g.Type
	if g.TypeVal != nil {
		typ = g.TypeVal.String()
	}
	return fmt.Sprintf("cuda_tile.global @%s {%s} : %s", g.Name, strings.Join(attrs, ", "), typ)
}

// parseGlobal parses line, a global as [Global.String] prints it.
func parseGlobal(line string) (*Global, error) {
	rest := strings.TrimSpace(strings.TrimPrefix(line, "cuda_tile.global"))
	colon := findTopLevelColon(rest)
	if colon < 0 {
		return nil, errors.New("global has no type")
	}
	head := strings.TrimSpace(rest[:colon])
	var ref, dict string
	if strings.HasPrefix(head, "@\"") {
		q, err := strconv.QuotedPrefix(head[1:])
		if err != nil {
			return nil, fmt.Errorf("global symbol: %w", err)
		}
		ref, dict = "@"+q, head[1+len(q):]
	} else {
		ref, dict, _ = strings.Cut(head, " ")
	}
	name, ok := symbolName(ref)
	if !ok {
		return nil, fmt.Errorf("global symbol %q is not @name", ref)
	}
	attrs, err := astAttributes(dict)
	if err != nil {
		return nil, fmt.Errorf("global %s: %w", name, err)
	}
	g := &Global{Name: symbolSuffix(name), Type: strings.TrimSpace(rest[colon+1:])}
	if t, err := ParseType(g.Type); err == nil {
		g.TypeVal = t
	}
	for k, v := range attrs {
		switch k {
		case "alignment":
			if g.Alignment, err = strconv.ParseInt(v, 10, 64); err != nil {
				return nil, fmt.Errorf("global %s: alignment %q", name, v)
			}
		case "constant":
			if v != "unit" {
				return nil, fmt.Errorf("global %s: constant = %s", name, v)
			}
			g.Constant = true
		case "symbol_visibility":
			if v != "public" && v != "private" {
				return nil, fmt.Errorf("global %s: symbol_visibility %q", name, v)
			}
			g.Private = v == "private"
		case "value":
			g.Value = v
		default:
			return nil, fmt.Errorf("global %s: unknown attribute %q", name, k)
		}
	}
	if g.Value == "" {
		return nil, fmt.Errorf("global %s has no value", name)
	}
	return g, nil
}

// addGlobals adds globals to bm and their symbols to names, which holds
// those of the module. encodeGlobalSection refuses what the version of
// the file cannot hold, which is every global before 13.3: a global is
// constant.
func (bm *BytecodeModule) addGlobals(globals []*Global, names map[string]bool) error {
	for _, g := range globals {
		if g == nil {
			return astUnsupported("nil global")
		}
		name, ok := symbolName("@" + g.Name)
		if !ok || names[name] {
			return astUnsupported("nil, unnamed, or duplicate global")
		}
		names[name] = true
		t, err := astType(g.TypeVal, g.Type)
		if err != nil {
			return err
		}
		// GlobalOp::verify (CudaTile.cpp:3576-3585), and the dimension
		// of a tile is a power of two, which tileiras 13.5 checks of the
		// type of a global as it reads the type section.
		tile, ok := t.(*TileType)
		if !ok || len(tile.Shape) != 1 {
			return astUnsupported("global @%s has type %s, not a rank-one tile", g.Name, t)
		}
		if !encodableWidth(tile.Shape) {
			return astUnsupported("global @%s has type %s; the dimension of a tile is a power of two", g.Name, t)
		}
		if _, err := numericResult(tile); err != nil {
			return err
		}
		// A kernel that stores to a global races every other block
		// of the launch, and every later launch of the module, which
		// sees what the last left there.
		if !g.Constant {
			return astUnsupported("global @%s is mutable; only a constant global is supported", g.Name)
		}
		if g.Alignment < 0 || g.Alignment&(g.Alignment-1) != 0 {
			return astUnsupported("global @%s alignment %d is not a power of two", g.Name, g.Alignment)
		}
		index, err := constantIndex(bm, tile, g.Value)
		if err != nil {
			return fmt.Errorf("global @%s: %w", g.Name, err)
		}
		bm.Globals = append(bm.Globals, &BytecodeGlobal{
			SymbolName:    name,
			Type:          tile,
			TypeIndex:     registerType(&bm.Types, tile),
			ConstantIndex: index,
			Value:         g.Value,
			Alignment:     uint64(g.Alignment),
			Constant:      g.Constant,
			Private:       g.Private,
		})
		registerString(&bm.Strings, name)
	}
	return nil
}

// checkGetGlobal checks that get_global names a global of bm and returns
// a pointer to its elements (CudaTile.cpp:3591-3608).
func checkGetGlobal(bm *BytecodeModule, symbol string, result Type) error {
	name, _ := symbolName(symbol)
	i := slices.IndexFunc(bm.Globals, func(g *BytecodeGlobal) bool { return g.SymbolName == name })
	if i < 0 {
		return astUnsupported("get_global %s names no global of the module", symbol)
	}
	g := bm.Globals[i]
	t, _ := result.(*TileType)
	p, _ := t.ElementType.(*PointerType)
	if want := g.Type.(*TileType).ElementType; p.Pointee.String() != want.String() {
		return astUnsupported("get_global %s returns a pointer to %s, not to %s", symbol, p.Pointee, want)
	}
	return nil
}

// encodeGlobalSection returns the payload of the global section of bm,
// written as a file of the given version holds it
// (BytecodeWriter.cpp:1774-1850).
func encodeGlobalSection(bm *BytecodeModule, version BytecodeVersion) ([]byte, error) {
	b := appendVarInt(nil, uint64(len(bm.Globals)))
	for _, g := range bm.Globals {
		name := slices.Index(bm.Strings, g.SymbolName)
		if name < 0 {
			return nil, fmt.Errorf("tileir: global @%s is not in the string table", g.SymbolName)
		}
		b = appendVarInt(b, uint64(name))
		b = appendVarInt(b, uint64(g.TypeIndex))
		b = appendVarInt(b, uint64(g.ConstantIndex))
		b = appendVarInt(b, g.Alignment)
		if !versionAtLeast(version, globalFlagsVersion) {
			if g.Constant || g.Private {
				return nil, astUnsupported("global @%s is constant or private, which requires bytecode version %s, writing %s", g.SymbolName, globalFlagsVersion, version)
			}
			continue
		}
		b = appendVarInt(b, uint64(b2u(g.Private)))
		b = appendVarInt(b, uint64(b2u(g.Constant)))
	}
	return b, nil
}

// parseGlobalSection parses the payload of a global section of a file of
// the given version (BytecodeReader.cpp:2868-2945).
func parseGlobalSection(payload []byte, strs []string, types []Type, constants [][]byte, version BytecodeVersion) ([]*BytecodeGlobal, error) {
	c := astCursor{data: payload}
	count, err := c.uint()
	if err != nil || count > uint64(len(payload)) {
		return nil, errors.New("invalid global count")
	}
	fields := 4
	if versionAtLeast(version, globalFlagsVersion) {
		fields = 6
	}
	d := &astDecoder{constants: constants, version: version}
	var globals []*BytecodeGlobal
	for range count {
		var f [6]uint64
		for i := range fields {
			if f[i], err = c.uint(); err != nil {
				return nil, errors.New("truncated global")
			}
		}
		if f[0] >= uint64(len(strs)) || strs[f[0]] == "" {
			return nil, errors.New("invalid global name index")
		}
		if f[1] >= uint64(len(types)) {
			return nil, errors.New("invalid global type index")
		}
		if f[4] > 1 || f[5] > 1 {
			return nil, errors.New("invalid global visibility or constant flag")
		}
		tile, ok := types[f[1]].(*TileType)
		if !ok || len(tile.Shape) != 1 {
			return nil, fmt.Errorf("global @%s has type %s, not a rank-one tile", strs[f[0]], types[f[1]])
		}
		value, err := d.constantAttr(f[2], tile)
		if err != nil {
			return nil, fmt.Errorf("global @%s: %w", strs[f[0]], err)
		}
		globals = append(globals, &BytecodeGlobal{
			SymbolName:    strs[f[0]],
			TypeIndex:     int(f[1]),
			Type:          tile,
			ConstantIndex: int(f[2]),
			Value:         strings.TrimPrefix(value, "value = "),
			Alignment:     f[3],
			Private:       f[4] == 1,
			Constant:      f[5] == 1,
		})
	}
	if c.off != len(payload) {
		return nil, errors.New("trailing bytes in global section")
	}
	return globals, nil
}

// moduleGlobals returns the globals of bm as a Module holds them.
func moduleGlobals(bm *BytecodeModule) []*Global {
	var globals []*Global
	for _, g := range bm.Globals {
		globals = append(globals, &Global{
			Name:      symbolSuffix(g.SymbolName),
			Type:      g.Type.String(),
			TypeVal:   g.Type,
			Value:     g.Value,
			Alignment: int64(g.Alignment),
			Constant:  g.Constant,
			Private:   g.Private,
		})
	}
	return globals
}
