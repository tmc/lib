// Command gensasstables compiles extracted SASS instruction tables from a
// local sassgen cache directory into compact numeric Go tables for package sass.
//
// No FORMAT strings, CONDITIONS expressions, or condition prose are emitted.
package main

import (
	"bufio"
	"bytes"
	"encoding/binary"
	"encoding/json"
	"flag"
	"fmt"
	"go/format"
	"io"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strconv"
	"strings"
)

type manifest struct {
	Toolkit        string            `json:"toolkit"`
	NvdisasmSHA256 string            `json:"nvdisasm_sha256"`
	Targets        map[string]string `json:"targets"`
}

type rawEnum struct {
	name string
	val  int64
}

type rawRow struct {
	in  []string
	out uint64
}

type rawRange struct {
	hi, lo int
}

type rawField struct {
	name   string
	width  int
	ranges []rawRange
	val    string
}

type rawOpcode struct {
	name string
	val  uint64
	pipe bool
}

type rawClass struct {
	name       string
	alternate  bool
	format     string
	predicates map[string]string
	opcodes    []rawOpcode
	fields     []rawField
}

type rawFile struct {
	arch    string
	enums   map[string][]rawEnum
	tables  map[string][]rawRow
	classes []*rawClass
}

var (
	bitsRE       = regexp.MustCompile(`^BITS_(\d+)_((?:\d+_\d+_)+)([A-Za-z_][\w.]*)$`)
	opcodeRE     = regexp.MustCompile(`^(\S+)\s*=\s*0b([01]+)\s*;$`)
	kvRE         = regexp.MustCompile(`^(\S+)\s*=\s*(.*?)\s*;?$`)
	enumRange2RE = regexp.MustCompile(`^"?([A-Za-z0-9_.]+)\((\d+)\.\.(\d+)\)"?\s*=\s*\((\d+)\.\.(\d+)\)\*?$`)
	enumRange1RE = regexp.MustCompile(`^"?([A-Za-z0-9_.]+)\((\d+)\.\.(\d+)\)"?\*?$`)
	enumRE       = regexp.MustCompile(`^"?([^"=*]+?)"?\s*\*?\s*(?:=\s*(-?\w+))?\*?$`)
	headRE       = regexp.MustCompile(`^(ALTERNATE )?CLASS "([^"]+)"`)
	slotTokRE    = regexp.MustCompile(`(/?)([A-Za-z_][\w.]*)(?:\(([^)]*)\))?(\*?):([A-Za-z_][\w.]*)(\*?)`)
	immArgRE     = regexp.MustCompile(`^(\d+)(?:/(-?(?:0x[0-9a-fA-F]+|\d+))(\*?))?\*?$`)
	tableCallRE  = regexp.MustCompile(`^(TABLES_\w+)\(([^)]*)\)$`)
	convFloatRE  = regexp.MustCompile(`^([A-Za-z_][\w.]*)\s+convertFloatType\((.+)\)$`)
	eqClauseRE   = regexp.MustCompile("^([A-Za-z_][\\w.]*)\\s*==\\s*`?([A-Za-z_]\\w*)@\"?([A-Za-z0-9_.]+)\"?$")
)

func main() {
	defaultCache := os.Getenv("SASSGEN_CACHE")
	if defaultCache == "" {
		if home, err := os.UserHomeDir(); err == nil {
			defaultCache = filepath.Join(home, "go", "src", "github.com", "tmc", "sassgen", "cache", "13.5")
		}
	}
	cacheDir := flag.String("cache", defaultCache, "path to sassgen cache/<toolkit> directory")
	outDir := flag.String("out", ".", "output directory for isa_sm*.gen.go or isa_sm*.bin")
	targetsFlag := flag.String("targets", "SM90,SM100,SM120", "comma-separated SM targets")
	formatFlag := flag.String("format", "go", "output format: go or bin")
	flag.Parse()

	if err := runWithFormat(*cacheDir, *outDir, *formatFlag, strings.Split(*targetsFlag, ",")); err != nil {
		fmt.Fprintf(os.Stderr, "gensasstables: %v\n", err)
		os.Exit(1)
	}
}

func run(cacheDir, outDir string, targets []string) error {
	return runWithFormat(cacheDir, outDir, "go", targets)
}

func runWithFormat(cacheDir, outDir, outFormat string, targets []string) error {
	if outFormat != "go" && outFormat != "bin" {
		return fmt.Errorf("unsupported -format %q (want go or bin)", outFormat)
	}
	mbytes, err := os.ReadFile(filepath.Join(cacheDir, "manifest.json"))
	if err != nil {
		return fmt.Errorf("read manifest: %w", err)
	}
	var man manifest
	if err := json.Unmarshal(mbytes, &man); err != nil {
		return fmt.Errorf("parse manifest: %w", err)
	}
	if err := os.MkdirAll(outDir, 0o755); err != nil {
		return fmt.Errorf("mkdir %s: %w", outDir, err)
	}
	for _, sm := range targets {
		sm = strings.TrimSpace(sm)
		if sm == "" {
			continue
		}
		fn, ok := man.Targets[sm]
		if !ok {
			return fmt.Errorf("target %s missing in %s/manifest.json", sm, cacheDir)
		}
		fh, err := os.Open(filepath.Join(cacheDir, fn))
		if err != nil {
			return fmt.Errorf("open %s: %w", fn, err)
		}
		rf, err := parseDescriptor(fh)
		fh.Close()
		if err != nil {
			return fmt.Errorf("parse %s: %w", fn, err)
		}
		src, err := generateArch(sm, man.Toolkit, man.NvdisasmSHA256, outFormat, rf)
		if err != nil {
			return fmt.Errorf("compile %s: %w", sm, err)
		}
		outName := "isa_" + strings.ToLower(sm) + ".gen.go"
		if outFormat == "bin" {
			outName = "isa_" + strings.ToLower(sm) + ".bin"
		}
		if err := os.WriteFile(filepath.Join(outDir, outName), src, 0o644); err != nil {
			return fmt.Errorf("write %s: %w", outName, err)
		}
	}
	return nil
}

func parseDescriptor(r io.Reader) (*rawFile, error) {
	rf := &rawFile{
		enums:  make(map[string][]rawEnum),
		tables: make(map[string][]rawRow),
	}
	sc := bufio.NewScanner(r)
	sc.Buffer(make([]byte, 1<<20), 1<<24)

	var (
		section string
		cls     *rawClass
		table   string
		stmt    strings.Builder
		lineno  int
	)
	type deferredConcat struct {
		name  string
		parts []string
	}
	var deferredConcats []deferredConcat

	flushEnum := func() {
		s := strings.TrimSpace(stmt.String())
		stmt.Reset()
		if s == "" {
			return
		}
		name, rest, ok := strings.Cut(s, " ")
		if !ok {
			return
		}
		rest = strings.TrimSpace(rest)
		if strings.HasPrefix(rest, "=") {
			var parts []string
			for _, p := range strings.Split(strings.TrimPrefix(rest, "="), "+") {
				if p = strings.TrimSpace(p); p != "" {
					parts = append(parts, p)
				}
			}
			if len(parts) > 0 {
				deferredConcats = append(deferredConcats, deferredConcat{name: name, parts: parts})
			}
			return
		}
		var vals []rawEnum
		next := int64(0)
		for _, item := range strings.Split(rest, ",") {
			item = strings.TrimSpace(item)
			if item == "" {
				continue
			}
			if m := enumRange2RE.FindStringSubmatch(item); m != nil {
				a, _ := strconv.ParseInt(m[2], 0, 64)
				b, _ := strconv.ParseInt(m[3], 0, 64)
				c, _ := strconv.ParseInt(m[4], 0, 64)
				for i := int64(0); a+i <= b; i++ {
					vals = append(vals, rawEnum{name: fmt.Sprintf("%s%d", m[1], a+i), val: c + i})
				}
				next = c + (b - a) + 1
				continue
			}
			if m := enumRange1RE.FindStringSubmatch(item); m != nil {
				a, _ := strconv.ParseInt(m[2], 0, 64)
				b, _ := strconv.ParseInt(m[3], 0, 64)
				for i := int64(0); a+i <= b; i++ {
					vals = append(vals, rawEnum{name: fmt.Sprintf("%s%d", m[1], a+i), val: next})
					next++
				}
				continue
			}
			m := enumRE.FindStringSubmatch(item)
			if m == nil {
				continue
			}
			v := next
			if m[2] != "" {
				if n, err := strconv.ParseInt(m[2], 0, 64); err == nil {
					v = n
				}
			}
			vals = append(vals, rawEnum{name: strings.TrimSpace(m[1]), val: v})
			next = v + 1
		}
		if len(vals) > 0 {
			rf.enums[name] = vals
		}
	}

	for sc.Scan() {
		lineno++
		line := strings.TrimSpace(sc.Text())
		if m := headRE.FindStringSubmatch(line); m != nil {
			if section == "REGISTERS" {
				flushEnum()
			}
			cls = &rawClass{
				name:       m[2],
				alternate:  m[1] != "",
				predicates: make(map[string]string),
			}
			rf.classes = append(rf.classes, cls)
			section = "FORMAT"
			continue
		}
		if cls == nil {
			switch line {
			case "PARAMETERS", "CONSTANTS", "REGISTERS", "TABLES", "OPERATION PROPERTIES", "OPERATION PREDICATES", "NOP_ENCODING":
				if section == "REGISTERS" {
					flushEnum()
				}
				section = line
				table = ""
				continue
			}
			if strings.HasPrefix(line, "ARCHITECTURE ") {
				rf.arch = strings.Trim(strings.TrimPrefix(line, "ARCHITECTURE "), `"`)
				continue
			}
			switch section {
			case "REGISTERS":
				if line == "" {
					continue
				}
				stmt.WriteString(line)
				stmt.WriteByte(' ')
				if strings.HasSuffix(line, ";") {
					s := strings.TrimSuffix(strings.TrimSpace(stmt.String()), ";")
					stmt.Reset()
					stmt.WriteString(s)
					flushEnum()
				}
			case "TABLES":
				if line == "" {
					continue
				}
				in, out, ok := strings.Cut(line, "->")
				if !ok {
					table = strings.Fields(line)[0]
					continue
				}
				if table != "" {
					outStr := strings.TrimSpace(strings.TrimSuffix(strings.TrimSpace(out), ";"))
					ov, err := strconv.ParseUint(outStr, 0, 64)
					if err != nil {
						continue
					}
					rf.tables[table] = append(rf.tables[table], rawRow{
						in:  strings.Fields(in),
						out: ov,
					})
				}
			}
			continue
		}
		switch line {
		case "CONDITIONS", "PROPERTIES", "PREDICATES", "OPCODES", "ENCODING":
			section = line
			continue
		}
		if line == "" {
			continue
		}
		switch section {
		case "FORMAT":
			if strings.HasPrefix(line, "FORMAT_ALIAS ") || strings.HasPrefix(line, "REMAP ") {
				continue
			}
			if cls.format != "" {
				cls.format += " "
			}
			cls.format += strings.TrimPrefix(line, "FORMAT ")
		case "PREDICATES":
			if m := kvRE.FindStringSubmatch(line); m != nil {
				cls.predicates[m[1]] = strings.TrimSpace(m[2])
			}
		case "OPCODES":
			if m := opcodeRE.FindStringSubmatch(line); m != nil {
				v, err := strconv.ParseUint(m[2], 2, 64)
				if err != nil {
					return nil, fmt.Errorf("line %d: opcode %s: %w", lineno, m[1], err)
				}
				cls.opcodes = append(cls.opcodes, rawOpcode{
					name: m[1],
					val:  v,
					pipe: strings.HasSuffix(m[1], "pipe"),
				})
			}
		case "ENCODING":
			cls.fields = append(cls.fields, parseRawFields(line)...)
		}
	}
	if err := sc.Err(); err != nil {
		return nil, err
	}
	if section == "REGISTERS" {
		flushEnum()
	}
	for _, dc := range deferredConcats {
		var combined []rawEnum
		for _, p := range dc.parts {
			combined = append(combined, rf.enums[p]...)
		}
		if len(combined) > 0 {
			rf.enums[dc.name] = combined
		}
	}
	return rf, nil
}

func parseRawFields(line string) []rawField {
	line = strings.TrimSuffix(strings.TrimSpace(line), ";")
	lhs, rhs, ok := strings.Cut(line, "=")
	if !ok || !strings.Contains(lhs, ",") {
		if f, ok := parseOneField(line); ok {
			return []rawField{f}
		}
		return nil
	}
	rhs = strings.TrimSpace(rhs)
	i := strings.IndexByte(rhs, '(')
	if i < 0 || !strings.HasSuffix(rhs, ")") {
		return nil
	}
	names := strings.Split(lhs, ",")
	args := strings.Split(rhs[i+1:len(rhs)-1], ",")
	if len(names) != len(args) {
		return nil
	}
	var out []rawField
	for j := range names {
		if f, ok := parseOneField(strings.TrimSpace(names[j]) + " = " + strings.TrimSpace(args[j])); ok {
			out = append(out, f)
		}
	}
	return out
}

func parseOneField(line string) (rawField, bool) {
	line = strings.TrimSuffix(strings.TrimSpace(line), ";")
	lhs, rhs, ok := strings.Cut(line, "=")
	if !ok {
		return rawField{}, false
	}
	m := bitsRE.FindStringSubmatch(strings.TrimSpace(lhs))
	if m == nil {
		return rawField{}, false
	}
	width, _ := strconv.Atoi(m[1])
	nums := strings.Split(strings.TrimSuffix(m[2], "_"), "_")
	f := rawField{name: m[3], width: width, val: strings.TrimSpace(rhs)}
	for i := 0; i+1 < len(nums); i += 2 {
		hi, _ := strconv.Atoi(nums[i])
		lo, _ := strconv.Atoi(nums[i+1])
		f.ranges = append(f.ranges, rawRange{hi: hi, lo: lo})
	}
	sum := func(rs []rawRange) int {
		n := 0
		for _, r := range rs {
			n += r.hi - r.lo + 1
		}
		return n
	}
	for sum(f.ranges) != width && len(f.ranges) > 0 {
		r := f.ranges[len(f.ranges)-1]
		f.ranges = f.ranges[:len(f.ranges)-1]
		f.name = fmt.Sprintf("%d_%d_%s", r.hi, r.lo, f.name)
	}
	if len(f.ranges) == 0 {
		return rawField{}, false
	}
	return f, true
}

func parseConst(s string) (uint64, bool) {
	s = strings.TrimSpace(s)
	if strings.HasPrefix(s, "0b") {
		v, err := strconv.ParseUint(s[2:], 2, 64)
		return v, err == nil
	}
	v, err := strconv.ParseUint(s, 0, 64)
	return v, err == nil
}

// Mirrors decode_tables.go constants.
const (
	fkConst uint8 = iota
	fkSlot
	fkFlag
	fkTable
	fkIdentical
	fkConvFloat
)

const (
	flagNot    uint8 = 1 << 0
	flagNegate uint8 = 1 << 1
	flagAbs    uint8 = 1 << 2
	flagInvert uint8 = 1 << 3
	flagHidden uint8 = 1 << 4
)

const (
	vkEnum uint8 = iota
	vkUImm
	vkSImm
	vkRSImm
	vkBitset
	vkF16
	vkE8M7
	vkE6M9
	vkF32
	vkF64
)

const (
	opNormal uint8 = iota
	opAddr
	opCBank
	opPCRel
)

const (
	prefixNone uint8 = iota
	prefixDesc
	prefixTmem
	prefixCBank
	prefixCXBank
)

const (
	partForce     uint8 = 1 << 0
	partHasDefImm uint8 = 1 << 1
)

const (
	clsAlternate uint8 = 1 << 0
	clsImadRRR   uint8 = 1 << 1
	clsImadRRsI  uint8 = 1 << 2
	clsImadRsIR  uint8 = 1 << 3
	clsHasReuse  uint8 = 1 << 4
)

const (
	roleOther uint8 = iota
	roleDef
	roleUse
	roleAddress
	roleCBank
	roleImmediate
	roleTarget
	roleBarrier
	roleSpecialReg
)

type strPool struct {
	id   map[string]uint16
	list []string
}

func newStrPool() *strPool {
	return &strPool{
		id:   map[string]uint16{"": 0},
		list: []string{""},
	}
}

func (p *strPool) intern(s string) uint16 {
	if id, ok := p.id[s]; ok {
		return id
	}
	if len(p.list) >= 65535 {
		panic("string pool overflow")
	}
	id := uint16(len(p.list))
	p.id[s] = id
	p.list = append(p.list, s)
	return id
}

type slotPool struct {
	id   map[string]uint16
	list []string
}

func newSlotPool() *slotPool {
	return &slotPool{
		id:   map[string]uint16{"": 0},
		list: []string{""},
	}
}

func (p *slotPool) intern(s string) uint16 {
	if id, ok := p.id[s]; ok {
		return id
	}
	id := uint16(len(p.list))
	p.id[s] = id
	p.list = append(p.list, s)
	return id
}

type genEnumEntry struct {
	val int32
	sym uint16
}

type genEnumSpan struct {
	off       uint32
	n         uint16
	singleSym uint16
}

type genTableAssign struct {
	slot uint16
	flag uint8
	raw  int32
	sym  uint16
}

type genTableRow struct {
	out uint16
	off uint32
	n   uint8
}

type genTableSpan struct {
	off uint32
	n   uint16
}

type genConvFloatCase struct {
	slot   uint16
	rawVal uint16
	vk     uint8
}

type genConvFloat struct {
	caseOff   uint16
	caseLen   uint8
	defaultVK uint8
}

type genField struct {
	name     uint16
	rangeOff uint32
	rangeLen uint8
	width    uint8
	kind     uint8
	flags    uint8
	scale    uint8
	slot     uint16
	aux      uint16
	enumID   uint16
	constVal uint64
}

type genMod struct {
	slot    uint16
	enumID  uint16
	omitSym uint16
	force   bool
}

type genPart struct {
	slot      uint16
	valKind   uint8
	role      uint8
	baseWidth uint8
	enumID    uint16
	omitSym   uint16
	reuseSlot uint16
	subModOff uint32
	subModLen uint8
	flags     uint8
	defImm    int64
}

type genOp struct {
	kind    uint8
	prefix  uint8
	auxSlot uint16
	auxEnum uint16
	partOff uint32
	partLen uint8
}

type genClass struct {
	name      uint16
	guardSlot uint16
	flags     uint8
	fieldOff  uint32
	fieldLen  uint8
	modOff    uint32
	modLen    uint8
	opOff     uint32
	opLen     uint8
}

type genDispatch struct {
	classIdx uint16
	mnem     uint16
}

func generateArch(sm, toolkit, shaHex, outFormat string, rf *rawFile) ([]byte, error) {
	sp := newStrPool()
	slp := newSlotPool()

	// 1. Sort enum names deterministically and build enum tables (index 0 = none).
	var enumNames []string
	for k := range rf.enums {
		enumNames = append(enumNames, k)
	}
	sort.Strings(enumNames)
	enumIDByName := map[string]uint16{}
	enumMapByName := map[string]map[int64]string{}
	enumValByName := map[string]map[string]int64{}
	enumEntries := []genEnumEntry{}
	enums := []genEnumSpan{{}} // 0 = empty
	for _, name := range enumNames {
		rawList := rf.enums[name]
		id := uint16(len(enums))
		enumIDByName[name] = id
		valMap := map[int64]string{}
		nameMap := map[string]int64{}
		allSame := len(rawList) > 0
		for _, e := range rawList {
			if e.val != rawList[0].val {
				allSame = false
			}
			nameMap[e.name] = e.val
			valMap[e.val] = e.name // last-entry-wins matches nvdisasm's val_to_name map
		}
		var valsSorted []rawEnum
		for v, ename := range valMap {
			valsSorted = append(valsSorted, rawEnum{name: ename, val: v})
		}
		sort.Slice(valsSorted, func(i, j int) bool { return valsSorted[i].val < valsSorted[j].val })
		dedup := make([]genEnumEntry, len(valsSorted))
		for i, ve := range valsSorted {
			dedup[i] = genEnumEntry{
				val: int32(ve.val),
				sym: sp.intern(ve.name),
			}
		}
		singleSym := uint16(0)
		if allSame && len(rawList) > 0 {
			singleSym = sp.intern(valMap[rawList[0].val])
		}
		enumMapByName[name] = valMap
		enumValByName[name] = nameMap
		enums = append(enums, genEnumSpan{
			off:       uint32(len(enumEntries)),
			n:         uint16(len(dedup)),
			singleSym: singleSym,
		})
		enumEntries = append(enumEntries, dedup...)
	}

	canonicalOmit := func(typ, omit string, trimUnderscore bool) string {
		if omit == "" {
			return ""
		}
		if nm := enumValByName[typ]; nm != nil {
			if v, ok := nm[omit]; ok {
				if canon, ok2 := enumMapByName[typ][v]; ok2 {
					omit = canon
				}
			}
		}
		if trimUnderscore {
			omit = strings.TrimPrefix(omit, "_")
		}
		return omit
	}

	var (
		ranges       []rawRange
		rangeCache   = map[string]uint32{}
		convCases    []genConvFloatCase
		convFloats   []genConvFloat
		tableAssigns []genTableAssign
		tableRows    []genTableRow
		tables       = []genTableSpan{{}} // 0 = none
		tableCache   = map[string]uint16{}
		allFields    []genField
		allMods      []genMod
		allParts     []genPart
		allOps       []genOp
		classes      []genClass
		buckets      [8192][]genDispatch
	)

	internRanges := func(rs []rawRange) uint32 {
		var kb strings.Builder
		for _, r := range rs {
			fmt.Fprintf(&kb, "%d:%d,", r.hi, r.lo)
		}
		key := kb.String()
		if off, ok := rangeCache[key]; ok {
			return off
		}
		off := uint32(len(ranges))
		rangeCache[key] = off
		ranges = append(ranges, rs...)
		return off
	}

	compileTableCall := func(tname string, args []string, types map[string]string) uint16 {
		var kb strings.Builder
		kb.WriteString(tname)
		kb.WriteByte('(')
		for i, a := range args {
			a = strings.TrimSpace(a)
			if i > 0 {
				kb.WriteByte(',')
			}
			kb.WriteString(a)
			kb.WriteByte(':')
			kb.WriteString(types[a])
		}
		kb.WriteByte(')')
		key := kb.String()
		if id, ok := tableCache[key]; ok {
			return id
		}
		rawRows := rf.tables[tname]
		id := uint16(len(tables))
		tableCache[key] = id
		rowStart := uint32(len(tableRows))
		var compiledRows []genTableRow
		for _, rr := range rawRows {
			if len(rr.in) != len(args) {
				continue
			}
			asgStart := uint32(len(tableAssigns))
			asgCount := uint8(0)
			for i, a := range args {
				a = strings.TrimSpace(a)
				if _, isLit := strconv.Atoi(a); isLit == nil {
					continue
				}
				inStr := rr.in[i]
				if base, mod, hasMod := strings.Cut(a, "@"); hasMod {
					var fl uint8
					if inStr == "1" {
						fl = parseFlagMod(mod)
					}
					if fl != 0 {
						tableAssigns = append(tableAssigns, genTableAssign{
							slot: slp.intern(strings.TrimSpace(base)),
							flag: fl,
						})
						asgCount++
					}
					continue
				}
				rawN, err := strconv.ParseInt(inStr, 10, 64)
				symStr := inStr
				if err == nil {
					if m := enumMapByName[types[a]]; m != nil {
						if s, ok := m[rawN]; ok {
							symStr = s
						}
					}
				}
				tableAssigns = append(tableAssigns, genTableAssign{
					slot: slp.intern(a),
					raw:  int32(rawN),
					sym:  sp.intern(symStr),
				})
				asgCount++
			}
			compiledRows = append(compiledRows, genTableRow{
				out: uint16(rr.out),
				off: asgStart,
				n:   asgCount,
			})
		}
		tableRows = append(tableRows, compiledRows...)
		tables = append(tables, genTableSpan{
			off: rowStart,
			n:   uint16(len(compiledRows)),
		})
		return id
	}

	for _, rc := range rf.classes {
		types := operandTypes(rc.format)

		// Verify Opcode field sits at bits [91:91, 11:0]
		hasOpcodeField := false
		hasReuse := false
		var cFields []genField
		for _, fld := range rc.fields {
			if fld.val == "Opcode" {
				if len(fld.ranges) != 2 || fld.ranges[0] != (rawRange{91, 91}) || fld.ranges[1] != (rawRange{11, 0}) {
					return nil, fmt.Errorf("class %s: unexpected Opcode bit ranges %+v", rc.name, fld.ranges)
				}
				hasOpcodeField = true
				continue
			}
			if strings.Contains(fld.val, "reuse_src") {
				hasReuse = true
			}
			gf, keep := compileField(fld, types, sp, slp, enumIDByName, enumValByName, internRanges, compileTableCall, &convCases, &convFloats)
			if keep {
				cFields = append(cFields, gf)
			}
		}
		if !hasOpcodeField {
			continue
		}

		guardSlot, cMods, cOps := compileFormatSpec(rc, types, sp, slp, enumIDByName, canonicalOmit, &allMods, &allParts)

		clsIdx := uint16(len(classes))
		var cflags uint8
		if rc.alternate {
			cflags |= clsAlternate
		}
		if hasReuse {
			cflags |= clsHasReuse
		}
		if !rc.alternate {
			switch {
			case strings.HasPrefix(rc.name, "imad__RRR"):
				cflags |= clsImadRRR
			case strings.HasPrefix(rc.name, "imad__RRsI"):
				cflags |= clsImadRRsI
			case strings.HasPrefix(rc.name, "imad__RsIR"):
				cflags |= clsImadRsIR
			}
		}

		fieldOff := uint32(len(allFields))
		allFields = append(allFields, cFields...)
		modOff := uint32(len(allMods))
		allMods = append(allMods, cMods...)
		opOff := uint32(len(allOps))
		allOps = append(allOps, cOps...)

		classes = append(classes, genClass{
			name:      sp.intern(rc.name),
			guardSlot: guardSlot,
			flags:     cflags,
			fieldOff:  fieldOff,
			fieldLen:  uint8(len(cFields)),
			modOff:    modOff,
			modLen:    uint8(len(cMods)),
			opOff:     opOff,
			opLen:     uint8(len(cOps)),
		})

		for _, op := range rc.opcodes {
			if op.pipe || strings.HasPrefix(op.name, "__HIR") {
				continue
			}
			if op.val >= 8192 {
				return nil, fmt.Errorf("class %s opcode %s=%#x >= 8192", rc.name, op.name, op.val)
			}
			buckets[op.val] = append(buckets[op.val], genDispatch{
				classIdx: clsIdx,
				mnem:     sp.intern(op.name),
			})
		}
	}

	var dispatch []genDispatch
	var bucketOff [8193]uint32
	for b := 0; b < 8192; b++ {
		bucketOff[b] = uint32(len(dispatch))
		dispatch = append(dispatch, buckets[b]...)
	}
	bucketOff[8192] = uint32(len(dispatch))

	// Render Go source
	var buf bytes.Buffer
	shortSHA := shaHex
	if len(shortSHA) > 16 {
		shortSHA = shortSHA[:16]
	}
	fmt.Fprintf(&buf, "// Code generated by internal/gensasstables; DO NOT EDIT.\n")
	fmt.Fprintf(&buf, "// Source: CUDA %s nvdisasm (sha256 %s) architecture %s.\n\n", toolkit, shortSHA, sm)
	fmt.Fprintf(&buf, "package sass\n\n")

	varName := "isaTable" + sm
	var strBlob strings.Builder
	strOff := make([]uint32, len(sp.list)+1)
	for i, s := range sp.list {
		strOff[i] = uint32(strBlob.Len())
		strBlob.WriteString(s)
	}
	strOff[len(sp.list)] = uint32(strBlob.Len())

	// Map slot IDs to string pool IDs too? Let's emit slotNames slice or intern slot names in strPool!
	// Even better: if slp uses its own compact 0..N slot indices (typically ~180 slots!),
	// we can store slotStrID []uint16 or just check what Decode needs!
	// Wait: DecodedField.Operand and DecodedOperand.Name return the slot's string name!
	// Let's also emit slotNames []uint16 (mapping slot ID -> strPool ID)!
	slotStr := make([]uint16, len(slp.list))
	for i, s := range slp.list {
		slotStr[i] = sp.intern(s)
	}
	// Recompute strBlob/strOff in case slot names added any strings
	strBlob.Reset()
	strOff = make([]uint32, len(sp.list)+1)
	for i, s := range sp.list {
		strOff[i] = uint32(strBlob.Len())
		strBlob.WriteString(s)
	}
	strOff[len(sp.list)] = uint32(strBlob.Len())

	if outFormat == "bin" {
		var b bytes.Buffer
		var werr error
		wr := func(vals ...any) {
			for _, v := range vals {
				if werr == nil {
					werr = binary.Write(&b, binary.LittleEndian, v)
				}
			}
		}
		wStr := func(s string) { wr(uint32(len(s))); b.WriteString(s) }
		b.WriteString("SASSISA1")
		wr(uint32(1))
		wStr(sm)
		wr(uint32(len(slp.list)))
		wStr(strBlob.String())
		wr(uint32(len(strOff)), strOff, uint32(len(slotStr)), slotStr)
		wr(uint32(len(enumEntries)))
		for _, e := range enumEntries {
			wr(e.val, e.sym)
		}
		wr(uint32(len(enums)))
		for _, e := range enums {
			wr(e.off, e.n, e.singleSym)
		}
		wr(uint32(len(tableAssigns)))
		for _, a := range tableAssigns {
			wr(a.slot, a.flag, a.raw, a.sym)
		}
		wr(uint32(len(tableRows)))
		for _, r := range tableRows {
			wr(r.out, r.off, r.n)
		}
		wr(uint32(len(tables)))
		for _, t := range tables {
			wr(t.off, t.n)
		}
		wr(uint32(len(ranges)))
		for _, r := range ranges {
			wr(uint8(r.hi), uint8(r.lo))
		}
		wr(uint32(len(convCases)))
		for _, cc := range convCases {
			wr(cc.slot, cc.rawVal, cc.vk)
		}
		wr(uint32(len(convFloats)))
		for _, cf := range convFloats {
			wr(cf.caseOff, cf.caseLen, cf.defaultVK)
		}
		wr(uint32(len(allFields)))
		for _, f := range allFields {
			wr(f.name, f.rangeOff, f.rangeLen, f.width, f.kind, f.flags, f.scale, f.slot, f.aux, f.enumID, f.constVal)
		}
		wr(uint32(len(allMods)))
		for _, m := range allMods {
			var fl uint8
			if m.force {
				fl = 1
			}
			wr(m.slot, m.enumID, m.omitSym, fl)
		}
		wr(uint32(len(allParts)))
		for _, p := range allParts {
			wr(p.slot, p.valKind, p.role, p.baseWidth, p.enumID, p.omitSym, p.reuseSlot, p.subModOff, p.subModLen, p.flags, p.defImm)
		}
		wr(uint32(len(allOps)))
		for _, o := range allOps {
			wr(o.kind, o.prefix, o.auxSlot, o.auxEnum, o.partOff, o.partLen)
		}
		wr(uint32(len(classes)))
		for _, c := range classes {
			wr(c.name, c.guardSlot, c.flags, c.fieldOff, c.fieldLen, c.modOff, c.modLen, c.opOff, c.opLen)
		}
		wr(uint32(len(dispatch)))
		for _, d := range dispatch {
			wr(d.classIdx, d.mnem)
		}
		wr(bucketOff)
		return b.Bytes(), werr
	}

	dataName := varName + "Data"
	fmt.Fprintf(&buf, "func init() {\n\t%s = %s\n}\n\n", varName, dataName)
	fmt.Fprintf(&buf, "var %s = isaArchTable{\n", dataName)
	fmt.Fprintf(&buf, "\tarch: %q,\n", sm)
	fmt.Fprintf(&buf, "\tnumSlots: %d,\n", len(slp.list))
	fmt.Fprintf(&buf, "\tstrBlob: %q,\n", strBlob.String())

	writeUint32Slice(&buf, "strOff", strOff)
	writeUint16Slice(&buf, "slotNames", slotStr)

	fmt.Fprintf(&buf, "\tenumEntries: []isaEnumEntry{\n")
	for i, e := range enumEntries {
		if i%8 == 0 {
			buf.WriteString("\t\t")
		}
		fmt.Fprintf(&buf, "{%d, %d}, ", e.val, e.sym)
		if i%8 == 7 || i == len(enumEntries)-1 {
			buf.WriteByte('\n')
		}
	}
	fmt.Fprintf(&buf, "\t},\n")

	fmt.Fprintf(&buf, "\tenums: []isaEnumSpan{\n")
	for i, e := range enums {
		if i%6 == 0 {
			buf.WriteString("\t\t")
		}
		fmt.Fprintf(&buf, "{%d, %d, %d}, ", e.off, e.n, e.singleSym)
		if i%6 == 5 || i == len(enums)-1 {
			buf.WriteByte('\n')
		}
	}
	fmt.Fprintf(&buf, "\t},\n")

	fmt.Fprintf(&buf, "\ttableAssigns: []isaTableAssign{\n")
	for i, a := range tableAssigns {
		if i%6 == 0 {
			buf.WriteString("\t\t")
		}
		fmt.Fprintf(&buf, "{%d, %d, %d, %d}, ", a.slot, a.flag, a.raw, a.sym)
		if i%6 == 5 || i == len(tableAssigns)-1 {
			buf.WriteByte('\n')
		}
	}
	fmt.Fprintf(&buf, "\t},\n")

	fmt.Fprintf(&buf, "\ttableRows: []isaTableRow{\n")
	for i, r := range tableRows {
		if i%6 == 0 {
			buf.WriteString("\t\t")
		}
		fmt.Fprintf(&buf, "{%d, %d, %d}, ", r.out, r.off, r.n)
		if i%6 == 5 || i == len(tableRows)-1 {
			buf.WriteByte('\n')
		}
	}
	fmt.Fprintf(&buf, "\t},\n")

	fmt.Fprintf(&buf, "\ttables: []isaTableSpan{\n")
	for i, t := range tables {
		if i%8 == 0 {
			buf.WriteString("\t\t")
		}
		fmt.Fprintf(&buf, "{%d, %d}, ", t.off, t.n)
		if i%8 == 7 || i == len(tables)-1 {
			buf.WriteByte('\n')
		}
	}
	fmt.Fprintf(&buf, "\t},\n")

	fmt.Fprintf(&buf, "\tranges: []isaBitRange{\n")
	for i, r := range ranges {
		if i%10 == 0 {
			buf.WriteString("\t\t")
		}
		fmt.Fprintf(&buf, "{%d, %d}, ", r.hi, r.lo)
		if i%10 == 9 || i == len(ranges)-1 {
			buf.WriteByte('\n')
		}
	}
	fmt.Fprintf(&buf, "\t},\n")

	fmt.Fprintf(&buf, "\tconvCases: []isaConvFloatCase{\n")
	for _, cc := range convCases {
		fmt.Fprintf(&buf, "\t\t{%d, %d, %d},\n", cc.slot, cc.rawVal, cc.vk)
	}
	fmt.Fprintf(&buf, "\t},\n")

	fmt.Fprintf(&buf, "\tconvFloats: []isaConvFloat{\n")
	for _, cf := range convFloats {
		fmt.Fprintf(&buf, "\t\t{%d, %d, %d},\n", cf.caseOff, cf.caseLen, cf.defaultVK)
	}
	fmt.Fprintf(&buf, "\t},\n")

	fmt.Fprintf(&buf, "\tfields: []isaField{\n")
	for i, f := range allFields {
		if i%3 == 0 {
			buf.WriteString("\t\t")
		}
		fmt.Fprintf(&buf, "{%d, %d, %d, %d, %d, %d, %d, %d, %d, %d, %#x}, ",
			f.name, f.rangeOff, f.rangeLen, f.width, f.kind, f.flags, f.scale, f.slot, f.aux, f.enumID, f.constVal)
		if i%3 == 2 || i == len(allFields)-1 {
			buf.WriteByte('\n')
		}
	}
	fmt.Fprintf(&buf, "\t},\n")

	fmt.Fprintf(&buf, "\tmods: []isaMod{\n")
	for i, m := range allMods {
		if i%5 == 0 {
			buf.WriteString("\t\t")
		}
		fmt.Fprintf(&buf, "{%d, %d, %d, %v}, ", m.slot, m.enumID, m.omitSym, m.force)
		if i%5 == 4 || i == len(allMods)-1 {
			buf.WriteByte('\n')
		}
	}
	fmt.Fprintf(&buf, "\t},\n")

	fmt.Fprintf(&buf, "\tparts: []isaPart{\n")
	for i, p := range allParts {
		if i%3 == 0 {
			buf.WriteString("\t\t")
		}
		fmt.Fprintf(&buf, "{%d, %d, %d, %d, %d, %d, %d, %d, %d, %d, %d}, ",
			p.slot, p.valKind, p.role, p.baseWidth, p.enumID, p.omitSym, p.reuseSlot, p.subModOff, p.subModLen, p.flags, p.defImm)
		if i%3 == 2 || i == len(allParts)-1 {
			buf.WriteByte('\n')
		}
	}
	fmt.Fprintf(&buf, "\t},\n")

	fmt.Fprintf(&buf, "\tops: []isaOp{\n")
	for i, o := range allOps {
		if i%5 == 0 {
			buf.WriteString("\t\t")
		}
		fmt.Fprintf(&buf, "{%d, %d, %d, %d, %d, %d}, ", o.kind, o.prefix, o.auxSlot, o.auxEnum, o.partOff, o.partLen)
		if i%5 == 4 || i == len(allOps)-1 {
			buf.WriteByte('\n')
		}
	}
	fmt.Fprintf(&buf, "\t},\n")

	fmt.Fprintf(&buf, "\tclasses: []isaClass{\n")
	for i, c := range classes {
		if i%3 == 0 {
			buf.WriteString("\t\t")
		}
		fmt.Fprintf(&buf, "{%d, %d, %d, %d, %d, %d, %d, %d, %d}, ",
			c.name, c.guardSlot, c.flags, c.fieldOff, c.fieldLen, c.modOff, c.modLen, c.opOff, c.opLen)
		if i%3 == 2 || i == len(classes)-1 {
			buf.WriteByte('\n')
		}
	}
	fmt.Fprintf(&buf, "\t},\n")

	fmt.Fprintf(&buf, "\tdispatch: []isaDispatch{\n")
	for i, d := range dispatch {
		if i%8 == 0 {
			buf.WriteString("\t\t")
		}
		fmt.Fprintf(&buf, "{%d, %d}, ", d.classIdx, d.mnem)
		if i%8 == 7 || i == len(dispatch)-1 {
			buf.WriteByte('\n')
		}
	}
	fmt.Fprintf(&buf, "\t},\n")

	fmt.Fprintf(&buf, "\tbucketOff: [8193]uint32{\n")
	for i, v := range bucketOff {
		if i%12 == 0 {
			buf.WriteString("\t\t")
		}
		fmt.Fprintf(&buf, "%d, ", v)
		if i%12 == 11 || i == len(bucketOff)-1 {
			buf.WriteByte('\n')
		}
	}
	fmt.Fprintf(&buf, "\t},\n")
	fmt.Fprintf(&buf, "}\n")

	formatted, err := format.Source(buf.Bytes())
	if err != nil {
		return nil, fmt.Errorf("gofmt: %w", err)
	}
	return formatted, nil
}

func writeUint32Slice(buf *bytes.Buffer, name string, s []uint32) {
	fmt.Fprintf(buf, "\t%s: []uint32{\n", name)
	for i, v := range s {
		if i%12 == 0 {
			buf.WriteString("\t\t")
		}
		fmt.Fprintf(buf, "%d, ", v)
		if i%12 == 11 || i == len(s)-1 {
			buf.WriteByte('\n')
		}
	}
	fmt.Fprintf(buf, "\t},\n")
}

func writeUint16Slice(buf *bytes.Buffer, name string, s []uint16) {
	fmt.Fprintf(buf, "\t%s: []uint16{\n", name)
	for i, v := range s {
		if i%12 == 0 {
			buf.WriteString("\t\t")
		}
		fmt.Fprintf(buf, "%d, ", v)
		if i%12 == 11 || i == len(s)-1 {
			buf.WriteByte('\n')
		}
	}
	fmt.Fprintf(buf, "\t},\n")
}

func operandTypes(formatStr string) map[string]string {
	m := make(map[string]string)
	for _, sm := range slotTokRE.FindAllStringSubmatch(formatStr, -1) {
		m[sm[5]] = sm[2]
	}
	return m
}

func parseFlagMod(mod string) uint8 {
	switch strings.TrimSpace(mod) {
	case "not":
		return flagNot
	case "negate":
		return flagNegate
	case "absolute":
		return flagAbs
	case "invert":
		return flagInvert
	}
	return 0
}

func floatVK(name string) uint8 {
	switch strings.TrimSpace(name) {
	case "F16Imm":
		return vkF16
	case "E8M7Imm":
		return vkE8M7
	case "E6M9Imm":
		return vkE6M9
	case "F32Imm":
		return vkF32
	case "F64Imm":
		return vkF64
	}
	return vkF32
}

func compileField(
	fld rawField,
	types map[string]string,
	sp *strPool,
	slp *slotPool,
	enumIDs map[string]uint16,
	enumValByName map[string]map[string]int64,
	internRanges func([]rawRange) uint32,
	compileTable func(string, []string, map[string]string) uint16,
	convCases *[]genConvFloatCase,
	convFloats *[]genConvFloat,
) (genField, bool) {
	rawVal := strings.TrimSpace(fld.val)
	hidden := strings.HasPrefix(rawVal, "*")
	val := strings.TrimSpace(strings.TrimPrefix(rawVal, "*"))
	var fl uint8
	if hidden {
		fl |= flagHidden
	}
	roff := internRanges(fld.ranges)
	base := genField{
		name:     sp.intern(fld.name),
		rangeOff: roff,
		rangeLen: uint8(len(fld.ranges)),
		width:    uint8(fld.width),
		flags:    fl,
		scale:    1,
	}

	if cv, ok := parseConst(val); ok {
		if hidden {
			// Hidden default constant (e.g. *7, *0): not checked during decode.
			return genField{}, false
		}
		base.kind = fkConst
		base.constVal = cv
		return base, true
	}

	if m := tableCallRE.FindStringSubmatch(val); m != nil {
		tid := compileTable(m[1], strings.Split(m[2], ","), types)
		base.kind = fkTable
		base.aux = tid
		return base, true
	}

	if m := convFloatRE.FindStringSubmatch(val); m != nil {
		slotName := strings.TrimSpace(m[1])
		args := splitCommaTop(m[2])
		if len(args) >= 3 && len(args)%2 == 1 {
			defVK := floatVK(args[len(args)-1])
			caseStart := uint16(len(*convCases))
			unconditional := false
			for k := 0; k+1 < len(args); k += 2 {
				cond := strings.TrimSpace(args[k])
				vk := floatVK(args[k+1])
				trimmed := strings.Trim(cond, "() ")
				if trimmed == "1" {
					defVK = vk
					unconditional = true
					break
				}
				for _, cl := range strings.Split(cond, "||") {
					cl = strings.Trim(strings.TrimSpace(cl), "()")
					if em := eqClauseRE.FindStringSubmatch(cl); em != nil {
						cSlot := slp.intern(em[1])
						if rv, ok := enumValByName[em[2]][em[3]]; ok {
							*convCases = append(*convCases, genConvFloatCase{
								slot:   cSlot,
								rawVal: uint16(rv),
								vk:     vk,
							})
						}
					}
				}
			}
			var cf genConvFloat
			cf.defaultVK = defVK
			if !unconditional {
				cf.caseOff = caseStart
				cf.caseLen = uint8(uint16(len(*convCases)) - caseStart)
			} else {
				*convCases = (*convCases)[:caseStart]
			}
			cfIdx := uint16(len(*convFloats))
			*convFloats = append(*convFloats, cf)
			base.kind = fkConvFloat
			base.slot = slp.intern(slotName)
			base.aux = cfIdx
			return base, true
		}
	}

	if strings.HasPrefix(val, "IDENTICAL(") && strings.HasSuffix(val, ")") {
		inner := val[len("IDENTICAL(") : len(val)-1]
		parts := strings.Split(inner, ",")
		if len(parts) == 2 {
			a := strings.TrimSpace(parts[0])
			b := strings.TrimSpace(parts[1])
			base.kind = fkIdentical
			base.slot = slp.intern(a)
			base.aux = slp.intern(b)
			base.enumID = enumIDs[types[a]]
			return base, true
		}
	}

	if sname, mod, hasMod := strings.Cut(val, "@"); hasMod {
		base.kind = fkFlag
		base.slot = slp.intern(strings.TrimSpace(sname))
		base.flags = (base.flags & flagHidden) | parseFlagMod(mod)
		return base, true
	}

	for _, kw := range []string{" SCALE ", " MULTIPLY "} {
		if b, scStr, hasSc := strings.Cut(val, kw); hasSc {
			val = strings.TrimSpace(b)
			if n, err := strconv.Atoi(strings.TrimSpace(scStr)); err == nil && n > 0 && base.scale == 1 {
				base.scale = uint8(n)
			}
		}
	}
	if i := strings.IndexByte(val, '('); i >= 0 && strings.HasSuffix(val, ")") {
		val = strings.TrimSpace(val[i+1 : len(val)-1])
	}
	if cv, ok := parseConst(val); ok {
		if hidden {
			return genField{}, false
		}
		base.kind = fkConst
		base.constVal = cv
		return base, true
	}
	base.kind = fkSlot
	base.slot = slp.intern(val)
	base.enumID = enumIDs[types[val]]
	return base, true
}

func compileFormatSpec(
	rc *rawClass,
	types map[string]string,
	sp *strPool,
	slp *slotPool,
	enumIDs map[string]uint16,
	canonicalOmit func(string, string, bool) string,
	allMods *[]genMod,
	allParts *[]genPart,
) (guardSlot uint16, mods []genMod, ops []genOp) {
	c0, _, _ := strings.Cut(rc.format, "$")
	c0 = strings.ReplaceAll(c0, "\n", " ")
	c0 = strings.TrimSpace(strings.TrimSuffix(strings.TrimSpace(c0), ";"))

	opIdx := strings.Index(c0, "Opcode")
	if opIdx < 0 {
		return 0, nil, nil
	}
	pre := c0[:opIdx]
	if m := slotTokRE.FindStringSubmatch(pre); m != nil {
		guardSlot = slp.intern(m[5])
	}
	after := strings.TrimSpace(c0[opIdx+len("Opcode"):])

	for {
		after = strings.TrimSpace(after)
		if !strings.HasPrefix(after, "/") {
			break
		}
		loc := slotTokRE.FindStringSubmatchIndex(after)
		if loc == nil || loc[0] != 0 {
			break
		}
		m := slotTokRE.FindStringSubmatch(after)
		omit, force, _, _ := parseTypeArg(m[2], m[3])
		omit = canonicalOmit(m[2], omit, true)
		mods = append(mods, genMod{
			slot:    slp.intern(m[5]),
			enumID:  enumIDs[m[2]],
			omitSym: sp.intern(omit),
			force:   force,
		})
		after = after[loc[1]:]
	}

	after = strings.ReplaceAll(after, "','", ",")
	for _, g := range splitCommaTop(after) {
		g = strings.TrimSpace(g)
		if g == "" {
			continue
		}
		ops = append(ops, compileOneOp(g, rc.predicates, sp, slp, enumIDs, canonicalOmit, allMods, allParts))
	}
	return guardSlot, mods, ops
}

func parseTypeArg(typ, arg string) (omit string, force bool, hasDefImm bool, defImm int64) {
	if arg == "" {
		return "", false, false, 0
	}
	if strings.HasSuffix(arg, "/PRINT") {
		force = true
		arg = strings.TrimSuffix(arg, "/PRINT")
	}
	if m := immArgRE.FindStringSubmatch(arg); m != nil {
		if m[2] != "" {
			if v, err := strconv.ParseInt(m[2], 0, 64); err == nil {
				return "", force || m[3] == "*", true, v
			}
		}
		return "", force, false, 0
	}
	return strings.Trim(arg, `"`), force, false, 0
}

func splitCommaTop(s string) []string {
	var out []string
	dp, db := 0, 0
	inQ := false
	start := 0
	for i := 0; i < len(s); i++ {
		ch := s[i]
		if ch == '"' {
			inQ = !inQ
			continue
		}
		if inQ {
			continue
		}
		switch ch {
		case '(':
			dp++
		case ')':
			if dp > 0 {
				dp--
			}
		case '[':
			db++
		case ']':
			if db > 0 {
				db--
			}
		case ',':
			if dp == 0 && db == 0 {
				out = append(out, s[start:i])
				start = i + 1
			}
		}
	}
	if start <= len(s) {
		out = append(out, s[start:])
	}
	return out
}

func stripUnaryBrackets(s string) string {
	for _, tok := range []string{"[!]", "[-]", "[~]", "[||]", "[|]"} {
		s = strings.ReplaceAll(s, tok, " ")
	}
	return s
}

func compileOneOp(
	g string,
	preds map[string]string,
	sp *strPool,
	slp *slotPool,
	enumIDs map[string]uint16,
	canonicalOmit func(string, string, bool) string,
	allMods *[]genMod,
	allParts *[]genPart,
) genOp {
	clean := strings.TrimSpace(stripUnaryBrackets(g))
	if strings.HasPrefix(clean, "C:") || strings.HasPrefix(clean, "CX:") {
		fo := strings.IndexByte(clean, '[')
		fc := strings.IndexByte(clean, ']')
		so := strings.IndexByte(clean[fc+1:], '[') + fc + 1
		sc := strings.LastIndexByte(clean, ']')
		bp := compileParts(clean[fo+1:fc], preds, sp, slp, enumIDs, canonicalOmit, allMods)
		ip := compileParts(clean[so+1:sc], preds, sp, slp, enumIDs, canonicalOmit, allMods)
		poff := uint32(len(*allParts))
		*allParts = append(*allParts, ip...)
		var bankSlot, bankEnum uint16
		if len(bp) > 0 {
			bankSlot = bp[0].slot
			bankEnum = bp[0].enumID
		}
		pfx := prefixCBank
		if strings.HasPrefix(clean, "CX:") {
			pfx = prefixCXBank
		}
		return genOp{
			kind:    opCBank,
			prefix:  pfx,
			auxSlot: bankSlot,
			auxEnum: bankEnum,
			partOff: poff,
			partLen: uint8(len(ip)),
		}
	}
	if strings.HasPrefix(clean, "DESC:") {
		fo := strings.IndexByte(clean, '[')
		fc := strings.IndexByte(clean, ']')
		so := strings.IndexByte(clean[fc+1:], '[') + fc + 1
		sc := strings.LastIndexByte(clean, ']')
		dp := compileParts(clean[fo+1:fc], preds, sp, slp, enumIDs, canonicalOmit, allMods)
		ip := compileParts(clean[so+1:sc], preds, sp, slp, enumIDs, canonicalOmit, allMods)
		poff := uint32(len(*allParts))
		*allParts = append(*allParts, ip...)
		var descSlot, descEnum uint16
		if len(dp) > 0 {
			descSlot = dp[0].slot
			descEnum = dp[0].enumID
		}
		return genOp{
			kind:    opAddr,
			prefix:  prefixDesc,
			auxSlot: descSlot,
			auxEnum: descEnum,
			partOff: poff,
			partLen: uint8(len(ip)),
		}
	}
	if strings.HasPrefix(clean, "TMEM") {
		fo := strings.IndexByte(clean, '[')
		sc := strings.LastIndexByte(clean, ']')
		ip := compileParts(clean[fo+1:sc], preds, sp, slp, enumIDs, canonicalOmit, allMods)
		poff := uint32(len(*allParts))
		*allParts = append(*allParts, ip...)
		return genOp{
			kind:    opAddr,
			prefix:  prefixTmem,
			partOff: poff,
			partLen: uint8(len(ip)),
		}
	}
	if strings.HasPrefix(clean, "[") && strings.HasSuffix(clean, "]") {
		ip := compileParts(clean[1:len(clean)-1], preds, sp, slp, enumIDs, canonicalOmit, allMods)
		poff := uint32(len(*allParts))
		*allParts = append(*allParts, ip...)
		return genOp{
			kind:    opAddr,
			prefix:  prefixNone,
			partOff: poff,
			partLen: uint8(len(ip)),
		}
	}
	ps := compileParts(clean, preds, sp, slp, enumIDs, canonicalOmit, allMods)
	poff := uint32(len(*allParts))
	*allParts = append(*allParts, ps...)
	kind := opNormal
	if len(ps) == 1 && ps[0].valKind == vkRSImm {
		kind = opPCRel
	}
	return genOp{
		kind:    kind,
		partOff: poff,
		partLen: uint8(len(ps)),
	}
}

func compileParts(
	s string,
	preds map[string]string,
	sp *strPool,
	slp *slotPool,
	enumIDs map[string]uint16,
	canonicalOmit func(string, string, bool) string,
	allMods *[]genMod,
) []genPart {
	type tmpPart struct {
		gp      genPart
		subMods []genMod
	}
	var list []tmpPart
	for _, loc := range slotTokRE.FindAllStringSubmatchIndex(s, -1) {
		slash := s[loc[2]:loc[3]]
		typ := s[loc[4]:loc[5]]
		arg := ""
		if loc[6] >= 0 {
			arg = s[loc[6]:loc[7]]
		}
		name := s[loc[10]:loc[11]]
		omit, force, hasDefImm, defImm := parseTypeArg(typ, arg)
		if slash == "/" {
			if len(list) > 0 {
				if typ == "REUSE" || strings.HasPrefix(name, "reuse_src") {
					list[len(list)-1].gp.reuseSlot = slp.intern(name)
				} else {
					subOmit := canonicalOmit(typ, omit, true)
					list[len(list)-1].subMods = append(list[len(list)-1].subMods, genMod{
						slot:    slp.intern(name),
						enumID:  enumIDs[typ],
						omitSym: sp.intern(subOmit),
						force:   force,
					})
				}
			}
			continue
		}
		omit = canonicalOmit(typ, omit, false)
		vk := valKindForType(typ)
		role := roleForSlot(typ, name, vk)
		bw := staticRegWidth(name, preds)
		var pflags uint8
		if force {
			pflags |= partForce
		}
		if hasDefImm {
			pflags |= partHasDefImm
		}
		list = append(list, tmpPart{
			gp: genPart{
				slot:      slp.intern(name),
				valKind:   vk,
				role:      role,
				baseWidth: bw,
				enumID:    enumIDs[typ],
				omitSym:   sp.intern(omit),
				flags:     pflags,
				defImm:    defImm,
			},
		})
	}
	out := make([]genPart, len(list))
	for i, tp := range list {
		gp := tp.gp
		if len(tp.subMods) > 0 {
			gp.subModOff = uint32(len(*allMods))
			gp.subModLen = uint8(len(tp.subMods))
			*allMods = append(*allMods, tp.subMods...)
		}
		out[i] = gp
	}
	return out
}

func valKindForType(typ string) uint8 {
	switch typ {
	case "UImm":
		return vkUImm
	case "SImm":
		return vkSImm
	case "RSImm", "FImm":
		return vkRSImm
	case "BITSET":
		return vkBitset
	case "F16Imm":
		return vkF16
	case "E8M7Imm":
		return vkE8M7
	case "E6M9Imm":
		return vkE6M9
	case "F32Imm":
		return vkF32
	case "F64Imm":
		return vkF64
	default:
		return vkEnum
	}
}

func roleForSlot(typ, slot string, vk uint8) uint8 {
	switch vk {
	case vkUImm, vkSImm, vkBitset, vkF16, vkE8M7, vkE6M9, vkF32, vkF64:
		return roleImmediate
	case vkRSImm:
		return roleTarget
	}
	switch typ {
	case "SpecialRegister":
		return roleSpecialReg
	case "BD", "Scoreboard":
		return roleBarrier
	}
	switch slot {
	case "Rd", "Rd2", "URd", "URd2", "Pu", "Pv", "UPu", "UPv", "PR":
		return roleDef
	case "Ra", "Rb", "Rb2", "Rc", "Re", "Rh", "URa", "URb", "URc", "URe", "URi",
		"Pp", "Pq", "Pr", "Pnz", "UPp", "UPq", "UPr", "Ra_URb", "Ra_URc":
		return roleUse
	}
	return roleOther
}

func staticRegWidth(slot string, preds map[string]string) uint8 {
	parseBits := func(k string) uint8 {
		v := strings.TrimSpace(preds[k])
		switch v {
		case "64":
			return 2
		case "128":
			return 4
		case "256":
			return 8
		}
		return 0
	}
	if w := parseBits("ILABEL_" + slot + "_SIZE"); w > 0 {
		return w
	}
	switch slot {
	case "Rd", "URd":
		if w := parseBits("IDEST_SIZE"); w > 0 {
			return w
		}
	case "Rd2", "URd2":
		if w := parseBits("IDEST2_SIZE"); w > 0 {
			return w
		}
	case "Ra", "URa":
		if w := parseBits("ISRC_A_SIZE"); w > 0 {
			return w
		}
	case "Rb", "URb":
		if w := parseBits("ISRC_B_SIZE"); w > 0 {
			return w
		}
	case "Rc", "URc":
		if w := parseBits("ISRC_C_SIZE"); w > 0 {
			return w
		}
	}
	return 1
}
