package sass

import (
	"bytes"
	"crypto/sha256"
	"encoding/binary"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
	"sync"
)

const (
	isaBinMagic   = "SASSISA1"
	isaBinVersion = 1
)

type cachedISATable struct {
	table  *isaArchTable
	digest string
}

var (
	isaCacheMu      sync.RWMutex
	isaCacheTable   = make(map[string]cachedISATable)
	isaEmbedDigests sync.Map // arch string -> string (lowercase hex SHA-256)
)

func isaCacheDirs() []string {
	if env := strings.TrimSpace(os.Getenv("CUDA_SASS_ISA_DIR")); env != "" {
		switch strings.ToLower(env) {
		case "off", "none", "0":
			return nil
		default:
			return []string{env}
		}
	}
	if ucd, err := os.UserCacheDir(); err == nil && ucd != "" {
		return []string{filepath.Join(ucd, "cuda-sass-isa"), filepath.Join(ucd, "tmc-lib", "sass")}
	}
	return nil
}

func loadCachedISATable(arch string) *isaArchTable {
	tbl, _ := loadCachedISATableWithDigest(arch)
	return tbl
}

func loadCachedISATableWithDigest(arch string) (*isaArchTable, string) {
	lower := strings.ToLower(arch)
	for _, dir := range isaCacheDirs() {
		for _, name := range []string{"isa_" + lower + ".bin", lower + ".bin"} {
			p := filepath.Join(dir, name)
			isaCacheMu.RLock()
			entry, ok := isaCacheTable[p]
			isaCacheMu.RUnlock()
			if ok {
				return entry.table, entry.digest
			}
			data, err := os.ReadFile(p)
			if err != nil {
				continue
			}
			tbl, err := decodeBinISATable(data)
			if err != nil || len(tbl.dispatch) == 0 {
				continue
			}
			sum := sha256.Sum256(data)
			digest := fmt.Sprintf("%x", sum)
			isaCacheMu.Lock()
			isaCacheTable[p] = cachedISATable{table: tbl, digest: digest}
			isaCacheMu.Unlock()
			return tbl, digest
		}
	}
	return nil, ""
}

// ISATableDigest returns the lowercase hex SHA-256 digest and decoder backend
// ("native-sass") for the native ISA table covering sm. When no native ISA
// table is available for sm, it returns ("", "unavailable", err) with err
// wrapping [ErrNoISATables] or [cuda.ErrUnsupported].
func ISATableDigest(sm string) (digest, backend string, err error) {
	tbl, _, err := tableForTarget(sm)
	if err != nil {
		return "", "unavailable", err
	}
	// If this table came from the binary cache, return its exact file SHA-256.
	if _, d := loadCachedISATableWithDigest(tbl.arch); d != "" && tbl != &isaTableSM90 && tbl != &isaTableSM100 && tbl != &isaTableSM120 {
		return d, "native-sass", nil
	}
	if v, ok := isaEmbedDigests.Load(tbl.arch); ok {
		return v.(string), "native-sass", nil
	}
	h := sha256.New()
	_, _ = io.WriteString(h, tbl.arch)
	_, _ = io.WriteString(h, "\x00")
	_, _ = io.WriteString(h, tbl.strBlob)
	_ = binary.Write(h, binary.LittleEndian, uint32(tbl.numSlots))
	_ = binary.Write(h, binary.LittleEndian, uint32(len(tbl.classes)))
	_ = binary.Write(h, binary.LittleEndian, uint32(len(tbl.dispatch)))
	_ = binary.Write(h, binary.LittleEndian, tbl.bucketOff)
	d := fmt.Sprintf("%x", h.Sum(nil))
	isaEmbedDigests.Store(tbl.arch, d)
	return d, "native-sass", nil
}

func decodeBinISATable(data []byte) (*isaArchTable, error) {
	if len(data) < 12 || string(data[:8]) != isaBinMagic {
		return nil, fmt.Errorf("invalid ISA table header")
	}
	r := bytes.NewReader(data[8:])
	var err error
	rd := func(dst ...any) {
		for _, p := range dst {
			if err == nil {
				err = binary.Read(r, binary.LittleEndian, p)
			}
		}
	}
	rdU32 := func() uint32 { var v uint32; rd(&v); return v }
	rdStr := func() string {
		n := int(rdU32())
		if err != nil || n < 0 || n > r.Len() {
			err = io.ErrUnexpectedEOF
			return ""
		}
		b := make([]byte, n)
		_, err = io.ReadFull(r, b)
		return string(b)
	}
	if ver := rdU32(); ver != isaBinVersion {
		return nil, fmt.Errorf("unsupported ISA table version %d", ver)
	}
	t := &isaArchTable{arch: rdStr(), numSlots: int(rdU32()), strBlob: rdStr()}
	t.strOff = make([]uint32, rdU32())
	rd(t.strOff)
	t.slotNames = make([]uint16, rdU32())
	rd(t.slotNames)
	rdN := func(n uint32, fn func(int)) {
		for i := range n {
			fn(int(i))
		}
	}
	t.enumEntries = make([]isaEnumEntry, rdU32())
	rdN(uint32(len(t.enumEntries)), func(i int) { rd(&t.enumEntries[i].val, &t.enumEntries[i].sym) })
	t.enums = make([]isaEnumSpan, rdU32())
	rdN(uint32(len(t.enums)), func(i int) { rd(&t.enums[i].off, &t.enums[i].n, &t.enums[i].singleSym) })
	t.tableAssigns = make([]isaTableAssign, rdU32())
	rdN(uint32(len(t.tableAssigns)), func(i int) {
		rd(&t.tableAssigns[i].slot, &t.tableAssigns[i].flag, &t.tableAssigns[i].raw, &t.tableAssigns[i].sym)
	})
	t.tableRows = make([]isaTableRow, rdU32())
	rdN(uint32(len(t.tableRows)), func(i int) { rd(&t.tableRows[i].out, &t.tableRows[i].off, &t.tableRows[i].n) })
	t.tables = make([]isaTableSpan, rdU32())
	rdN(uint32(len(t.tables)), func(i int) { rd(&t.tables[i].off, &t.tables[i].n) })
	t.ranges = make([]isaBitRange, rdU32())
	rdN(uint32(len(t.ranges)), func(i int) { rd(&t.ranges[i].hi, &t.ranges[i].lo) })
	t.convCases = make([]isaConvFloatCase, rdU32())
	rdN(uint32(len(t.convCases)), func(i int) { rd(&t.convCases[i].slot, &t.convCases[i].rawVal, &t.convCases[i].vk) })
	t.convFloats = make([]isaConvFloat, rdU32())
	rdN(uint32(len(t.convFloats)), func(i int) { rd(&t.convFloats[i].caseOff, &t.convFloats[i].caseLen, &t.convFloats[i].defaultVK) })
	t.fields = make([]isaField, rdU32())
	rdN(uint32(len(t.fields)), func(i int) {
		f := &t.fields[i]
		rd(&f.name, &f.rangeOff, &f.rangeLen, &f.width, &f.kind, &f.flags, &f.scale, &f.slot, &f.aux, &f.enumID, &f.constVal)
	})
	t.mods = make([]isaMod, rdU32())
	rdN(uint32(len(t.mods)), func(i int) {
		var fl uint8
		rd(&t.mods[i].slot, &t.mods[i].enumID, &t.mods[i].omitSym, &fl)
		t.mods[i].force = fl != 0
	})
	t.parts = make([]isaPart, rdU32())
	rdN(uint32(len(t.parts)), func(i int) {
		p, role := &t.parts[i], uint8(0)
		rd(&p.slot, &p.valKind, &role, &p.baseWidth, &p.enumID, &p.omitSym, &p.reuseSlot, &p.subModOff, &p.subModLen, &p.flags, &p.defImm)
		p.role = OperandRole(role)
	})
	t.ops = make([]isaOp, rdU32())
	rdN(uint32(len(t.ops)), func(i int) {
		o := &t.ops[i]
		rd(&o.kind, &o.prefix, &o.auxSlot, &o.auxEnum, &o.partOff, &o.partLen)
	})
	t.classes = make([]isaClass, rdU32())
	rdN(uint32(len(t.classes)), func(i int) {
		c := &t.classes[i]
		rd(&c.name, &c.guardSlot, &c.flags, &c.fieldOff, &c.fieldLen, &c.modOff, &c.modLen, &c.opOff, &c.opLen)
	})
	t.dispatch = make([]isaDispatch, rdU32())
	rdN(uint32(len(t.dispatch)), func(i int) { rd(&t.dispatch[i].classIdx, &t.dispatch[i].mnem) })
	rd(&t.bucketOff)
	if err != nil {
		return nil, err
	}
	return t, nil
}
