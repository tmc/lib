package sasslint

import (
	"regexp"
	"strconv"
	"strings"
)

// PTXASInfo holds per-kernel resource statistics parsed from "ptxas --verbose"
// output.
type PTXASInfo struct {
	Kernel      string      `json:"kernel"`
	Arch        string      `json:"arch,omitempty"`
	Registers   int         `json:"registers"`
	StackFrame  int         `json:"stack_frame_bytes,omitempty"`
	SpillStores int         `json:"spill_store_bytes,omitempty"`
	SpillLoads  int         `json:"spill_load_bytes,omitempty"`
	SmemBytes   int         `json:"smem_bytes,omitempty"`
	CmemBytes   map[int]int `json:"cmem_bytes,omitempty"`
}

// HasSpills reports whether ptxas emitted any local-memory spill loads or stores.
func (p PTXASInfo) HasSpills() bool {
	return p.SpillStores > 0 || p.SpillLoads > 0
}

// TotalSpillBytes returns the sum of spill store and spill load bytes.
func (p PTXASInfo) TotalSpillBytes() int {
	return p.SpillStores + p.SpillLoads
}

var (
	rePTXASCompiling = regexp.MustCompile(`Compiling entry function '([^']+)'(?:\s+for\s+'([^']+)')?`)
	rePTXASFuncProps = regexp.MustCompile(`Function properties for\s+(\S+)`)
	rePTXASStack     = regexp.MustCompile(`(\d+)\s+bytes stack frame`)
	rePTXASSpillSt   = regexp.MustCompile(`(\d+)\s+bytes spill stores`)
	rePTXASSpillLd   = regexp.MustCompile(`(\d+)\s+bytes spill loads`)
	rePTXASRegs      = regexp.MustCompile(`Used\s+(\d+)\s+registers`)
	rePTXASSmem      = regexp.MustCompile(`(\d+)\s+bytes smem`)
	rePTXASCmem      = regexp.MustCompile(`(\d+)\s+bytes cmem\[(\d+)\]`)
)

// ParsePTXAS parses "ptxas --verbose" output into per-kernel resource entries,
// preserving order of appearance.
func ParsePTXAS(text string) []PTXASInfo {
	var out []PTXASInfo
	idxByKernel := make(map[string]int)
	curIdx := -1

	ensureKernel := func(name, arch string) int {
		if idx, ok := idxByKernel[name]; ok {
			if arch != "" && out[idx].Arch == "" {
				out[idx].Arch = normalizeArch(arch)
			}
			return idx
		}
		info := PTXASInfo{
			Kernel: name,
			Arch:   normalizeArch(arch),
		}
		out = append(out, info)
		idx := len(out) - 1
		idxByKernel[name] = idx
		return idx
	}

	for _, rawLine := range strings.Split(text, "\n") {
		line := strings.TrimSpace(rawLine)
		if line == "" {
			continue
		}
		if m := rePTXASCompiling.FindStringSubmatch(line); m != nil {
			curIdx = ensureKernel(m[1], m[2])
			continue
		}
		if m := rePTXASFuncProps.FindStringSubmatch(line); m != nil {
			name := strings.TrimRight(m[1], ":")
			curIdx = ensureKernel(name, "")
			continue
		}
		if curIdx < 0 {
			// Allow standalone resource lines without a header by synthesizing a default entry.
			if rePTXASRegs.MatchString(line) || rePTXASSpillSt.MatchString(line) || rePTXASSpillLd.MatchString(line) {
				curIdx = ensureKernel("", "")
			} else {
				continue
			}
		}

		cur := &out[curIdx]
		if m := rePTXASStack.FindStringSubmatch(line); m != nil {
			cur.StackFrame, _ = strconv.Atoi(m[1])
		}
		if m := rePTXASSpillSt.FindStringSubmatch(line); m != nil {
			cur.SpillStores, _ = strconv.Atoi(m[1])
		}
		if m := rePTXASSpillLd.FindStringSubmatch(line); m != nil {
			cur.SpillLoads, _ = strconv.Atoi(m[1])
		}
		if m := rePTXASRegs.FindStringSubmatch(line); m != nil {
			cur.Registers, _ = strconv.Atoi(m[1])
		}
		if m := rePTXASSmem.FindStringSubmatch(line); m != nil {
			cur.SmemBytes, _ = strconv.Atoi(m[1])
		}
		for _, cm := range rePTXASCmem.FindAllStringSubmatch(line, -1) {
			bytes, _ := strconv.Atoi(cm[1])
			bank, _ := strconv.Atoi(cm[2])
			if cur.CmemBytes == nil {
				cur.CmemBytes = make(map[int]int)
			}
			cur.CmemBytes[bank] = bytes
		}
	}
	return out
}

// SASSStats holds per-kernel instruction counts parsed from nvdisasm or
// cuobjdump --dump-sass text.
type SASSStats struct {
	Kernel        string         `json:"kernel"`
	Arch          string         `json:"arch,omitempty"`
	Instructions  int            `json:"instructions"`
	NOPs          int            `json:"nops,omitempty"`
	HMMA          int            `json:"hmma,omitempty"`
	QMMA          int            `json:"qmma,omitempty"`
	OMMA          int            `json:"omma,omitempty"`
	LDSM          int            `json:"ldsm,omitempty"`
	STSM          int            `json:"stsm,omitempty"`
	STSU16        int            `json:"sts_u16,omitempty"`
	STS           int            `json:"sts,omitempty"`
	LDGSTS        int            `json:"ldgsts,omitempty"`
	REDG          int            `json:"redg,omitempty"`
	REDGScalarF32 int            `json:"redg_scalar_f32,omitempty"`
	REDGVecF32    int            `json:"redg_vec_f32,omitempty"`
	BarSync       int            `json:"bar_sync,omitempty"`
	DepBarLE0     int            `json:"depbar_le_0,omitempty"`
	DepBarNonZero int            `json:"depbar_non_zero,omitempty"`
	CallRelNoinc  int            `json:"call_rel_noinc,omitempty"`
	BRA           int            `json:"bra,omitempty"`
	TMA           int            `json:"tma,omitempty"`
	OpcodeCounts  map[string]int `json:"opcode_counts,omitempty"`
}

// TotalMMA returns the sum of HMMA, QMMA, and OMMA instructions.
func (s SASSStats) TotalMMA() int {
	return s.HMMA + s.QMMA + s.OMMA
}

var (
	reSASSBanner   = regexp.MustCompile(`\.text\.([A-Za-z0-9_.$]+)`)
	reSASSFuncLine = regexp.MustCompile(`^\s*Function\s*:\s*([A-Za-z0-9_.$]+)`)
	reSASSGlobal   = regexp.MustCompile(`^\s*\.global\s+([A-Za-z0-9_.$]+)`)
	reSASSArch     = regexp.MustCompile(`(?:EF_CUDA_SM|code for sm_|sm_)(\d+[a-z]?)`)
	reSASSAddr     = regexp.MustCompile(`^/\*\s*[0-9a-fA-F]+\s*\*/\s*`)
	reSASSTrailCmt = regexp.MustCompile(`/\*.*$`)
	reSASSBrace    = regexp.MustCompile(`^\{[^}]*\}\s*`)
	reSASSPred     = regexp.MustCompile(`^@!?U?P\w*\s+`)
)

// ParseSASS parses nvdisasm or cuobjdump --dump-sass text into per-kernel
// instruction statistics.
func ParseSASS(text string) []SASSStats {
	var out []SASSStats
	idxByKernel := make(map[string]int)
	curIdx := -1
	fileArch := ""

	ensureKernel := func(name string) int {
		if idx, ok := idxByKernel[name]; ok {
			return idx
		}
		st := SASSStats{
			Kernel:       name,
			Arch:         fileArch,
			OpcodeCounts: make(map[string]int),
		}
		out = append(out, st)
		idx := len(out) - 1
		idxByKernel[name] = idx
		return idx
	}

	for _, rawLine := range strings.Split(text, "\n") {
		line := strings.TrimSpace(rawLine)
		if line == "" {
			continue
		}

		// Capture arch metadata from headerflags or cuobjdump banners.
		if strings.Contains(line, "EF_CUDA_SM") || strings.Contains(line, "code for sm_") {
			if m := reSASSArch.FindStringSubmatch(line); m != nil {
				fileArch = normalizeArch("sm_" + m[1])
				if curIdx >= 0 && out[curIdx].Arch == "" {
					out[curIdx].Arch = fileArch
				}
			}
		}

		// Detect function headers.
		if strings.HasPrefix(line, "//") && strings.Contains(line, ".text.") {
			if m := reSASSBanner.FindStringSubmatch(line); m != nil {
				curIdx = ensureKernel(m[1])
			}
			continue
		}
		if m := reSASSFuncLine.FindStringSubmatch(line); m != nil {
			curIdx = ensureKernel(m[1])
			continue
		}
		if m := reSASSGlobal.FindStringSubmatch(line); m != nil {
			curIdx = ensureKernel(m[1])
			continue
		}

		// Skip comments, directives, and labels.
		if strings.HasPrefix(line, "//") ||
			strings.HasPrefix(line, ".") ||
			strings.HasPrefix(line, "--") ||
			strings.HasPrefix(line, "code for") ||
			strings.HasPrefix(line, "Fatbin") ||
			strings.HasPrefix(line, "arch =") ||
			strings.HasPrefix(line, "code version") ||
			strings.HasPrefix(line, "host =") ||
			strings.HasPrefix(line, "compile_size") {
			continue
		}
		// Labels like "foo:" or ".L_x_0:" (but not instructions containing ":").
		if strings.HasSuffix(line, ":") && !strings.ContainsAny(line, " \t;") {
			name := strings.TrimSuffix(line, ":")
			if !strings.HasPrefix(name, ".") && !strings.HasPrefix(name, "L_") {
				curIdx = ensureKernel(name)
			}
			continue
		}

		opcode, operands, ok := parseSASSInstructionLine(line)
		if !ok {
			continue
		}

		if curIdx < 0 {
			curIdx = ensureKernel("")
		}
		st := &out[curIdx]
		classifyInstruction(st, opcode, operands)
	}
	return out
}

func parseSASSInstructionLine(line string) (opcode, operands string, ok bool) {
	s := strings.TrimSpace(line)
	// Strip leading /*0010*/ address prefix if present.
	s = reSASSAddr.ReplaceAllString(s, "")
	// Strip trailing /* 0x... */ encoding comment.
	s = reSASSTrailCmt.ReplaceAllString(s, "")
	// Strip trailing semicolon.
	s = strings.TrimSpace(strings.TrimSuffix(strings.TrimSpace(s), ";"))
	if s == "" {
		return "", "", false
	}

	// Strip optional dual-issue braces "{ ... }" or leading "{".
	s = strings.TrimPrefix(s, "{")
	s = strings.TrimSuffix(s, "}")
	s = strings.TrimSpace(s)
	if s == "" {
		return "", "", false
	}

	// Strip optional leading predicate (@P0, @!P1, @UP0) or {pred}.
	s = reSASSBrace.ReplaceAllString(s, "")
	s = reSASSPred.ReplaceAllString(s, "")
	s = strings.TrimSpace(s)
	if s == "" {
		return "", "", false
	}

	// First whitespace-delimited token is the opcode.
	// Real nvdisasm/cuobjdump SASS opcodes are uppercase (e.g. LOP3.LUT, IMAD,
	// STG.E, EXIT); reject mixed-case/lowercase prose such as systemd-run
	// stderr ("Running as unit: ...").
	fields := strings.Fields(s)
	if len(fields) == 0 {
		return "", "", false
	}
	rawOp := fields[0]
	if rawOp != strings.ToUpper(rawOp) {
		return "", "", false
	}
	op := rawOp
	// Valid SASS opcodes start with an uppercase ASCII letter and contain only
	// uppercase letters, digits, dots, or underscores.
	if !isSASSOpcode(op) {
		return "", "", false
	}
	rest := strings.TrimSpace(strings.TrimPrefix(s, fields[0]))
	return op, rest, true
}

func isSASSOpcode(tok string) bool {
	if len(tok) < 2 {
		return false
	}
	if tok[0] < 'A' || tok[0] > 'Z' {
		return false
	}
	for i := 1; i < len(tok); i++ {
		c := tok[i]
		if !((c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '.' || c == '_') {
			return false
		}
	}
	return true
}

func classifyInstruction(st *SASSStats, op, operands string) {
	base := op
	if dot := strings.IndexByte(op, '.'); dot >= 0 {
		base = op[:dot]
	}

	if base == "NOP" {
		st.NOPs++
		return
	}

	st.Instructions++
	if st.OpcodeCounts == nil {
		st.OpcodeCounts = make(map[string]int)
	}
	st.OpcodeCounts[base]++

	switch base {
	case "HMMA":
		st.HMMA++
	case "QMMA":
		st.QMMA++
	case "OMMA":
		st.OMMA++
	case "LDSM":
		st.LDSM++
	case "STSM":
		st.STSM++
	case "STS":
		st.STS++
		if isSTSU16(op) {
			st.STSU16++
		}
	case "LDGSTS":
		st.LDGSTS++
	case "REDG":
		st.REDG++
		if isREDGVecF32(op) {
			st.REDGVecF32++
		} else if isREDGScalarF32(op) {
			st.REDGScalarF32++
		}
	case "BAR":
		if strings.HasPrefix(op, "BAR.SYNC") {
			st.BarSync++
		}
	case "DEPBAR":
		if strings.HasPrefix(op, "DEPBAR.LE") {
			if isDepBarWaitZero(operands) {
				st.DepBarLE0++
			} else {
				st.DepBarNonZero++
			}
		}
	case "CALL":
		if strings.Contains(op, "NOINC") || strings.HasPrefix(op, "CALL.REL") {
			st.CallRelNoinc++
		}
	case "BRA":
		st.BRA++
	case "UBLKCP", "UTMALDG", "UTMASTG", "UTMACCTL", "UTMAPF":
		st.TMA++
	}
}

func isSTSU16(op string) bool {
	return strings.Contains(op, ".U16") || strings.Contains(op, ".S16") || strings.HasSuffix(op, ".16")
}

func isREDGVecF32(op string) bool {
	if !strings.Contains(op, "F32") {
		return false
	}
	return strings.Contains(op, ".V2") ||
		strings.Contains(op, ".V4") ||
		strings.Contains(op, ".64") ||
		strings.Contains(op, ".128") ||
		strings.Contains(op, "F32X2") ||
		strings.Contains(op, "F32X4")
}

func isREDGScalarF32(op string) bool {
	return strings.Contains(op, "F32") && !isREDGVecF32(op)
}

// isDepBarWaitZero reports whether DEPBAR.LE operands wait for count 0
// (for example "SB0, 0x0", "SB0, 0", or "0").
func isDepBarWaitZero(operands string) bool {
	ops := strings.TrimSpace(operands)
	if ops == "" {
		return false
	}
	parts := strings.Split(ops, ",")
	last := strings.TrimSpace(parts[len(parts)-1])
	// Strip optional trailing modifiers or comments.
	if fields := strings.Fields(last); len(fields) > 0 {
		last = fields[0]
	}
	v, err := strconv.ParseInt(last, 0, 64)
	if err != nil {
		return false
	}
	return v == 0
}
