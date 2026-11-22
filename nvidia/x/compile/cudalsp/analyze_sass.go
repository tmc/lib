package cudalsp

import (
	"fmt"
	"regexp"
	"strconv"
	"strings"

	"github.com/tmc/lib/nvidia/x/isa/sass"
)

var sassComments = regexp.MustCompile(`(?s)//[^\n]*|/\*.*?\*/`)

var reSASSAddr = regexp.MustCompile(`/\*\s*([0-9a-fA-F]+)\s*\*/`)

func analyzeSASSDoc(doc *Document, opts EngineOptions) {
	dis, err := sass.Parse(strings.NewReader(doc.Text))
	if err == nil && !doc.Virtual && len(dis.Functions) == 0 && strings.TrimSpace(sassComments.ReplaceAllString(doc.Text, "")) != "" {
		err = fmt.Errorf("no SASS functions or instructions found")
	}
	if err != nil {
		// Virtual cubin summary fallback comments have no functions; only report
		// parse error on real SASS files.
		if !doc.Virtual {
			line := max(0, extractLineNumber(err.Error(), 1)-1)
			doc.Diagnostics = append(doc.Diagnostics, Diagnostic{
				Range:    lineRange(doc.Text, line),
				Severity: SeverityError,
				Code:     "sass.parse",
				Source:   "cudalsp/sass",
				Message:  err.Error(),
			})
		}
		return
	}

	sd := &sassDocAnalysis{
		Disassembly: dis,
		LineByPC:    make(map[string]map[uint64]int),
		PCByLine:    make(map[int]sassLineRef),
		CFGs:        make(map[string]*sass.CFG),
	}
	doc.sassData = sd

	// Map each instruction PC to its exact 0-based line in doc.Text.
	indexSASSLines(doc.Text, dis, sd)

	sharedLim := sass.SharedLimit{Bytes: 48 * 1024, MaxBlockX: 1024}
	if opts.SharedLimit != nil {
		sharedLim = *opts.SharedLimit
	}
	block := opts.BlockDims
	maxThreads := opts.MaxThreads
	if maxThreads <= 0 {
		maxThreads = 1024
	}

	for _, fn := range dis.Functions {
		if cfg, err := sass.NewCFG(fn); err == nil {
			sd.CFGs[fn.Name] = cfg
		}
		if accesses, err := sass.CheckSharedBounds(fn, sharedLim); err == nil {
			for _, a := range accesses {
				line := sd.lineFor(fn.Name, a.Address)
				switch a.Verdict {
				case sass.SharedOutOfBounds:
					doc.Diagnostics = append(doc.Diagnostics, Diagnostic{
						Range:    lineRange(doc.Text, line),
						Severity: SeverityError,
						Code:     "sass.shared_oob",
						Source:   "cudalsp/sass",
						Message:  a.String(),
					})
				case sass.SharedUnknown:
					doc.Diagnostics = append(doc.Diagnostics, Diagnostic{
						Range:    lineRange(doc.Text, line),
						Severity: SeverityHint,
						Code:     "sass.shared_unknown",
						Source:   "cudalsp/sass",
						Message:  a.String(),
					})
				}
			}
		}
		if issues, err := sass.CheckBarriers(fn, block, maxThreads); err == nil {
			for _, is := range issues {
				line := sd.lineFor(fn.Name, is.Address)
				sev := SeverityHint
				code := "sass.barrier_undecided"
				if is.Proved {
					sev = SeverityError
					code = "sass.barrier_divergent"
				}
				doc.Diagnostics = append(doc.Diagnostics, Diagnostic{
					Range:    lineRange(doc.Text, line),
					Severity: sev,
					Code:     code,
					Source:   "cudalsp/sass",
					Message:  is.String(),
				})
			}
		}
	}
}

func (sd *sassDocAnalysis) lineFor(fnName string, addr uint64) int {
	if m := sd.LineByPC[fnName]; m != nil {
		if line, ok := m[addr]; ok {
			return line
		}
	}
	return 0
}

func indexSASSLines(text string, dis *sass.Disassembly, sd *sassDocAnalysis) {
	lines := strings.Split(text, "\n")
	curFn := ""
	if len(dis.Functions) == 1 {
		curFn = dis.Functions[0].Name
	}
	fnByName := make(map[string]*sass.Function, len(dis.Functions))
	instByFnPC := make(map[string]map[uint64]sass.Instruction, len(dis.Functions))
	for _, fn := range dis.Functions {
		fnByName[fn.Name] = fn
		sd.LineByPC[fn.Name] = make(map[uint64]int, len(fn.Instructions))
		im := make(map[uint64]sass.Instruction, len(fn.Instructions))
		for _, in := range fn.Instructions {
			im[in.Address] = in
		}
		instByFnPC[fn.Name] = im
	}

	for lineIdx, raw := range lines {
		trimmed := strings.TrimSpace(raw)
		if rest, ok := strings.CutPrefix(trimmed, ".text."); ok {
			if name, _, ok := strings.Cut(rest, ":"); ok {
				name = strings.TrimSpace(name)
				if _, exists := fnByName[name]; exists {
					curFn = name
					continue
				}
			}
		}
		if rest, ok := strings.CutPrefix(trimmed, "Function :"); ok {
			name := strings.TrimSpace(rest)
			if _, exists := fnByName[name]; exists {
				curFn = name
				continue
			}
		}
		if curFn == "" {
			continue
		}
		if m := reSASSAddr.FindStringSubmatch(trimmed); len(m) == 2 {
			addr, err := strconv.ParseUint(m[1], 16, 64)
			if err != nil {
				continue
			}
			if _, exists := sd.LineByPC[curFn][addr]; !exists {
				sd.LineByPC[curFn][addr] = lineIdx
				if inst, ok := instByFnPC[curFn][addr]; ok {
					sd.PCByLine[lineIdx] = sassLineRef{Func: fnByName[curFn], Inst: inst}
				}
			}
		}
	}
}
