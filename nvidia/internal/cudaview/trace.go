package cudaview

import (
	"encoding/json"
	"fmt"
	"path"
	"slices"
	"strconv"
	"strings"

	"github.com/tmc/lib/nvidia/x/isa/sass"
)

// MLIRFiles finds a single raw MLIR dump and its optional cleaned companion.
// The preferred name is used only when it names a textual MLIR artifact.
func MLIRFiles(files map[string][]byte, preferred string) (raw, clean string) {
	for name := range files {
		if !strings.EqualFold(path.Ext(name), ".mlir") {
			continue
		}
		if cleanMLIRName(name) {
			if clean == "" || name < clean {
				clean = name
			}
		} else if raw == "" || name < raw {
			raw = name
		}
	}
	if _, ok := files[preferred]; ok && strings.EqualFold(path.Ext(preferred), ".mlir") && !cleanMLIRName(preferred) {
		raw = preferred
	}
	if raw == "" {
		return clean, ""
	}
	return raw, clean
}

func cleanMLIRName(name string) bool {
	stem := strings.TrimSuffix(strings.ToLower(path.Base(name)), ".mlir")
	for _, suffix := range []string{".clean", "-clean", "_clean", ".cleaned", "-cleaned", "_cleaned"} {
		if strings.HasSuffix(stem, suffix) {
			return true
		}
	}
	return false
}

// MLIRListings uses a supplied clean dump when its operation lines match the
// raw projection in order. An inconsistent dump falls back to the projection.
func MLIRListings(rawName, rawText, cleanName, cleanText string) (PipelineTier, PipelineTier) {
	raw, clean := MLIRTiers(rawName, rawText)
	if cleanName == "" {
		return raw, clean
	}
	_, supplied := MLIRTiers(cleanName, cleanText)
	if len(supplied.Lines) != len(clean.Lines) {
		return raw, clean
	}
	for i, line := range supplied.Lines {
		if mlirBody(line.Text) != mlirBody(clean.Lines[i].Text) {
			return raw, clean
		}
	}
	clean.FileName = cleanName
	for i, line := range supplied.Lines {
		clean.Lines[i].Text = line.Text
	}
	return raw, clean
}

func mlirBody(line string) string {
	for i := 0; i < len(line); i++ {
		if line[i] == '"' {
			end := mlirQuoteEnd(line, i)
			if end == 0 {
				break
			}
			i = end - 1
		} else if strings.HasPrefix(line[i:], "//") {
			return strings.TrimSpace(line[:i])
		}
	}
	return strings.TrimSpace(line)
}

func sourceLocationKey(loc SourceLocation) string {
	if loc.File == "" || loc.Line <= 0 {
		return ""
	}
	return path.Clean(strings.ReplaceAll(loc.File, `\`, "/")) + ":" + strconv.Itoa(loc.Line)
}

// bindGoSource attaches the compiler's path only to positions named by
// SASS. A repeated base name with different build paths is ambiguous.
func bindGoSource(tiers []PipelineTier) bool {
	files := make(map[string]string)
	sites := make(map[SourceLocation]bool)
	for _, tier := range tiers {
		if tier.Language != "sass" {
			continue
		}
		for _, l := range tier.Lines {
			if len(l.Locations) == 0 {
				continue
			}
			loc := l.Locations[0]
			if loc.Line <= 0 || !strings.HasSuffix(loc.File, ".go") {
				continue
			}
			name := sourceName(loc.File)
			if old, ok := files[name]; ok && old != loc.File {
				files[name] = ""
			} else {
				files[name] = loc.File
			}
			sites[SourceLocation{File: loc.File, Line: loc.Line}] = true
		}
	}
	for _, tier := range tiers {
		if tier.Language != "go" {
			continue
		}
		file := files[sourceName(tier.FileName)]
		for i := range tier.Lines {
			l := &tier.Lines[i]
			loc := SourceLocation{File: file, Line: l.Num}
			if sites[loc] {
				l.Locations = []SourceLocation{loc}
			}
		}
	}
	return len(sites) != 0
}

// BindTraceLinks assigns trace identities to Go, MLIR, PTX and SASS rows.
// Source paths are retained verbatim in the inspector. Matching uses
// normalized paths, never an unqualified line number.
func BindTraceLinks(tiers []PipelineTier) {
	var hasMLIR bool
	for _, t := range tiers {
		hasMLIR = hasMLIR || t.Language == "mlir-raw"
	}
	bindGoSource(tiers)
	for _, tier := range tiers {
		for i := range tier.Lines {
			line := &tier.Lines[i]
			var keys []string
			for _, loc := range line.Locations {
				if key := sourceLocationKey(loc); key != "" {
					keys = append(keys, "src:"+key)
				}
			}
			if key := sourceLocationKey(line.ArtifactLocation); key != "" {
				keys = append(keys, "src:"+key)
			}
			switch {
			case tier.Language == "go" || tier.Language == "cuda" || tier.Language == "mlir":
				if key := sourceLocationKey(SourceLocation{File: tier.FileName, Line: line.Num}); key != "" {
					keys = append(keys, "src:"+key)
				}
			case tier.Language == "mlir-raw" || tier.Language == "mlir-clean":
				if line.RawLine > 0 {
					keys = append(keys, "raw:"+strconv.Itoa(line.RawLine))
					if line.OperationLine > 0 {
						keys = append(keys, "op:"+strconv.Itoa(line.OperationLine))
					}
				}
				if tier.Language == "mlir-clean" && tier.FileName != line.ArtifactLocation.File {
					if key := sourceLocationKey(SourceLocation{File: tier.FileName, Line: line.Num}); key != "" {
						keys = append(keys, "src:"+key)
					}
				}
			case tier.Language == "ptx" && line.Opcode != "" && line.Kernel != "":
				keys = append(keys, ptxTraceKey(line.Kernel, line.Num))
			case tier.Language == "sass" && line.PTXLine > 0 && line.Kernel != "":
				keys = append(keys, ptxTraceKey(line.Kernel, line.PTXLine))
			}
			slices.Sort(keys)
			line.TraceKeys = slices.Compact(keys)
		}
	}
	if !hasMLIR {
		return
	}
	idx := IndexSpills(tiers)
	rollups := make(map[int]SpillRollup)
	for _, tier := range tiers {
		if tier.Language != "sass" {
			continue
		}
		for i := range tier.Lines {
			line := &tier.Lines[i]
			if line.Opcode == "" {
				continue
			}
			pc, err := strconv.ParseUint(strings.TrimPrefix(line.Offset, "0x"), 16, 64)
			if err != nil {
				continue
			}
			inst := sass.Instruction{Address: pc, PTXLine: line.PTXLine}
			if len(line.Locations) > 0 {
				inst.SourceFile, inst.SourceLine = line.Locations[0].File, line.Locations[0].Line
			}
			if len(line.Locations) > 1 {
				inst.InlinedFile, inst.InlinedLine = line.Locations[1].File, line.Locations[1].Line
			}
			trace := idx.Trace(line.Kernel, inst)
			line.SpillKind = SpillKind(line.Opcode)
			if line.SpillKind != "" {
				line.SpillTrace = &trace
			}
			if len(trace.Frames) > 0 {
				line.Locations = trace.Frames
			}
			for _, origin := range trace.Origins {
				r := rollups[origin.RawLine]
				r.SASS++
				switch line.SpillKind {
				case "STL":
					r.STL++
				case "LDL":
					r.LDL++
				}
				rollups[origin.RawLine] = r
			}
		}
	}
	for _, tier := range tiers {
		if tier.Language != "mlir-raw" && tier.Language != "mlir-clean" {
			continue
		}
		for i := range tier.Lines {
			line := &tier.Lines[i]
			line.Rollup = rollups[line.RawLine]
		}
	}
}

func ptxTraceKey(kernel string, line int) string { return fmt.Sprintf("ptx:%s:%d", kernel, line) }

func snapshotJSON(value any) string {
	data, _ := json.Marshal(value)
	return string(data)
}

// SpillKind identifies SASS local loads and stores, including .LOCAL forms.
func SpillKind(line string) string {
	for _, token := range strings.Fields(line) {
		op := strings.TrimSuffix(token, ";")
		if strings.HasPrefix(op, "/*") || strings.HasPrefix(op, "@") {
			continue
		}
		if sass.ClassifyRole(op) != sass.RoleLocalMem {
			return ""
		}
		switch sass.BaseOpcode(op) {
		case "STL", "STLK", "ST":
			return "STL"
		case "LDL", "LDLK", "LD":
			return "LDL"
		}
		return ""
	}
	return ""
}

// SpillRollup counts instructions correlated to an MLIR operation.
type SpillRollup struct {
	SASS int `json:"sass,omitempty"`
	STL  int `json:"stl,omitempty"`
	LDL  int `json:"ldl,omitempty"`
}

// SpillOrigin describes a source-correlated candidate MLIR operation. More
// than one operation can share the compiler's source line.
type SpillOrigin struct {
	RawLine   int              `json:"raw_line"`
	CleanLine int              `json:"clean_line"`
	Operation string           `json:"operation"`
	Kernel    string           `json:"-"`
	Source    []SourceLocation `json:"source,omitempty"`
}

// SpillTrace joins retained source coordinates with PTX and MLIR lines.
// Missing locations leave the corresponding evidence empty.
type SpillTrace struct {
	SASSLine int              `json:"sass_line,omitempty"`
	PTXLines []int            `json:"ptx_lines,omitempty"`
	Frames   []SourceLocation `json:"frames,omitempty"`
	Origins  []SpillOrigin    `json:"origins,omitempty"`
}

// SpillIndex indexes one build's retained artifacts for repeated lookups.
type SpillIndex struct {
	ptxByKey  map[string][]PipelineLine
	ptxByLine map[int]PipelineLine
	mlirByKey map[string][]SpillOrigin
	sassByPC  map[string]map[uint64]int
}

// IndexSpills builds source and instruction indexes from annotated tiers.
func IndexSpills(tiers []PipelineTier) *SpillIndex {
	idx := &SpillIndex{
		ptxByKey: make(map[string][]PipelineLine), ptxByLine: make(map[int]PipelineLine),
		mlirByKey: make(map[string][]SpillOrigin), sassByPC: make(map[string]map[uint64]int),
	}
	for _, tier := range tiers {
		anchors := make(map[int]PipelineLine)
		if tier.Language == "mlir-clean" {
			for _, line := range tier.Lines {
				anchors[line.RawLine] = line
			}
		}
		for _, line := range tier.Lines {
			switch tier.Language {
			case "ptx":
				if line.Opcode == "" {
					continue
				}
				idx.ptxByLine[line.Num] = line
				for _, loc := range line.Locations {
					if key := sourceLocationKey(loc); key != "" {
						idx.ptxByKey[key] = append(idx.ptxByKey[key], line)
					}
				}
			case "mlir-clean":
				if len(line.Locations) == 0 {
					continue
				}
				op := line
				if a, ok := anchors[line.OperationLine]; ok {
					op = a
				}
				origin := SpillOrigin{RawLine: op.RawLine, CleanLine: op.Num, Operation: mlirBody(op.Text), Kernel: op.Kernel, Source: op.Locations}
				keys := append([]SourceLocation{line.ArtifactLocation}, line.Locations...)
				if tier.FileName != "" && tier.FileName != line.ArtifactLocation.File {
					keys = append(keys, SourceLocation{File: tier.FileName, Line: line.Num})
				}
				for _, loc := range keys {
					if key := sourceLocationKey(loc); key != "" {
						idx.mlirByKey[key] = append(idx.mlirByKey[key], origin)
					}
				}
			case "sass":
				pc, err := strconv.ParseUint(strings.TrimPrefix(line.Offset, "0x"), 16, 64)
				if err != nil || line.Kernel == "" {
					continue
				}
				if idx.sassByPC[line.Kernel] == nil {
					idx.sassByPC[line.Kernel] = make(map[uint64]int)
				}
				idx.sassByPC[line.Kernel][pc] = line.Num
			}
		}
	}
	return idx
}

// Trace returns the retained locations for one instruction. An explicit PTX
// listing binding is preferred over source-line matching.
func (idx *SpillIndex) Trace(kernel string, inst sass.Instruction) SpillTrace {
	trace := SpillTrace{SASSLine: idx.sassByPC[kernel][inst.Address]}
	source := []SourceLocation{{File: inst.SourceFile, Line: inst.SourceLine},
		{File: inst.InlinedFile, Line: inst.InlinedLine}}
	ptxSeen := make(map[int]bool)
	add := func(line PipelineLine) {
		if line.Kernel != kernel || ptxSeen[line.Num] {
			return
		}
		ptxSeen[line.Num] = true
		trace.PTXLines = append(trace.PTXLines, line.Num)
		source = append(source, line.Locations...)
		if len(trace.Frames) == 0 {
			trace.Frames = line.Locations
		}
	}
	if line, ok := idx.ptxByLine[inst.PTXLine]; ok && line.Kernel == kernel {
		add(line)
	} else {
		for _, loc := range source {
			for _, line := range idx.ptxByKey[sourceLocationKey(loc)] {
				add(line)
			}
		}
	}
	// Prefer the innermost PTX frame when available. A shared outer callsite
	// may be present on many operations and must not steal a precise match.
	if len(trace.Frames) > 0 {
		source = append(append([]SourceLocation(nil), trace.Frames...), source...)
	}
	for _, loc := range source {
		key := sourceLocationKey(loc)
		if key == "" {
			continue
		}
		var primary, fallback []SpillOrigin
		seen := make(map[int]bool)
		for _, origin := range idx.mlirByKey[key] {
			if seen[origin.RawLine] || (origin.Kernel != "" && origin.Kernel != kernel) {
				continue
			}
			seen[origin.RawLine] = true
			if sourceLocationKey(origin.Source[0]) == key {
				primary = append(primary, origin)
			} else {
				fallback = append(fallback, origin)
			}
		}
		if len(primary) > 0 {
			trace.Origins = primary
			break
		}
		if len(fallback) > 0 && len(trace.Origins) == 0 {
			trace.Origins = fallback
		}
	}
	slices.Sort(trace.PTXLines)
	slices.SortFunc(trace.Origins, func(a, b SpillOrigin) int { return a.RawLine - b.RawLine })
	return trace
}
