package cudaview

import (
	"path"
	"strconv"
	"strings"

	"github.com/tmc/lib/nvidia/x/isa/ptx"
	"github.com/tmc/lib/nvidia/x/isa/sass"
)

// Annotate resolves instruction and source identities from retained text.
// Missing source file identities remain empty; a line number alone is not a match.
func Annotate(tier *PipelineTier) {
	var text strings.Builder
	for i, l := range tier.Lines {
		if i > 0 {
			text.WriteByte('\n')
		}
		text.WriteString(l.Text)
	}
	switch tier.Language {
	case "go", "cuda":
		for i := range tier.Lines {
			tier.Lines[i].SourceFile = sourceName(tier.FileName)
			tier.Lines[i].SourceLine = tier.Lines[i].Num
		}
	case "mlir":
		locs, _ := mlirLocations(strings.Split(text.String(), "\n"))
		for i, loc := range locs {
			if len(loc.points) > 0 {
				tier.Lines[i].Locations = loc.points
				tier.Lines[i].SourceFile = sourceName(loc.points[0].File)
				tier.Lines[i].SourceLine = loc.points[0].Line
			}
		}
	case "ptx":
		module, err := ptx.ParseString(text.String())
		if err != nil {
			return
		}
		for _, kernel := range module.Kernels {
			for _, inst := range kernel.Instructions {
				if inst.Line < 1 || inst.Line > len(tier.Lines) {
					continue
				}
				line := &tier.Lines[inst.Line-1]
				line.SourceFile = sourceName(inst.Loc.File)
				line.SourceLine = inst.Loc.Line
				if inst.Loc.File != "" && inst.Loc.Line > 0 {
					line.Locations = []SourceLocation{{File: inst.Loc.File, Line: inst.Loc.Line, Col: inst.Loc.Column}}
				}
				for _, frame := range inst.InlinedAt {
					if frame.File != "" && frame.Line > 0 {
						line.Locations = append(line.Locations, SourceLocation{File: frame.File, Line: frame.Line, Col: frame.Column, Frame: "caller"})
					}
				}
				line.Opcode = inst.Opcode
				line.Predicate = inst.Predicate
				line.Operands = inst.Operands
				line.Kernel = kernel.Name
			}
		}
	case "sass":
		disasm, err := sass.ParseString(text.String())
		if err != nil {
			return
		}
		type entry struct {
			kernel string
			inst   sass.Instruction
		}
		entries := make(map[string][]entry)
		for _, fn := range disasm.Functions {
			for _, inst := range fn.Instructions {
				key := strings.TrimSpace(inst.Raw)
				entries[key] = append(entries[key], entry{fn.Name, inst})
			}
		}
		for i := range tier.Lines {
			line := &tier.Lines[i]
			key := strings.TrimSpace(line.Text)
			queue := entries[key]
			if len(queue) == 0 {
				continue
			}
			e := queue[0]
			entries[key] = queue[1:]
			line.SourceFile = sourceName(e.inst.SourceFile)
			if e.inst.SourceFile != "" {
				line.SourceLine = e.inst.SourceLine
				line.Locations = []SourceLocation{{File: e.inst.SourceFile, Line: e.inst.SourceLine}}
				if e.inst.InlinedFile != "" && e.inst.InlinedLine > 0 {
					line.Locations = append(line.Locations, SourceLocation{File: e.inst.InlinedFile, Line: e.inst.InlinedLine})
				}
			}
			line.PTXLine = e.inst.PTXLine
			if line.Offset == "" {
				line.Offset = "0x" + strconv.FormatUint(e.inst.Address, 16)
			}
			line.Kernel = e.kernel
			line.Opcode = e.inst.Opcode
			line.SpillKind = SpillKind(line.Opcode)
			line.Predicate = e.inst.Predicate
			line.Operands = e.inst.Operands
			if e.inst.Encoding.Present() {
				line.Encoding = e.inst.Encoding.String()
			}
		}
	}
}

// sourceName is the name by which every tier refers to a source file. The
// PTX and the disassembly record the path the compiler was given, which is a
// build-host path; the listings name the file as the capture bundles it. Only
// the base name is common to all of them.
func sourceName(file string) string {
	if file == "" {
		return ""
	}
	return path.Base(file)
}
