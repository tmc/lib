package main

import (
	"fmt"
	"path/filepath"
	"slices"
	"strconv"
	"strings"

	"github.com/tmc/lib/nvidia/internal/capturefiles"
	"github.com/tmc/lib/nvidia/internal/cudaview"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
)

// sampledSource holds the intermediate frames for one observed instruction.
// Tile IR files embedded by tileiras can have opaque names. Keep the source
// in the inspector's plain-text field, never in HTML.
type sampledSource struct {
	ptx  int
	tile string
}

func (m *sassStallMap) bindSource(t cudaview.PipelineTier) {
	if len(m.source) == 0 {
		return
	}
	for i := range t.Lines {
		l := &t.Lines[i]
		pc, err := strconv.ParseUint(strings.TrimPrefix(l.Offset, "0x"), 16, 64)
		if err != nil {
			continue
		}
		src := m.source[pcResolveKey{l.Kernel, pc}]
		if l.PTXLine == 0 {
			l.PTXLine = src.ptx
		}
		if src.tile != "" {
			if l.HoverDoc != "" {
				l.HoverDoc += "\n"
			}
			l.HoverDoc += src.tile
		}
	}
}

// instructionListing displays the verified subset of a module retained by
// the sampler. Read the location on each record independently: unlike an
// nvdisasm directive, a table entry's location never carries to the next PC.
func instructionListing(mod cudaprof.Module, table *cudaprof.InstructionTable) cudaview.PipelineTier {
	t := cudaview.PipelineTier{Name: "SASS", Language: "sass", FileName: mod.Code.Instructions}
	for _, fn := range table.Disassembly().Functions {
		t.Lines = append(t.Lines, cudaview.PipelineLine{Num: len(t.Lines) + 1, Text: "Function : " + fn.Name, Kernel: fn.Name, SemanticTag: "entry"})
		for _, inst := range fn.Instructions {
			l := cudaview.PipelineLine{
				Num: len(t.Lines) + 1, Kernel: fn.Name, Opcode: inst.Opcode, Predicate: inst.Predicate, Operands: inst.Operands,
				Offset: fmt.Sprintf("%04x", inst.Address), Text: fmt.Sprintf("/*%04x*/ %s", inst.Address, capturefiles.Instruction(inst)),
				SpillKind: cudaview.SpillKind(inst.Opcode),
			}
			if inst.SourceFile != "" && inst.SourceLine > 0 {
				l.SourceFile, l.SourceLine = filepath.Base(inst.SourceFile), inst.SourceLine
				l.Locations = []cudaview.SourceLocation{{File: inst.SourceFile, Line: inst.SourceLine}}
				if inst.InlinedFile != "" && inst.InlinedLine > 0 {
					l.Locations = append(l.Locations, cudaview.SourceLocation{File: inst.InlinedFile, Line: inst.InlinedLine})
				}
			}
			t.Lines = append(t.Lines, l)
		}
	}
	return t
}

// goSource prefers a retained kernel source over the Go launcher. A compiler
// path may include a build directory absent from the capture, but a base
// name shared by several snapshots is not enough to choose one.
func goSource(cap *cudaprof.Capture, sass cudaview.PipelineTier) (name, diagnostic string) {
	referenced := map[string]bool{}
	for _, l := range sass.Lines {
		if l.SourceLine > 0 && strings.HasSuffix(l.SourceFile, ".go") {
			referenced[l.SourceFile] = true
		}
	}
	var sources, matches []string
	for file := range cap.Files {
		if !strings.HasSuffix(file, ".go") || strings.HasSuffix(file, "_test.go") {
			continue
		}
		sources = append(sources, file)
		if referenced[filepath.Base(file)] {
			matches = append(matches, file)
		}
	}
	if len(matches) == 1 {
		return matches[0], ""
	}
	if len(matches) > 1 {
		return "", "ambiguous Go source snapshots for the retained SASS; no Go listing selected"
	}
	if slices.Contains(sources, "workload.go") {
		return "workload.go", ""
	}
	if len(sources) == 1 {
		return sources[0], ""
	}
	if len(sources) > 1 {
		return "", "ambiguous Go source snapshots; no Go listing selected"
	}
	return "", ""
}

// kernelGoLines selects the retained source positions of the kernel and
// its host launches. The denominator is the whole kernel, including PCs
// without source information. Do not average percentages across kernels.
func kernelGoLines(src, sass cudaview.PipelineTier, kernel string, stalls *sassStallMap) []cudaview.PipelineLine {
	sites := make(map[cudaview.SourceLocation]*pcStallInfo)
	for _, l := range sass.Lines {
		if l.Kernel != kernel || len(l.Locations) == 0 || !strings.HasSuffix(l.Locations[0].File, ".go") {
			continue
		}
		loc := l.Locations[0]
		sum := sites[loc]
		if sum == nil {
			sum = &pcStallInfo{breakdown: make(map[string]int64)}
			sites[loc] = sum
		}
		pc, err := strconv.ParseUint(strings.TrimPrefix(l.Offset, "0x"), 16, 64)
		if err != nil {
			continue
		}
		if info, _ := stalls.lookup(kernel, pc); info != nil {
			sum.totalStalls += info.totalStalls
			for reason, n := range info.breakdown {
				sum.breakdown[reason] += n
			}
		}
	}
	var lines []cudaview.PipelineLine
	for _, l := range src.Lines {
		var info *pcStallInfo
		if len(l.Locations) > 0 {
			info = sites[l.Locations[0]]
		}
		if info != nil && stalls != nil {
			setLineStalls(&l, info, stalls.kernelTotals[kernel])
		}
		if info != nil || strings.Contains(strings.ToLower(l.Text), strings.ToLower(kernel)) {
			lines = append(lines, l)
		}
	}
	return lines
}

func setLineStalls(line *cudaview.PipelineLine, info *pcStallInfo, total int64) {
	if info == nil || info.totalStalls == 0 || total <= 0 {
		return
	}
	line.StallPct = 100 * float64(info.totalStalls) / float64(total)
	line.StallBreakdown = make(map[string]float64, len(info.breakdown))
	for reason, count := range info.breakdown {
		line.StallBreakdown[reason] = 100 * float64(count) / float64(total)
	}
	line.StallTooltip = formatStallTooltip(line.StallPct, line.StallBreakdown, info.totalStalls)
}
