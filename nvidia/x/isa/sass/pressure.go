package sass

import (
	"bufio"
	"bytes"
	"context"
	"fmt"
	"io"
	"strconv"
	"strings"
)

// RegisterPressure records live register counts at a specific instruction.
type RegisterPressure struct {
	GPR   int // Live General Purpose Registers (GPR)
	Pred  int // Live Predicate registers (PRED)
	UGPR  int // Live Uniform GPRs (UGPR, sm_70+)
	UPred int // Live Uniform Predicate registers (UPRED, sm_70+)
}

// ParseLifeRangeCount parses nvdisasm output formatted with --life-range-mode count.
// It returns a map of kernel name to instruction address to RegisterPressure.
//
// In count mode, nvdisasm formats trailing table columns:
//
//	/*0000*/ LDC R1, c[0x0][0x37c] ; // |   1   |        |        |         |
//
// nvdisasm prints a header row naming the columns before each function's
// instructions, and leaves out a column for a register class the function
// does not use: an sm_121a kernel with no predicates is counted under
// "GPR | UGPR | UPRED". The header decides which count each cell is. A
// listing with no header is read in the order GPR, PRED, UGPR, UPRED. A
// blank cell represents zero, and a column name this package does not know
// is an error.
//
// ParseLifeRangeCount keys kernels by the names Parse reads. It returns an
// error for a ".text." label or a ".section" directive Parse refuses as
// malformed, as it does for other input it cannot read, rather than keying
// the instructions that follow under a guessed name.
func ParseLifeRangeCount(r io.Reader) (map[string]map[uint64]RegisterPressure, error) {
	scanner := bufio.NewScanner(r)
	res := make(map[string]map[uint64]RegisterPressure)

	var curKernel string
	columns := lifeRangeColumns
	for scanner.Scan() {
		line := scanner.Text()
		trimmed := strings.TrimSpace(line)
		if trimmed == "" {
			continue
		}

		if malformedTextLabel(trimmed) {
			return nil, fmt.Errorf("cudasass: malformed label %q", trimmed)
		}
		if malformedSectionDirective(trimmed) {
			return nil, fmt.Errorf("cudasass: malformed section directive %q", trimmed)
		}
		if fnName := extractFunctionName(trimmed); fnName != "" {
			curKernel = fnName
			if res[curKernel] == nil {
				res[curKernel] = make(map[uint64]RegisterPressure)
			}
			continue
		}

		// Look for instruction offset /*hhhh*/ or /* 0xhhhh */
		closeIdx := findAddressCommentEnd(trimmed)
		if closeIdx == -1 {
			if names, ok, err := lifeRangeHeader(line); err != nil {
				return nil, err
			} else if ok {
				columns = names
			}
			continue
		}
		addrStr := strings.TrimSpace(trimmed[2:closeIdx])
		addrStr = strings.TrimPrefix(addrStr, "0x")
		addr, err := strconv.ParseUint(addrStr, 16, 64)
		if err != nil {
			continue
		}

		// Look for comment delimiter // followed by table columns | col1 | col2 | ...
		commentIdx := strings.Index(line, "//")
		if commentIdx == -1 {
			continue
		}
		comment := strings.TrimSpace(line[commentIdx+2:])
		if !strings.HasPrefix(comment, "|") {
			continue
		}

		var press RegisterPressure
		for i, cell := range strings.Split(comment, "|")[1:] {
			if i >= len(columns) {
				break
			}
			n, err := parseCountCell(cell)
			if err != nil {
				return nil, fmt.Errorf("cudasass: address 0x%04x: %w", addr, err)
			}
			*press.field(columns[i]) = n
		}

		kernelKey := curKernel
		if kernelKey == "" {
			kernelKey = "default"
		}
		if res[kernelKey] == nil {
			res[kernelKey] = make(map[uint64]RegisterPressure)
		}
		res[kernelKey][addr] = press
	}

	if err := scanner.Err(); err != nil {
		return nil, fmt.Errorf("cudasass: scan life range: %w", err)
	}
	return res, nil
}

// lifeRangeColumns is the column order of a listing with no header row.
var lifeRangeColumns = []string{"GPR", "PRED", "UGPR", "UPRED"}

// field returns the count a life-range column name holds.
func (p *RegisterPressure) field(name string) *int {
	switch name {
	case "GPR":
		return &p.GPR
	case "PRED":
		return &p.Pred
	case "UGPR":
		return &p.UGPR
	}
	return &p.UPred
}

// lifeRangeHeader reads a header row such as "// | GPR | UGPR | UPRED |"
// and returns its column names. It reports false for any other line, and
// an error for a header naming a column this package does not know.
func lifeRangeHeader(line string) ([]string, bool, error) {
	i := strings.Index(line, "//")
	if i < 0 || strings.TrimSpace(line[:i]) != "" {
		return nil, false, nil
	}
	comment := strings.TrimSpace(line[i+2:])
	if !strings.HasPrefix(comment, "|") || !strings.HasSuffix(comment, "|") {
		return nil, false, nil
	}
	cells := strings.Split(strings.Trim(comment, "|"), "|")
	if strings.TrimSpace(cells[0]) != "GPR" {
		return nil, false, nil
	}
	var names []string
	for _, c := range cells {
		switch name := strings.TrimSpace(c); name {
		case "GPR", "PRED", "UGPR", "UPRED":
			names = append(names, name)
		default:
			return nil, false, fmt.Errorf("cudasass: life range column %q is not a register class this package counts", name)
		}
	}
	return names, true, nil
}

func parseCountCell(s string) (int, error) {
	s = strings.TrimSpace(s)
	if s == "" {
		return 0, nil
	}
	v, err := strconv.Atoi(s)
	if err != nil {
		return 0, nil
	}
	if v < 0 {
		return 0, fmt.Errorf("negative register pressure: %d", v)
	}
	return v, nil
}

// JoinPressure performs a total join between a parsed Disassembly (Pass 1) and
// a register pressure map from --life-range-mode count (Pass 2).
//
// Every instruction present in Pass 2 must match an instruction in Pass 1.
// Every instruction in Pass 1 must match an entry in Pass 2, with the sole
// exception of alignment NOP padding at the end of a section, which is given 0 pressure.
func JoinPressure(disasm *Disassembly, pressureMap map[string]map[uint64]RegisterPressure) error {
	if disasm == nil {
		return fmt.Errorf("cudasass: nil disassembly")
	}

	for _, fn := range disasm.Functions {
		kmap := pressureMap[fn.Name]
		if kmap == nil && len(disasm.Functions) == 1 && len(pressureMap) == 1 {
			// Single-function fallback if names differ slightly (e.g. default vs mangled)
			for _, m := range pressureMap {
				kmap = m
				break
			}
		}
		if kmap == nil {
			return fmt.Errorf("cudasass: kernel %q found in pass 1 but missing in pass 2 register life ranges", fn.Name)
		}

		// Make a copy of keys so we can track visited addresses and enforce total join
		unmatchedPass2 := make(map[uint64]RegisterPressure, len(kmap))
		for k, v := range kmap {
			unmatchedPass2[k] = v
		}

		for i := range fn.Instructions {
			inst := &fn.Instructions[i]
			if press, ok := kmap[inst.Address]; ok {
				inst.LiveGPR = press.GPR
				inst.LivePred = press.Pred
				inst.LiveUGPR = press.UGPR
				inst.LiveUPred = press.UPred
				delete(unmatchedPass2, inst.Address)
			} else {
				// nvdisasm register dataflow analysis stops at kernel exit (e.g. EXIT / RET),
				// omitting trailing .align 128 NOP padding. Trailing NOPs have 0 live registers.
				if inst.Opcode == "NOP" {
					inst.LiveGPR = 0
					inst.LivePred = 0
					inst.LiveUGPR = 0
					inst.LiveUPred = 0
					continue
				}
				return fmt.Errorf("cudasass: total join failed: kernel %q instruction at 0x%x (%s) missing from pass 2 register life ranges", fn.Name, inst.Address, inst.Opcode)
			}
		}

		if len(unmatchedPass2) > 0 {
			var orphanAddr uint64
			for addr := range unmatchedPass2 {
				orphanAddr = addr
				break
			}
			return fmt.Errorf("cudasass: total join failed: kernel %q has pass 2 register life range at 0x%x not present in pass 1", fn.Name, orphanAddr)
		}
	}

	return nil
}

// DisassembleWithPressure executes a dual-pass disassembly on a CUBIN ELF image:
// Pass 1 disassembles instructions with source, inline, and PTX line information.
// Pass 2 collects live register pressure (--life-range-mode count).
// The passes are joined on instruction offset, populating LiveGPR, LivePred,
// LiveUGPR, and LiveUPred on each instruction.
//
// When pass 2 fails or its output cannot be parsed, as nvdisasm does on some
// driver-JIT cubins, DisassembleWithPressure returns the pass 1 disassembly
// with no live-register counts and records why in [Disassembly.PressureErr].
func (d Disassembler) DisassembleWithPressure(ctx context.Context, cubin []byte) (*Disassembly, error) {
	return d.disassembleWithPressure(ctx, cubin, nil)
}

// DisassembleFunctionWithPressure collects line information and live register
// counts for a single CUBIN function symbol.
func (d Disassembler) DisassembleFunctionWithPressure(ctx context.Context, cubin []byte, name string) (*Disassembly, error) {
	im, err := OpenCubin(cubin)
	if err != nil {
		return nil, err
	}
	idx, err := im.FunctionIndex(name)
	if err != nil {
		return nil, err
	}
	return d.disassembleWithPressure(ctx, cubin, []int{idx})
}

func (d Disassembler) disassembleWithPressure(ctx context.Context, cubin []byte, functions []int) (*Disassembly, error) {
	// Pass 1: Line and instruction structure (-c -gi -gp)
	p1Out, err := d.Disassemble(ctx, cubin, Options{
		Functions:   functions,
		Mode:        Text,
		PrintCode:   true,
		SourceLines: true,
		InlineLines: true,
		PTXLines:    true,
	})
	if err != nil {
		return nil, fmt.Errorf("cudasass: pass 1 line info disassembly: %w", err)
	}

	disasm, err := Parse(bytes.NewReader(p1Out.Stdout))
	if err != nil {
		return nil, fmt.Errorf("cudasass: parse pass 1 disassembly: %w", err)
	}

	// Pass 2: Register life-range counts (-c -plr -lrm count)
	p2Out, err := d.Disassemble(ctx, cubin, Options{
		Functions:     functions,
		Mode:          RegisterLife,
		LifeRangeMode: "count",
		PrintCode:     true,
	})
	if err != nil {
		if ctx.Err() != nil {
			return nil, fmt.Errorf("cudasass: pass 2 register life disassembly: %w", err)
		}
		disasm.PressureErr = fmt.Errorf("cudasass: pass 2 register life disassembly: %w", err)
		return disasm, nil
	}

	pressureMap, err := ParseLifeRangeCount(bytes.NewReader(p2Out.Stdout))
	if err != nil {
		disasm.PressureErr = fmt.Errorf("cudasass: parse pass 2 life ranges: %w", err)
		return disasm, nil
	}

	if err := JoinPressure(disasm, pressureMap); err != nil {
		return nil, err
	}

	return disasm, nil
}

// DisassembleWithPressure invokes nvdisasm twice on cubin bytes to produce a
// structured Disassembly with line info and live register pressure joined.
func DisassembleWithPressure(cubin []byte) (*Disassembly, error) {
	return (Disassembler{}).DisassembleWithPressure(context.Background(), cubin)
}
