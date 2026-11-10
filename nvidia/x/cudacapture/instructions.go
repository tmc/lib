package cudacapture

import (
	"encoding/json"
	"fmt"

	"github.com/tmc/lib/nvidia/x/cudasass"
)

// An InstructionTable is the disassembly of some functions of one module
// image, kept with a capture so that its PC samples can be named on a host
// that cannot disassemble the image, or that no longer has it.
//
// A table holds every instruction of each function it names, in address
// order, so an instruction's position in a function is the same as in the
// full disassembly. ImageSHA256 names the image the table was made from; a
// table is only valid for a module with the same [Module.ImageSHA256].
type InstructionTable struct {
	ImageSHA256 string             `json:"image_sha256"`
	Functions   []InstructionBlock `json:"functions"`
}

// An InstructionBlock is one function of an [InstructionTable].
type InstructionBlock struct {
	Name         string             `json:"name"`
	Instructions []TableInstruction `json:"instructions"`
}

// A TableInstruction is one instruction of an [InstructionBlock]. Address is
// the byte offset from the start of the function, which is what a CUPTI PC
// sample reports.
type TableInstruction struct {
	Address     uint64 `json:"address"`
	Predicate   string `json:"predicate,omitempty"`
	Opcode      string `json:"opcode"`
	Operands    string `json:"operands,omitempty"`
	File        string `json:"file,omitempty"`
	Line        int    `json:"line,omitempty"`
	InlinedFile string `json:"inlined_file,omitempty"`
	InlinedLine int    `json:"inlined_line,omitempty"`
}

// NewInstructionTable returns the table for the functions of dis that keep
// reports true, made from the image whose SHA-256 is imageSHA256.
func NewInstructionTable(imageSHA256 string, dis *cudasass.Disassembly, keep func(name string) bool) *InstructionTable {
	t := &InstructionTable{ImageSHA256: imageSHA256}
	for _, fn := range dis.Functions {
		if !keep(fn.Name) {
			continue
		}
		b := InstructionBlock{Name: fn.Name, Instructions: make([]TableInstruction, len(fn.Instructions))}
		for i, in := range fn.Instructions {
			b.Instructions[i] = TableInstruction{
				Address:     in.Address,
				Predicate:   in.Predicate,
				Opcode:      in.Opcode,
				Operands:    in.Operands,
				File:        in.SourceFile,
				Line:        in.SourceLine,
				InlinedFile: in.InlinedFile,
				InlinedLine: in.InlinedLine,
			}
		}
		t.Functions = append(t.Functions, b)
	}
	return t
}

// Disassembly returns the table as a [cudasass.Disassembly] holding only the
// functions the table names.
func (t *InstructionTable) Disassembly() *cudasass.Disassembly {
	dis := &cudasass.Disassembly{}
	for _, b := range t.Functions {
		fn := &cudasass.Function{Name: b.Name, Instructions: make([]cudasass.Instruction, len(b.Instructions))}
		for i, in := range b.Instructions {
			fn.Instructions[i] = cudasass.Instruction{
				Address:     in.Address,
				Predicate:   in.Predicate,
				Opcode:      in.Opcode,
				Operands:    in.Operands,
				SourceFile:  in.File,
				SourceLine:  in.Line,
				InlinedFile: in.InlinedFile,
				InlinedLine: in.InlinedLine,
			}
		}
		dis.Functions = append(dis.Functions, fn)
	}
	return dis
}

// ModuleInstructions returns the instruction table c carries for m, or nil
// when it carries none. It is an error for the table to name an image other
// than the one m loaded: its addresses would name another build's
// instructions, and every sample read through it would be attributed to the
// wrong code.
func ModuleInstructions(c *Capture, m Module) (*InstructionTable, error) {
	if m.Code.Instructions == "" {
		return nil, nil
	}
	data, ok := c.Files[m.Code.Instructions]
	if !ok {
		return nil, fmt.Errorf("cudacapture: module %q instructions file %q not found in files", m.ID, m.Code.Instructions)
	}
	var t InstructionTable
	if err := json.Unmarshal(data, &t); err != nil {
		return nil, fmt.Errorf("cudacapture: module %q instructions: %w", m.ID, err)
	}
	if t.ImageSHA256 == "" || t.ImageSHA256 != m.ImageSHA256 {
		return nil, fmt.Errorf("cudacapture: module %q instructions describe image %q, module loaded %q", m.ID, t.ImageSHA256, m.ImageSHA256)
	}
	return &t, nil
}
