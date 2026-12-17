package tileir

import "github.com/tmc/lib/nvidia/x/ir/graph"

// Tile IR has one debug scope per function. Prefer the first located output
// as its source, falling back to the first located node. Each operation keeps
// its own file and line within that scope.
type semanticLines struct {
	fn     *Function
	output bool
}

func (s *semanticLines) location(src graph.SourceLocation, output bool) Location {
	if src.File == "" || src.Line <= 0 {
		return Location{}
	}
	loc := Location{File: src.File, Line: src.Line, Column: 1}
	if s.fn.Loc.File == "" || output && !s.output {
		s.fn.Loc = loc
		if src.Function != s.fn.Name {
			s.fn.Loc.Scope = src.Function
		}
		s.output = output
	}
	return loc
}

// bindSemanticMemory attaches locations before sealing the bytecode and
// launch contract. Synthetic operations with no source stay unlocated.
func bindSemanticMemory(r *LoweringResult, refs []MemorySource, lineInfo bool) error {
	if lineInfo {
		lines := semanticLines{fn: r.Module.Functions[0]}
		for _, ref := range refs {
			if len(ref.Operations) == 0 && ref.Role != "output" {
				continue
			}
			loc := lines.location(ref.Location, ref.Role == "output")
			for _, i := range ref.Operations {
				lines.fn.Operations[i].Loc = loc
			}
		}
	}
	data, err := r.Module.EncodeBytecode()
	if err != nil {
		return err
	}
	r.Memory = &SemanticMemoryBinding{byteDigest: memoryDigest(data), references: refs, lineInfo: lineInfo}
	r.Memory.contractDigest = memoryContract(r, refs)
	return nil
}
