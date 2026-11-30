package kernelcheck

import (
	"bytes"
	"fmt"

	"github.com/tmc/lib/nvidia/internal/launchcheck"
	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"github.com/tmc/lib/nvidia/x/host/receipt"
	"github.com/tmc/lib/nvidia/x/isa/ptx/ptxaddr"
	"github.com/tmc/lib/nvidia/x/isa/ptx/ptxast"
	"github.com/tmc/lib/nvidia/x/isa/ptxsync"
)

// CheckPTX checks the selected entry for modeled 32-bit address truncation,
// unproved 16-byte access alignment, and the shared st.bulk barrier schedule.
// These checks assume legal PTX and do not prove arbitrary memory safety.
func CheckPTX(source []byte, entry string) error {
	module, err := ptxast.Parse(source)
	if err != nil {
		return fmt.Errorf("static PTX: %w", err)
	}
	var selected *ptxast.Func
	for _, decl := range module.Decls {
		fn, ok := decl.(*ptxast.Func)
		if !ok || !fn.Entry || fn.Name != entry {
			continue
		}
		if selected != nil {
			return fmt.Errorf("static PTX: duplicate entry %q", entry)
		}
		selected = fn
	}
	if selected == nil || selected.Body == nil {
		return fmt.Errorf("static PTX: missing entry body for %q", entry)
	}
	var scopes []int
	bulk := false
	ptxast.Inspect(selected.Body, func(s ptxast.Stmt) bool {
		switch s := s.(type) {
		case *ptxast.Raw:
			scopes = append(scopes, s.Line)
		case *ptxast.Instr:
			switch s.Opcode() {
			case "st.bulk.weak.shared::cta", "st.bulk.shared::cta":
				bulk = true
			default:
				if s.Mnemonic == "call" || s.HasMod("bulk") && s.Mnemonic == "st" {
					scopes = append(scopes, s.Line)
				}
			}
		}
		return true
	})
	if len(scopes) != 0 {
		return fmt.Errorf("static PTX: %s:%d: instruction scope is unproved", entry, scopes[0])
	}
	findings, err := ptxaddr.Check(source)
	if err != nil {
		return fmt.Errorf("static PTX: %w", err)
	}
	for _, finding := range findings {
		if finding.Entry == entry {
			return fmt.Errorf("static PTX: %s:%d: %s", entry, finding.Line, finding.Reason)
		}
	}
	if bulk {
		reports, err := ptxsync.Check(source)
		if err != nil {
			return fmt.Errorf("static PTX: %w", err)
		}
		for _, report := range reports {
			if report.Entry == entry {
				if report.Status == ptxsync.Checked {
					return nil
				}
				if len(report.Findings) != 0 {
					f := report.Findings[0]
					return fmt.Errorf("static PTX: %s:%d: st.bulk schedule: %s", entry, f.Line, f.Reason)
				}
			}
		}
		return fmt.Errorf("static PTX: %s: st.bulk schedule is unproved", entry)
	}
	return nil
}

// CheckCompiled checks the compiler-owned PTX/CUBIN pair for entry and a
// concrete launch, then checks the CUBIN and its launch metadata. Separate
// PTX and CUBIN files cannot establish this compiler custody.
func (c Checker) CheckCompiled(module *nvrtc.CompiledModule, entry string, launch receipt.LaunchContract) (*StaticResult, error) {
	if module == nil {
		return nil, fmt.Errorf("static compilation: missing compiler artifact")
	}
	image := module.CUBIN()
	if len(image) == 0 {
		return nil, fmt.Errorf("static compilation: missing CUBIN")
	}
	if launch.Grid.Mode != receipt.GridFixed {
		return nil, fmt.Errorf("static compilation: concrete grid required")
	}
	c.Compilations = []*nvrtc.CompiledModule{module}
	result, err := c.CheckStatic(image, "", entry, launch)
	if err == nil && !result.Facts.LaunchOK {
		err = fmt.Errorf("static compilation: launch refused: %v", result.Diagnostics)
	}
	if err != nil {
		return nil, err
	}
	return result, nil
}

func checkGrid(dims [3]uint32) error {
	return launchcheck.Grid(uint64(dims[0]), uint64(dims[1]), uint64(dims[2]))
}

func (c Checker) checkCompiledPTX(image []byte, entry string) error {
	for _, module := range c.Compilations {
		if bytes.Equal(image, module.CUBIN()) {
			return CheckPTX([]byte(module.PTX()), entry)
		}
	}
	return fmt.Errorf("static compilation: CUBIN has no matching compiler artifact")
}

func (c Checker) staticScope() string {
	if c.Compilations == nil {
		return "ELF/SASS scope; PTX checks unavailable without compiler custody."
	}
	return "ELF/SASS and scoped compiler-owned PTX checks."
}

func resolveGrid(rule receipt.GridRule, n int64) ([3]uint32, error) {
	grid, err := rule.GridDims(n)
	if err != nil {
		return [3]uint32{}, err
	}
	if err := checkGrid(grid); err != nil {
		return [3]uint32{}, err
	}
	return grid, nil
}
