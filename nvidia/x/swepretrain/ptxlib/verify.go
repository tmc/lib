package ptxlib

import (
	"fmt"
	"strings"
)

// VerifySASS checks nvdisasm disassembly text against the WantOpcodes and
// ForbidOpcodes contracts of each snippet. It returns nil if every wanted
// opcode is present and no forbidden opcode appears.
func VerifySASS(disasm string, snippets ...Snippet) error {
	if strings.TrimSpace(disasm) == "" {
		return fmt.Errorf("ptxlib: empty disassembly")
	}
	var errs []string
	for _, s := range snippets {
		for _, want := range s.WantOpcodes {
			if !strings.Contains(disasm, want) {
				errs = append(errs, fmt.Sprintf("%s: missing expected opcode %q", s.Name, want))
			}
		}
		for _, forbid := range s.ForbidOpcodes {
			if strings.Contains(disasm, forbid) {
				errs = append(errs, fmt.Sprintf("%s: found forbidden opcode %q", s.Name, forbid))
			}
		}
	}
	if len(errs) > 0 {
		return fmt.Errorf("ptxlib: sass verification failed:\n  %s", strings.Join(errs, "\n  "))
	}
	return nil
}
