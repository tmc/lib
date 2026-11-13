package cudacompilecheck

import (
	"bytes"
	"debug/elf"
	"fmt"
	"strings"

	"github.com/tmc/lib/nvidia/x/elfinspect"
)

// TextBytes returns the text bytes of each function in a cubin, keyed by
// the function's name: the size of its .text.<name> section, which holds
// its machine code. A callee the compiler did not inline may sit inside
// its caller's section, where it is counted with the caller, or in a
// section of its own. Constant banks and other sections are not counted.
func TextBytes(cubin []byte) (map[string]int, error) {
	f, err := elfinspect.OpenCubin(bytes.NewReader(cubin))
	if err != nil {
		return nil, fmt.Errorf("cudacompilecheck: read cubin: %w", err)
	}
	defer f.Close()
	m := make(map[string]int)
	for _, s := range f.Sections {
		name, ok := strings.CutPrefix(s.Name, ".text.")
		if !ok || s.Type != elf.SHT_PROGBITS {
			continue
		}
		m[name] = int(s.Size)
	}
	if len(m) == 0 {
		return nil, fmt.Errorf("cudacompilecheck: cubin has no .text sections")
	}
	return m, nil
}
