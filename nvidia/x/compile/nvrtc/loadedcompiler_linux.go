package nvrtc

import (
	"fmt"
	"os"
)

// mappedCompiler ties the NVRTC library opened as name to the file this
// process has mapped for it.
func mappedCompiler(name string) (boundMapping, error) {
	maps, err := os.ReadFile("/proc/self/maps")
	if err != nil {
		return boundMapping{}, fmt.Errorf("nvrtcx: loaded compiler mappings: %w", err)
	}
	b, err := bindMapping(maps, name)
	if err != nil {
		return boundMapping{}, fmt.Errorf("nvrtcx: loaded compiler: %w", err)
	}
	return b, nil
}
