package cuptipcsampling

import (
	"fmt"
	"os"
	"sync"

	"github.com/ebitengine/purego"
)

var nvperfMu sync.Mutex

// bindNVPerf makes the libnvperf_host.so beside the loaded libcupti the one
// CUPTI will use, and refuses a different one that is already loaded.
//
// libcupti opens libnvperf_host.so by bare name when PC sampling is first
// enabled, so the dynamic linker's search order picks the file, not
// libcupti's location: an LD_LIBRARY_PATH or ld.so.cache entry for another
// toolkit wins. Opening the sibling first registers its soname, and the bare
// open then resolves to it. Call it after libcupti is loaded and before
// [cupti.PCSamplingEnable].
func bindNVPerf() error {
	nvperfMu.Lock()
	defer nvperfMu.Unlock()
	maps, err := os.ReadFile("/proc/self/maps")
	if err != nil {
		return nil
	}
	s := readNVPerfState(string(maps))
	if s.cupti == "" {
		return nil
	}
	if s.mapped != "" {
		return s.check(sameFile)
	}
	if _, err := os.Stat(s.sibling); err != nil {
		return nil
	}
	if _, err := purego.Dlopen(s.sibling, purego.RTLD_LAZY|purego.RTLD_GLOBAL); err != nil {
		return fmt.Errorf("cuptipcsampling: open %s: %w", s.sibling, err)
	}
	return nil
}

// loadedLibraries returns the mapped libcupti and libnvperf_host.so.
func loadedLibraries() (cupti, nvperf string) {
	maps, err := os.ReadFile("/proc/self/maps")
	if err != nil {
		return "", ""
	}
	s := readNVPerfState(string(maps))
	return s.cupti, s.mapped
}

func sameFile(a, b string) (bool, error) {
	ai, err := os.Stat(a)
	if err != nil {
		return false, err
	}
	bi, err := os.Stat(b)
	if err != nil {
		return false, err
	}
	return os.SameFile(ai, bi), nil
}
