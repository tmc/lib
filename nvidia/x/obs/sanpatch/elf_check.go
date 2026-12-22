package sanpatch

import (
	"bytes"
	stdelf "debug/elf"
	"fmt"
	"os"

	hostelf "github.com/tmc/lib/nvidia/x/host/elf"
)

// PatchCubinInfo records the validated metadata of a compiled sanitizer patch
// cubin returned by [VerifyPatchCubin].
type PatchCubinInfo struct {
	Arch        int
	SymbolName  string
	SymbolCount int
}

// VerifyPatchCubin implements Control 0 in pure Go: it verifies that image is
// a little-endian CUDA ELF cubin (not a fatbin wrapper) carrying a nonzero SM
// target and exactly one defined STT_FUNC symbol named symbol.
//
// Without this check, a patch compiled without --compile-as-tools-patch can
// dead-strip the device callback symbol and produce zero instrumentation, which
// is indistinguishable from a wrong-arch failure by instrumentation count alone.
func VerifyPatchCubin(image []byte, symbol string) (PatchCubinInfo, error) {
	if len(image) == 0 {
		return PatchCubinInfo{}, fmt.Errorf("sanpatch: verify patch cubin: empty image")
	}
	if symbol == "" {
		return PatchCubinInfo{}, fmt.Errorf("sanpatch: verify patch cubin: empty symbol name")
	}
	if hostelf.IsFatbin(image) {
		return PatchCubinInfo{}, fmt.Errorf("sanpatch: verify patch cubin: expected raw cubin ELF, got fatbin container (compile with --cubin --compile-as-tools-patch)")
	}

	r := bytes.NewReader(image)
	arch, err := hostelf.Arch(r)
	if err != nil {
		return PatchCubinInfo{}, fmt.Errorf("sanpatch: verify patch cubin arch: %w", err)
	}
	f, err := hostelf.OpenCubin(r)
	if err != nil {
		return PatchCubinInfo{}, fmt.Errorf("sanpatch: open patch cubin elf: %w", err)
	}
	defer f.Close()

	syms, err := f.Symbols()
	if err != nil {
		return PatchCubinInfo{}, fmt.Errorf("sanpatch: read patch cubin symbols: %w", err)
	}

	count := 0
	for _, s := range syms {
		if s.Name != symbol {
			continue
		}
		if stdelf.ST_TYPE(s.Info) != stdelf.STT_FUNC {
			continue
		}
		if s.Section == stdelf.SHN_UNDEF {
			continue
		}
		count++
	}
	if count != 1 {
		return PatchCubinInfo{Arch: arch, SymbolName: symbol, SymbolCount: count},
			fmt.Errorf("sanpatch: patch cubin (sm_%d) has %d defined STT_FUNC entries for %q, want 1", arch, count, symbol)
	}
	return PatchCubinInfo{
		Arch:        arch,
		SymbolName:  symbol,
		SymbolCount: count,
	}, nil
}

// VerifyPatchCubinSymbols verifies that image is a valid raw CUDA ELF cubin
// carrying exactly one defined STT_FUNC entry for every symbol in symbols.
func VerifyPatchCubinSymbols(image []byte, symbols ...string) (PatchCubinInfo, error) {
	if len(symbols) == 0 {
		return PatchCubinInfo{}, fmt.Errorf("sanpatch: verify patch cubin: at least one symbol is required")
	}
	var first PatchCubinInfo
	for i, sym := range symbols {
		info, err := VerifyPatchCubin(image, sym)
		if err != nil {
			return info, err
		}
		if i == 0 {
			first = info
		}
	}
	return first, nil
}

// VerifyPatchCubinFile reads path and validates it with [VerifyPatchCubin].
func VerifyPatchCubinFile(path, symbol string) (PatchCubinInfo, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return PatchCubinInfo{}, fmt.Errorf("sanpatch: read patch cubin %q: %w", path, err)
	}
	return VerifyPatchCubin(data, symbol)
}
