package kernel

import (
	"bytes"
	"debug/elf"
	"errors"
	"fmt"
	elfinspect "github.com/tmc/lib/nvidia/x/host/elf"
	"strings"
)

// CUBINInfo contains metadata parsed from an NVIDIA CUBIN ELF binary.
type CUBINInfo struct {
	Arch               string            // Base SM (e.g. "sm_121"), without a/f suffix; empty for unknown ABI.
	Symbols            []string          // Raw .text.* symbol/section names; not a callable-kernel inventory.
	AllocatedRegisters map[string]uint32 // Present, unambiguous EIATTR_REGCOUNT by symbol, including zero. Missing keys are unknown.
	StaticSharedMemory map[string]uint32 // Symbol -> static shared memory in bytes
}

// ParseCUBIN parses and validates an NVIDIA CUBIN ELF image, extracting
// entry point symbols and hardware resource allocations from .nv.info
// and .nv.shared sections. It explicitly rejects malformed ELF inputs.
func ParseCUBIN(cubin []byte) (*CUBINInfo, error) {
	if len(cubin) < 16 {
		return nil, errors.New("cudakernel: cubin ELF too short")
	}
	if !bytes.HasPrefix(cubin, []byte("\x7fELF")) {
		return nil, errors.New("cudakernel: invalid ELF magic header")
	}

	// Legacy NVIDIA ELF uses e_version for the toolkit version (for example,
	// nvcc 12.6 emits 126); OpenCubin reads it without modifying cubin.
	file, err := elfinspect.OpenCubin(bytes.NewReader(cubin))
	if err != nil {
		return nil, fmt.Errorf("cudakernel: parse ELF: %w", err)
	}
	defer file.Close()
	if file.Machine != elf.EM_CUDA {
		return nil, errors.New("cudakernel: ELF is not a CUDA image")
	}

	info := &CUBINInfo{
		AllocatedRegisters: make(map[string]uint32),
		StaticSharedMemory: make(map[string]uint32),
	}

	// CUDA ABI 7 stores the SM in the low byte; ABI 8 stores it in
	// bits 8–15. Unknown ABI versions carry no architecture evidence.
	// See LLVM's CUDA ELF ABI update (llvm-project pull request 159451).
	var flags uint32
	switch file.Class {
	case elf.ELFCLASS64:
		flags = file.ByteOrder.Uint32(cubin[48:52])
	case elf.ELFCLASS32:
		flags = file.ByteOrder.Uint32(cubin[36:40])
	}
	var sm uint32
	if file.Machine == elf.EM_CUDA {
		switch cubin[8] {
		case 7:
			sm = flags & 0xff
		case 8:
			sm = (flags >> 8) & 0xff
		}
	}
	if sm != 0 {
		info.Arch = fmt.Sprintf("sm_%d", sm)
	}

	// Read symbols from ELF symbol table.
	syms, err := file.Symbols()
	if err == nil {
		for _, sym := range syms {
			if sym.Section < elf.SectionIndex(len(file.Sections)) {
				sec := file.Sections[sym.Section]
				if strings.HasPrefix(sec.Name, ".text.") && sym.Name != "" {
					info.Symbols = append(info.Symbols, sym.Name)
				}
			}
		}
	}

	// Inspect sections for text and shared memory.
	for _, sec := range file.Sections {
		if strings.HasPrefix(sec.Name, ".text.") {
			sym := strings.TrimPrefix(sec.Name, ".text.")
			if !containsString(info.Symbols, sym) {
				info.Symbols = append(info.Symbols, sym)
			}
		}

		if strings.HasPrefix(sec.Name, ".nv.shared.") {
			sym := strings.TrimPrefix(sec.Name, ".nv.shared.")
			info.StaticSharedMemory[sym] = uint32(sec.Size)
		}
	}

	info.AllocatedRegisters = readAllocatedRegisters(file, syms)
	return info, nil
}

func containsString(list []string, s string) bool {
	for _, v := range list {
		if v == s {
			return true
		}
	}
	return false
}
