package cudaoccupancy

import (
	"bytes"
	"debug/elf"
	"encoding/binary"
	"fmt"
	"io"
	"strconv"
	"strings"

	"github.com/tmc/lib/nvidia/x/elfinspect"
)

// KernelResource records static hardware resource allocations for a compiled CUDA kernel.
type KernelResource struct {
	Name               string             // Kernel function name
	RegisterAllocation RegisterAllocation // Parsed presence, or caller-supplied analytical inputs
	Registers          int                // Physical 32-bit registers allocated per thread (from global .nv.info EIATTR_REGCOUNT)
	// StaticSharedMem is the physical static shared memory allocation charged per CTA in bytes.
	//
	// On sm_121a and modern architectures, the driver charges an extra 1024 bytes
	// (driver/hardware reservation) whenever a kernel declares shared memory:
	//
	//   Declared tile    ptxas -v          cuobjdump -res-usage / ELF .nv.shared size
	//   64 B             64 bytes smem     SHARED:1088
	//   4096 B           4096 bytes smem   SHARED:5120
	//   8192 B           8192 bytes smem   SHARED:9216
	//   none declared    (no line)         SHARED:0 (no .nv.shared section)
	//
	// StaticSharedMem records the actual ELF section size (e.g. 1088, 5120, 9216),
	// which is what cuOccupancyMaxActiveBlocksPerMultiprocessor charges against the SM.
	// (The same 1024 B arithmetic appears in MaxSharedMemoryOptin: 101376 B = 102400 - 1024 B,
	// though whether this shares the identical hardware reservation mechanism is unproven).
	StaticSharedMem  int
	StackFrameBytes  int // Local stack frame size per thread in bytes (EIATTR_FRAME_SIZE)
	ConstantBankSize int // Constant memory parameter bank 0 size in bytes (.nv.constant0 / EIATTR_PARAM_CBANK)

	// TMEMColumns is the Tensor Memory one CTA allocates with
	// tcgen05.alloc, in columns; 0 when it allocates none. No ELF
	// attribute records it, so InspectCubin leaves it 0 and a caller
	// reads it from the PTX.
	TMEMColumns int

	// ClusterSize is the number of CTAs in the kernel's thread block
	// cluster; 0 or 1 without one.
	ClusterSize int

	// CTAPair reports that the kernel issues tcgen05 MMAs with
	// cta_group::2, which pairs each CTA with a peer CTA of its cluster.
	CTAPair bool
}

// InspectCubin parses a CUBIN ELF image and extracts resource usage for all kernels.
func InspectCubin(cubin []byte) ([]KernelResource, error) {
	return InspectCubinReader(bytes.NewReader(cubin), int64(len(cubin)))
}

// InspectCubinReader parses a CUBIN ELF image from an io.ReaderAt.
func InspectCubinReader(r io.ReaderAt, size int64) ([]KernelResource, error) {
	f, err := elfinspect.OpenCubin(r)
	if err != nil {
		return nil, fmt.Errorf("cudaoccupancy: open cubin elf: %w", err)
	}
	defer f.Close()
	return ParseELF(f)
}

// ParseELF inspects an open CUBIN ELF file and extracts resource usage for all kernels.
func ParseELF(f *elf.File) ([]KernelResource, error) {
	syms, err := f.Symbols()
	if err != nil && err != elf.ErrNoSymbols {
		return nil, fmt.Errorf("cudaoccupancy: read symbols: %w", err)
	}

	kernelMap := make(map[string]*KernelResource)
	var kernelOrder []string

	registerKernel := func(name string) *KernelResource {
		if k, ok := kernelMap[name]; ok {
			return k
		}
		k := &KernelResource{Name: name, RegisterAllocation: RegisterAllocationAbsent}
		kernelMap[name] = k
		kernelOrder = append(kernelOrder, name)
		return k
	}

	// 1. Discover kernels from symbols and .text.<name> sections.
	for _, sym := range syms {
		if elf.ST_TYPE(sym.Info) == elf.STT_FUNC && sym.Section < elf.SectionIndex(len(f.Sections)) {
			sec := f.Sections[sym.Section]
			if strings.HasPrefix(sec.Name, ".text.") {
				registerKernel(sym.Name)
			}
		}
	}

	// Also check any .text.<name> section directly.
	for _, sec := range f.Sections {
		if strings.HasPrefix(sec.Name, ".text.") {
			name := strings.TrimPrefix(sec.Name, ".text.")
			if !strings.HasPrefix(name, "$__internal_") {
				registerKernel(name)
			}
		}
	}

	// 2. Read static shared memory (.nv.shared.<name>) and constant bank 0 (.nv.constant0.<name>).
	for _, sec := range f.Sections {
		if strings.HasPrefix(sec.Name, ".nv.shared.") {
			name := strings.TrimPrefix(sec.Name, ".nv.shared.")
			if k, ok := kernelMap[name]; ok {
				k.StaticSharedMem = int(sec.Size)
			}
		} else if strings.HasPrefix(sec.Name, ".nv.constant0.") {
			name := strings.TrimPrefix(sec.Name, ".nv.constant0.")
			if k, ok := kernelMap[name]; ok {
				k.ConstantBankSize = int(sec.Size)
			}
		}
	}

	// 3. Parse global .nv.info section.
	nvinfoSec := f.Section(".nv.info")
	if nvinfoSec != nil {
		data, err := nvinfoSec.Data()
		if err == nil {
			parseNVInfoGlobal(data, syms, kernelMap)
		}
	}

	// 4. Parse per-kernel .nv.info.<name> sections for any kernel-specific attributes.
	for _, sec := range f.Sections {
		if strings.HasPrefix(sec.Name, ".nv.info.") {
			kname := strings.TrimPrefix(sec.Name, ".nv.info.")
			k, ok := kernelMap[kname]
			if !ok {
				continue
			}
			data, err := sec.Data()
			if err == nil {
				parseNVInfoPerKernel(data, k)
			}
		}
	}

	// Filter out internal compiler helper functions unless explicitly requested.
	var res []KernelResource
	for _, name := range kernelOrder {
		if strings.HasPrefix(name, "$__internal_") {
			continue
		}
		res = append(res, *kernelMap[name])
	}
	return res, nil
}

// ELF attribute IDs in NVIDIA .nv.info sections.
const (
	AttrParamCBank        = 0x0a // EIATTR_PARAM_CBANK (constant bank parameter offset & size)
	AttrFrameSize         = 0x11 // EIATTR_FRAME_SIZE (per-thread stack frame bytes)
	AttrMinStackSize      = 0x12 // EIATTR_MIN_STACK_SIZE
	AttrMaxRegCount       = 0x1b // EIATTR_MAXREG_COUNT (compiler register ceiling)
	AttrRegCount          = 0x2f // EIATTR_REGCOUNT / EIATTR_REG_COUNT (registers per thread)
	AttrSharedScratch     = 0x30 // EIATTR_SHARED_SCRATCH / EIATTR_SHARED_SIZE_SYSMEM
	AttrReservedSmem0Size = 0x3e // EIATTR_RESERVED_SMEM_0_SIZE
)

// Legacy and specification aliases for attribute IDs.
const (
	EIATTR_PARAM_CBANK        = AttrParamCBank
	EIATTR_FRAME_SIZE         = AttrFrameSize
	EIATTR_MIN_STACK_SIZE     = AttrMinStackSize
	EIATTR_MAXREG_COUNT       = AttrMaxRegCount
	EIATTR_REGCOUNT           = AttrRegCount
	EIATTR_REG_COUNT          = AttrRegCount
	EIATTR_SHARED_SIZE_SYSMEM = AttrSharedScratch
)

func parseNVInfoGlobal(data []byte, syms []elf.Symbol, kernels map[string]*KernelResource) {
	records, framingErr := elfinspect.NVInfoRecords(data)
	for _, rec := range records {
		fmtByte, attr, payload := rec.Format, rec.Attr, rec.Value
		if attr == AttrRegCount && (fmtByte != elfinspect.FormatSVal || len(payload) < 8) {
			for _, k := range kernels {
				k.RegisterAllocation = RegisterAllocationInvalid
			}
			return
		}
		if fmtByte == elfinspect.FormatSVal && len(payload) >= 8 {
			symIdx := binary.LittleEndian.Uint32(payload[0:4])
			val := binary.LittleEndian.Uint32(payload[4:8])
			if symIdx > 0 && int(symIdx-1) < len(syms) {
				symName := syms[symIdx-1].Name
				if k, ok := kernels[symName]; ok {
					switch attr {
					case AttrRegCount:
						observeRegisterAllocation(&k.RegisterAllocation, &k.Registers, int(val))
					case AttrFrameSize:
						k.StackFrameBytes = int(val)
					case AttrSharedScratch:
						if k.StaticSharedMem == 0 {
							k.StaticSharedMem = int(val)
						}
					}
				}
			}
		}
	}
	if framingErr != nil {
		for _, k := range kernels {
			k.RegisterAllocation = RegisterAllocationInvalid
		}
	}
}

func parseNVInfoPerKernel(data []byte, k *KernelResource) {
	records, framingErr := elfinspect.NVInfoRecords(data)
	for _, rec := range records {
		fmtByte, attr, payload := rec.Format, rec.Attr, rec.Value
		switch attr {
		case AttrRegCount:
			if fmtByte == elfinspect.FormatSVal && len(payload) >= 4 {
				observeRegisterAllocation(&k.RegisterAllocation, &k.Registers, int(binary.LittleEndian.Uint32(payload[0:4])))
			} else {
				k.RegisterAllocation = RegisterAllocationInvalid
			}
		case AttrFrameSize:
			if len(payload) >= 4 {
				k.StackFrameBytes = int(binary.LittleEndian.Uint32(payload[0:4]))
			}
		case AttrSharedScratch:
			if k.StaticSharedMem == 0 && len(payload) >= 4 {
				k.StaticSharedMem = int(binary.LittleEndian.Uint32(payload[0:4]))
			}
		case AttrParamCBank:
			if k.ConstantBankSize == 0 && len(payload) >= 8 {
				offset := binary.LittleEndian.Uint16(payload[4:6])
				size := binary.LittleEndian.Uint16(payload[6:8])
				k.ConstantBankSize = int(offset + size)
			}
		}
	}
	if framingErr != nil {
		k.RegisterAllocation = RegisterAllocationInvalid
	}
}

// ParseCuobjdumpResUsage parses the text output of `cuobjdump -res-usage`.
// It returns a mapping of kernel symbol names to their reported resource usage.
func ParseCuobjdumpResUsage(text string) (map[string]KernelResource, error) {
	res := make(map[string]KernelResource)
	lines := strings.Split(text, "\n")
	var currentFunc string

	for _, line := range lines {
		trimmed := strings.TrimSpace(line)
		if strings.HasPrefix(trimmed, "Function ") {
			currentFunc = strings.TrimPrefix(trimmed, "Function ")
			currentFunc = strings.TrimSuffix(currentFunc, ":")
			continue
		}

		if currentFunc == "" {
			continue
		}

		if strings.Contains(trimmed, "REG:") {
			kr := KernelResource{Name: currentFunc, RegisterAllocation: RegisterAllocationAbsent}
			fields := strings.Fields(trimmed)
			for _, f := range fields {
				kv := strings.SplitN(f, ":", 2)
				if len(kv) != 2 {
					continue
				}
				key, valStr := kv[0], kv[1]
				val, err := strconv.Atoi(valStr)
				if err != nil || val < 0 {
					continue
				}
				switch key {
				case "REG":
					observeRegisterAllocation(&kr.RegisterAllocation, &kr.Registers, val)
				case "STACK":
					kr.StackFrameBytes = val
				case "SHARED":
					kr.StaticSharedMem = val
				case "CONSTANT[0]":
					kr.ConstantBankSize = val
				}
			}
			res[currentFunc] = kr
			currentFunc = ""
		}
	}

	return res, nil
}
