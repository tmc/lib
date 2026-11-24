package sass

import (
	"debug/elf"
	"encoding/binary"
	"fmt"
	"strings"

	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/host/cubin"
)

// Additional SM architecture constants for cubin patching and capability checks.
const (
	// SM103a identifies Blackwell Ultra (GB300/B300) arch-accelerated target sm_103a.
	SM103a Arch = "sm_103a"
)

// sm103PatchGaps lists the remaining unverified encoding and ABI facts that
// must be verified against nvdisasm -b SM103a / sm_103a silicon before
// PatchCubinEntryExit can emit trampolines into sm_103 / sm_103a cubins.
//
// Already verified on a GB300 tray (CUDA 13.0, testdata/mnemonics/sm_103a.sass):
//   - nvdisasm -b SM103a works natively;
//   - .nv.constant0 global memory descriptor offset is 0x358
//     (LDCU.64 UR4, c[0x0][0x358]);
//   - displaced-entry prologue opcodes (LDC, S2R, LDCU) match sm_100a/sm_121a.
var sm103PatchGaps = []string{
	"control-word bitfield layout (DecodeControl/EncodeControl) is calibrated for sm_121a only; sm_103a requires nvdisasm -b SM103a -json sweep",
	"12-bit opcodes and operand bitfields for the 13 flight-cave/trampoline instructions (BRA, NOP, EXIT, LDCU.64, UMOV, MOV, LDG.E, STG.E, ISETP, ATOMG.E.ADD, IMAD.WIDE, CS2R, S2UR) are verified for sm_121a only; decode.go has no isaTableSM103",
	"ELF64 relocation type IDs (RCudaAbs32Lo32=56, RCudaAbs32Hi32=57) for UMOV 32@lo/32@hi have not been verified on sm_103a",
}

// AllowedDisplacedEntryOpcode reports whether opcode's base mnemonic is in the
// displaced-entry trampoline replay allowlist (e.g. NOP, LDC, LDCU, S2R, S2UR,
// IADD).
func AllowedDisplacedEntryOpcode(opcode string) bool {
	base := BaseOpcode(strings.ToUpper(strings.TrimSpace(opcode)))
	for _, allowed := range allowedEntryOpcodes {
		if base == allowed {
			return true
		}
	}
	return false
}

// SM103ACalibrationProbeSource returns a self-contained CUDA C (.cu) probe
// kernel designed to exercise the remaining 3 sm_103a PatchCubinEntryExit
// calibration gaps in a single compile/disassemble pass on a GB300 tray
// (CUDA 13.5+):
//  1. control-word bitfield layout (nvdisasm -b SM103a -json);
//  2. 12-bit opcodes and operand bitfields for all 13 flight-cave/trampoline
//     instructions (BRA, NOP, EXIT, LDCU.64, UMOV, MOV, LDG.E, STG.E, ISETP,
//     ATOMG.E.ADD, IMAD.WIDE, CS2R, S2UR);
//  3. ELF64 relocation type IDs (32@lo / 32@hi) for UMOV materializing a
//     __device__ global symbol address.
func SM103ACalibrationProbeSource() string {
	return `// Self-contained sm_103a calibration probe for PatchCubinEntryExit.
// Run on a GB300 tray (CUDA 13.5+):
//   nvcc -arch=sm_103a -cubin sm103a_calib.cu -o sm103a_calib.cubin
//   nvdisasm -b SM103a -hex -c sm103a_calib.cubin
//   nvdisasm -b SM103a -json sm103a_calib.cubin
//   readelf -rW sm103a_calib.cubin
//
// Targets the remaining 3 sm_103a gaps:
//   1. Control-word bitfield layout (DecodeControl/EncodeControl).
//   2. 12-bit opcodes and operand bitfields for the 13 flight-cave/trampoline
//      instructions: BRA, NOP, EXIT, LDCU.64, UMOV, MOV, LDG.E, STG.E, ISETP,
//      ATOMG.E.ADD, IMAD.WIDE, CS2R, S2UR.
//   3. ELF64 relocation type IDs (32@lo/32@hi) for UMOV on __device__ globals.

struct FlightCfg {
    unsigned long long ring_ptr;
    unsigned int mode;
    unsigned int mask;
};

__device__ FlightCfg __iket_flight_cfg = {0ull, 1u, 0xffffffffu};

extern "C" __global__ void sm103a_flight_cave_probe(unsigned int *out, unsigned int n) {
    // Prologue loads (LDC, LDCU.64 c[0x0][0x358]), S2R (SR_TID.X), and S2UR (SR_CTAID.X).
    unsigned int tid = threadIdx.x;
    unsigned int cta = blockIdx.x;

    // UMOV 32@lo/32@hi ELF relocations for &__iket_flight_cfg + LDG.E + ISETP + BRA + EXIT.
    volatile const FlightCfg *cfg = &__iket_flight_cfg;
    unsigned int mode = cfg->mode;
    if (mode == 0u) {
        return;
    }

    // LDG.E.64 (ring_ptr) + CS2R.32 (SR_CLOCKLO) + ATOMG.E.ADD (32-bit cursor).
    unsigned long long ring_ptr = cfg->ring_ptr;
    unsigned int clk = 0u;
    asm volatile("mov.u32 %0, %%clock;" : "=r"(clk));

    unsigned int *hdr = reinterpret_cast<unsigned int *>(ring_ptr);
    unsigned int idx = atomicAdd(&hdr[2], 1u);
    unsigned int cap = hdr[4];

    // ISETP + BRA bypass + IMAD.WIDE (idx * 32) + MOV + STG.E (32-bit stores).
    if (idx < cap) {
        unsigned char *slot = reinterpret_cast<unsigned char *>(
            ring_ptr + 64ull + static_cast<unsigned long long>(idx) * 32ull);
        *reinterpret_cast<unsigned int *>(slot + 0) = clk;
        *reinterpret_cast<unsigned int *>(slot + 12) = 1u;
        *reinterpret_cast<unsigned int *>(slot + 20) = cta;
    }

    // Loop branch (BRA) + IMAD.WIDE + STG.E + 128-byte trailing NOP padding.
    unsigned int acc = tid + cta + mode;
    for (unsigned int i = tid; i < n; i += blockDim.x) {
        out[i] = acc + i;
    }
}
`
}

// PatchCubinArchGaps returns the list of unverified encoding/ABI items that
// prevent [PatchCubinEntryExit] from patching arch, or nil when arch is
// calibrated and supported (currently [SM121a]).
func PatchCubinArchGaps(arch Arch) []string {
	switch normalizePatchArch(arch) {
	case SM121a:
		return nil
	case "sm_103", SM103a:
		out := make([]string, len(sm103PatchGaps))
		copy(out, sm103PatchGaps)
		return out
	default:
		return []string{
			fmt.Sprintf("control-code and flight-cave instruction encodings are calibrated for %s only, not %s", SM121a, arch),
		}
	}
}

// CheckPatchCubinArch reports whether [PatchCubinEntryExit] supports arch.
//
// It returns nil for [SM121a], an error wrapping [cuda.ErrHardwarePending] for
// known architectures (including "sm_103" and [SM103a]) whose SASS opcodes,
// control-word bitfields, or relocation IDs have not yet been verified against
// nvdisasm/silicon, and an error wrapping [cuda.ErrUnsupported] for unknown
// architectures.
func CheckPatchCubinArch(arch Arch) error {
	norm := normalizePatchArch(arch)
	switch norm {
	case SM121a:
		return nil
	case "sm_103", SM103a:
		return fmt.Errorf("cudasass: PatchCubinEntryExit on %s requires encoding verification (%s): %w",
			norm, strings.Join(sm103PatchGaps, "; "), cuda.ErrHardwarePending)
	case "sm_70", "sm_75", "sm_80", "sm_86", "sm_87", "sm_89", "sm_90", "sm_90a",
		"sm_100", "sm_100a", "sm_110", "sm_110a", "sm_120", "sm_120a":
		return fmt.Errorf("cudasass: PatchCubinEntryExit on %s is not calibrated (only %s is calibrated): %w",
			norm, SM121a, cuda.ErrHardwarePending)
	default:
		return fmt.Errorf("cudasass: PatchCubinEntryExit unsupported architecture %q: %w", arch, cuda.ErrUnsupported)
	}
}

func normalizePatchArch(arch Arch) Arch {
	s := strings.ToLower(strings.TrimSpace(string(arch)))
	if strings.HasPrefix(s, "sm") && !strings.HasPrefix(s, "sm_") && len(s) > 2 {
		s = "sm_" + s[2:]
	}
	switch s {
	case "sm_121", "sm_121a", "gb10":
		return SM121a
	case "sm_103":
		return Arch("sm_103")
	case "sm_103a", "gb300", "b300":
		return SM103a
	default:
		return Arch(s)
	}
}

// cubinHeaderSM extracts the SM number from f's ELF header e_flags using the
// CUDA ELF ABI convention (ABI >= 8 uses bits 8..15; ABI < 8 uses bits 0..7).
// A return value of 0 means e_flags did not encode an SM number.
func cubinHeaderSM(f *cubin.File) int {
	if f == nil {
		return 0
	}
	flags := f.Header.Flags
	if f.Header.Ident[elf.EI_ABIVERSION] >= 8 {
		return int((flags >> 8) & 0xff)
	}
	return int(flags & 0xff)
}

// CubinArch returns the [Arch] encoded in image's CUDA ELF header, or an error
// if image is not a little-endian EM_CUDA ELF or encodes no SM number.
func CubinArch(image []byte) (Arch, error) {
	if len(image) < 52 {
		return "", fmt.Errorf("cudasass: cubin image too short (%d bytes)", len(image))
	}
	if string(image[:len(elf.ELFMAG)]) != elf.ELFMAG ||
		image[elf.EI_DATA] != byte(elf.ELFDATA2LSB) ||
		elf.Machine(binary.LittleEndian.Uint16(image[18:20])) != elf.EM_CUDA {
		return "", fmt.Errorf("%w: not a little-endian EM_CUDA ELF image", ErrUnsupportedMachine)
	}
	off := 48
	if image[elf.EI_CLASS] == byte(elf.ELFCLASS32) {
		off = 36
	}
	flags := binary.LittleEndian.Uint32(image[off:])
	sm := flags & 0xff
	if image[elf.EI_ABIVERSION] >= 8 {
		sm = (flags >> 8) & 0xff
	}
	if sm == 0 {
		return "", fmt.Errorf("cudasass: cubin e_flags %#x records no SM", flags)
	}
	return archFromSMNumber(int(sm)), nil
}

func archFromSMNumber(sm int) Arch {
	switch sm {
	case 121:
		return SM121a
	case 103:
		return SM103a
	default:
		return Arch(fmt.Sprintf("sm_%d", sm))
	}
}
