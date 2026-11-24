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

// sm103PatchGaps lists the exact encoding and ABI facts that must be verified
// against nvdisasm -b SM103a / sm_103a silicon before PatchCubinEntryExit can
// emit trampolines into sm_103 / sm_103a cubins.
var sm103PatchGaps = []string{
	"control-word bitfield layout (DecodeControl/EncodeControl) is calibrated for sm_121a only; sm_103a requires nvdisasm -b SM103a -json sweep",
	"12-bit opcodes and operand bitfields for the 13 flight-cave/trampoline instructions (BRA, NOP, EXIT, LDCU.64, UMOV, MOV, LDG.E, STG.E, ISETP, ATOMG.E.ADD, IMAD.WIDE, CS2R, S2UR) are verified for sm_121a only; native ISA tables in decode.go cover SM90/SM100/SM120 without SM103",
	"displaced-entry opcode allowlist (NOP, LDC, LDCU, S2R, S2UR, IADD) has not been verified against sm_103a ptxas prologues",
	".nv.constant0 global memory descriptor offset (0x358 on sm_121a) has not been verified on sm_103a",
	"ELF64 relocation type IDs (RCudaAbs32Lo32=56, RCudaAbs32Hi32=57) for UMOV 32@lo/32@hi have not been verified on sm_103a",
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
// control-word bitfields, constant-bank descriptor offset, and relocation IDs
// have not yet been verified against nvdisasm/silicon, and an error wrapping
// [cuda.ErrUnsupported] for unknown architectures.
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
