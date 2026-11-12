package qualify

import (
	"bytes"
	"context"
	"debug/elf"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"

	"github.com/tmc/lib/nvidia/x/elfinspect"
)

// A CodeSize is the size of the machine code in a cubin.
type CodeSize struct {
	Bytes    int           // the sum over Sections
	Sections []CodeSection // the executable sections, in file order
}

// A CodeSection is one executable section of a cubin and its size.
type CodeSection struct {
	Name  string // such as ".text.<kernel>"
	Bytes int
}

// CubinCodeSize returns the size of the machine code in a cubin image: the
// section header size (sh_size) of each SHT_PROGBITS section flagged
// SHF_EXECINSTR, and their sum. In a cubin from nvcc or ptxas those are the
// .text.<kernel> sections, one per entry point, each holding the entry and
// the device functions it calls, padded to the section's alignment. The
// count leaves out the constant banks (.nv.constant*), the .nv.info
// records, shared-memory reservations, symbols and debug sections, and
// the padding between sections.
//
// A cubin with no executable section is an error, so that zero bytes never
// stands for an image whose code was not found.
func CubinCodeSize(cubin []byte) (CodeSize, error) {
	f, err := elfinspect.OpenCubin(bytes.NewReader(cubin))
	if err != nil {
		return CodeSize{}, fmt.Errorf("cubin code size: %w", err)
	}
	defer f.Close()
	if f.Machine != elf.EM_CUDA {
		return CodeSize{}, fmt.Errorf("cubin code size: machine %s is not CUDA", f.Machine)
	}
	var cs CodeSize
	for _, s := range f.Sections {
		if s.Type != elf.SHT_PROGBITS || s.Flags&elf.SHF_EXECINSTR == 0 {
			continue
		}
		if s.Size > uint64(len(cubin)) {
			return CodeSize{}, fmt.Errorf("cubin code size: section %s claims %d bytes of a %d-byte image", s.Name, s.Size, len(cubin))
		}
		cs.Sections = append(cs.Sections, CodeSection{Name: s.Name, Bytes: int(s.Size)})
		cs.Bytes += int(s.Size)
	}
	if cs.Bytes == 0 {
		return CodeSize{}, fmt.Errorf("cubin code size: no executable section")
	}
	return cs, nil
}

// A CubinCompiler compiles CUDA C++ source for arch and returns the cubin
// image.
type CubinCompiler interface {
	CompileCubin(ctx context.Context, cudaSource, arch string) ([]byte, error)
}

// CompileCubin invokes nvcc --cubin -arch=<arch> in a temporary directory
// and returns the cubin it writes. Unlike [NVCCPTXASCompiler.CompilePTXAS]
// it has no default arch.
func (c NVCCPTXASCompiler) CompileCubin(ctx context.Context, cudaSource, arch string) ([]byte, error) {
	if strings.TrimSpace(cudaSource) == "" {
		return nil, fmt.Errorf("compile cubin: empty CUDA source")
	}
	arch = strings.TrimSpace(arch)
	if arch == "" {
		return nil, fmt.Errorf("compile cubin: no arch")
	}
	nvcc := strings.TrimSpace(c.NVCC)
	if nvcc == "" {
		nvcc = "nvcc"
	}
	dir, err := os.MkdirTemp("", "qualify-cubin-*")
	if err != nil {
		return nil, fmt.Errorf("compile cubin: %w", err)
	}
	defer os.RemoveAll(dir)

	cuPath := filepath.Join(dir, "plan.cu")
	cubinPath := filepath.Join(dir, "plan.cubin")
	if err := os.WriteFile(cuPath, []byte(cudaSource), 0o600); err != nil {
		return nil, fmt.Errorf("compile cubin: %w", err)
	}
	args := slices.Concat([]string{"--cubin", "-arch=" + arch}, c.ExtraFlags, []string{cuPath, "-o", cubinPath})
	if out, err := exec.CommandContext(ctx, nvcc, args...).CombinedOutput(); err != nil {
		return nil, fmt.Errorf("compile cubin (%s): %w: %s", arch, err, bytes.TrimSpace(out))
	}
	cubin, err := os.ReadFile(cubinPath)
	if err != nil {
		return nil, fmt.Errorf("compile cubin (%s): %w", arch, err)
	}
	return cubin, nil
}

// RecordBeamCodeBytes returns a copy of beam in which each candidate's
// CodeBytes is the [CubinCodeSize] of its source ([StructuralBeamCandidate.Source])
// compiled by c for arch: for a megakernel candidate the one kernel, for a
// multi-launch plan the total over its kernels. A candidate that does not
// compile, or whose cubin has no code, is an error naming it.
func RecordBeamCodeBytes(ctx context.Context, beam []StructuralBeamCandidate, c CubinCompiler, arch string) ([]StructuralBeamCandidate, error) {
	if c == nil {
		return nil, fmt.Errorf("record beam code bytes: nil compiler")
	}
	out := slices.Clone(beam)
	for i := range out {
		src, _, err := out[i].Source()
		if err != nil {
			return nil, fmt.Errorf("record beam code bytes: %s: %w", out[i].Handle(), err)
		}
		cubin, err := c.CompileCubin(ctx, src, arch)
		if err != nil {
			return nil, fmt.Errorf("record beam code bytes: %s: %w", out[i].Handle(), err)
		}
		size, err := CubinCodeSize(cubin)
		if err != nil {
			return nil, fmt.Errorf("record beam code bytes: %s: %w", out[i].Handle(), err)
		}
		out[i].CodeBytes = size.Bytes
	}
	return out, nil
}

// codeBytesRefusal returns why a candidate with n recorded code bytes does
// not pass g.MaxCodeBytes, or "" when it does or the limit is off. A
// candidate with no recorded size does not pass a limit.
func (g StaticGate) codeBytesRefusal(n int) string {
	switch {
	case g.MaxCodeBytes <= 0:
		return ""
	case n <= 0:
		return fmt.Sprintf("code bytes not recorded, max %d", g.MaxCodeBytes)
	case n > g.MaxCodeBytes:
		return fmt.Sprintf("code bytes %d > max %d", n, g.MaxCodeBytes)
	}
	return ""
}
