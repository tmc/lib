package mioprobe

import (
	"context"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"

	"github.com/tmc/lib/nvidia/internal/cudatool"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/isa/sass"
)

// A Toolchain names the ptxas and nvdisasm that build and check kernels,
// and the target SM architecture (for example "sm_90a" or "sm_121a").
// Empty tool paths search standard CUDA toolkit locations and PATH;
// an empty TempDir uses the operating system's.
type Toolchain struct {
	PTXAS, NVDisasm, TempDir string
	Arch                     string
}

// A Built is one arm's kernel, ready to load.
type Built struct {
	Arm   Arm
	K     int
	PTX   string
	Cubin []byte
	SASS  string       // nvdisasm -c listing of Cubin
	Loops []LoopCensus // the timed and tail loops of SASS, which passed CheckLoops
}

// Build compiles a's kernel with k instructions under test, patches it if a
// is patched, and checks the census of the kernel that will run and that
// its tail-loop timers follow the tail loop.
func (tc Toolchain) Build(ctx context.Context, a Arm, k int) (*Built, error) {
	if tc.Arch == "" {
		return nil, fmt.Errorf("arm %s k=%d: target arch is required", a.Name, k)
	}
	sm, err := cuda.ParseSM(tc.Arch)
	if err != nil {
		return nil, fmt.Errorf("arm %s k=%d: %w", a.Name, k, err)
	}
	if a.Patched() && !isPatchCalibrated(sm) {
		return nil, fmt.Errorf("arm %s k=%d: selector patching on %s: %w", a.Name, k, sm.Target(), cuda.ErrUnsupported)
	}
	src, err := a.PTXFor(sm, k)
	if err != nil {
		return nil, err
	}
	cubin, err := tc.compile(ctx, src, sm.Target())
	if err != nil {
		return nil, fmt.Errorf("arm %s k=%d: %w", a.Name, k, err)
	}
	sass, c, err := tc.census(ctx, cubin)
	if err != nil {
		return nil, fmt.Errorf("arm %s k=%d: %w", a.Name, k, err)
	}
	if err := CheckLoops(c, a, a.SourceReg(), k); err != nil {
		return nil, fmt.Errorf("ptxas output: %w", err)
	}
	if a.Patched() {
		var offs []uint64
		for _, l := range c {
			for _, in := range l.Reads {
				offs = append(offs, in.Offset)
			}
		}
		cubin, err = PatchSelector(cubin, offs, a.Patch)
		if err != nil {
			return nil, fmt.Errorf("arm %s k=%d: %w", a.Name, k, err)
		}
		before := c
		sass, c, err = tc.census(ctx, cubin)
		if err != nil {
			return nil, fmt.Errorf("arm %s k=%d patched: %w", a.Name, k, err)
		}
		if err := CheckLoops(c, a, a.Reg, k); err != nil {
			return nil, fmt.Errorf("patched: %w", err)
		}
		for i := range c {
			if err := samePatched(before[i], c[i], a.SourceReg(), a.Reg); err != nil {
				return nil, fmt.Errorf("arm %s k=%d patched: %w", a.Name, k, err)
			}
		}
	}
	if err := CheckTailTimers(sass); err != nil {
		return nil, fmt.Errorf("arm %s k=%d: %w", a.Name, k, err)
	}
	return &Built{Arm: a, K: k, PTX: src, Cubin: cubin, SASS: sass, Loops: c}, nil
}

// samePatched reports an error unless after's loop is before's with every
// read of from replaced by a read of to, and nothing else changed.
func samePatched(before, after LoopCensus, from, to string) error {
	if len(before.Body) != len(after.Body) {
		return fmt.Errorf("loop length %d after patch, %d before", len(after.Body), len(before.Body))
	}
	for i, b := range before.Body {
		want := b.Text
		if b.Reg == from {
			want = strings.Replace(want, from, to, 1)
		}
		if a := after.Body[i]; a.Text != want || a.Offset != b.Offset {
			return fmt.Errorf("at %#x: %q after patch, want %q", a.Offset, a.Text, want)
		}
	}
	return nil
}

func (tc Toolchain) compile(ctx context.Context, src, arch string) ([]byte, error) {
	dir, err := os.MkdirTemp(tc.TempDir, "mioprobe-")
	if err != nil {
		return nil, fmt.Errorf("compile: %w", err)
	}
	defer os.RemoveAll(dir)
	in, out := filepath.Join(dir, "k.ptx"), filepath.Join(dir, "k.cubin")
	if err := os.WriteFile(in, []byte(src), 0o600); err != nil {
		return nil, fmt.Errorf("compile: %w", err)
	}
	ptxas, err := cudatool.LookTool("ptxas", tc.PTXAS)
	if err != nil {
		return nil, fmt.Errorf("compile: %w", err)
	}
	if b, err := exec.CommandContext(ctx, ptxas, "-arch="+arch, "-o", out, in).CombinedOutput(); err != nil {
		return nil, fmt.Errorf("ptxas: %w: %s", err, b)
	}
	b, err := os.ReadFile(out)
	if err != nil {
		return nil, fmt.Errorf("compile: %w", err)
	}
	return b, nil
}

func (tc Toolchain) census(ctx context.Context, cubin []byte) (string, []LoopCensus, error) {
	d := sass.Disassembler{Path: tc.NVDisasm, TempDir: tc.TempDir}
	out, err := d.Disassemble(ctx, cubin, sass.Options{PrintCode: true})
	if err != nil {
		return "", nil, fmt.Errorf("nvdisasm: %w: %s", err, out.Stderr)
	}
	sass := string(out.Stdout)
	c, err := Census(sass)
	return sass, c, err
}
