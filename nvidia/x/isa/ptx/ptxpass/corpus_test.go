package ptxpass

import (
	"fmt"
	"io/fs"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/isa/ptx"
	"github.com/tmc/lib/nvidia/x/isa/ptx/ptxast"
)

// corpus returns ptxast's round-trip corpus: every .ptx file in the
// nvidia module, and those under $PTXAST_CORPUS.
func corpus(t *testing.T) []string {
	t.Helper()
	var files []string
	walk := func(root string) {
		err := filepath.WalkDir(root, func(path string, d fs.DirEntry, err error) error {
			if err != nil {
				return err
			}
			if d.IsDir() && (d.Name() == ".claude" || d.Name() == "fuzz") {
				return filepath.SkipDir
			}
			if !d.IsDir() && strings.HasSuffix(path, ".ptx") {
				files = append(files, path)
			}
			return nil
		})
		if err != nil {
			t.Fatal(err)
		}
	}
	walk(filepath.Join("..", "..", "..", ".."))
	if dir := os.Getenv("PTXAST_CORPUS"); dir != "" {
		walk(dir)
	}
	return files
}

// TestRewriteCorpus applies DeadRegs and TimingProbe to every corpus
// module, logs each deleted instruction, and checks that both parsers
// read the result. With PTXPASS_PTXAS set to a ptxas binary it also
// assembles the original and the rewritten module for the module's
// target, requires the rewritten one to assemble whenever the original
// does, and requires the DeadRegs rewrite alone to assemble to the
// original's SASS.
func TestRewriteCorpus(t *testing.T) {
	ptxas := os.Getenv("PTXPASS_PTXAS")
	dir := t.TempDir()
	var files, removed, probed, assembled, sameSASS, skipped, virtual int
	for _, path := range corpus(t) {
		src, err := os.ReadFile(path)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := ptx.ParseBytes(src); err != nil {
			continue
		}
		m, err := ptxast.Parse(src)
		if err != nil {
			t.Errorf("%s: %v", path, err)
			continue
		}
		files++
		n := 0
		for _, f := range m.Funcs() {
			if f.Body == nil {
				continue
			}
			before := ptxast.Instrs(f.Body)
			n += RemoveDeadRegs(f)
			after := ptxast.Instrs(f.Body)
			for _, in := range before {
				if !slices.Contains(after, in) {
					t.Logf("%s: %s: deleted %s", path, f.Name, in)
				}
			}
			if f.Entry {
				probed++
			}
		}
		removed += n
		dre := m.String()
		if _, err := Run(m, TimingProbe{}); err != nil {
			t.Errorf("%s: %v", path, err)
			continue
		}
		out := m.String()
		if _, err := ptxast.ParseString(out); err != nil {
			t.Errorf("%s: rewritten module: %v", path, err)
			continue
		}
		if _, err := ptx.ParseString(out); err != nil {
			t.Errorf("%s: ptx.Parse of rewritten module: %v", path, err)
			continue
		}
		if ptxas == "" {
			continue
		}
		arch := m.Target()
		if !strings.HasPrefix(arch, "sm_") {
			t.Logf("%s: target %s is not a physical architecture, skipped", path, arch)
			virtual++
			continue
		}
		orig, err := assembleSASS(ptxas, dir, src, arch)
		if err != nil {
			t.Logf("%s: original does not assemble for %s, skipped: %v", path, arch, firstLine(err))
			skipped++
			continue
		}
		if _, err := assembleSASS(ptxas, dir, []byte(out), arch); err != nil {
			t.Errorf("%s: rewritten module does not assemble for %s: %v", path, arch, err)
			continue
		}
		assembled++
		if n == 0 {
			continue
		}
		// ptxas deletes dead code itself, so a DeadRegs rewrite that
		// preserves the semantics assembles to the same SASS.
		got, err := assembleSASS(ptxas, dir, []byte(dre), arch)
		if err != nil {
			t.Errorf("%s: DeadRegs rewrite does not assemble: %v", path, err)
			continue
		}
		if got != orig {
			t.Errorf("%s: DeadRegs rewrite assembles to different SASS", path)
			continue
		}
		sameSASS++
	}
	t.Logf("%d modules, %d instructions deleted, %d kernels probed", files, removed, probed)
	if ptxas != "" {
		t.Logf("ptxas: %d rewritten modules assembled, %d with deletions assemble to identical SASS; skipped %d virtual targets and %d originals that do not assemble", assembled, sameSASS, virtual, skipped)
	}
}

func assemble(ptxas, dir string, src []byte, arch string) error {
	_, err := assembleSASS(ptxas, dir, src, arch)
	return err
}

// assembleSASS assembles src with ptxas and returns the cubin's SASS,
// disassembled by the nvdisasm beside ptxas.
func assembleSASS(ptxas, dir string, src []byte, arch string) (string, error) {
	in, cubin := filepath.Join(dir, "m.ptx"), filepath.Join(dir, "m.cubin")
	if err := os.WriteFile(in, src, 0o644); err != nil {
		return "", err
	}
	out, err := exec.Command(ptxas, "-arch="+arch, "-o", cubin, in).CombinedOutput()
	if err != nil {
		return "", fmt.Errorf("ptxas: %w\n%s", err, out)
	}
	sass, err := exec.Command(filepath.Join(filepath.Dir(ptxas), "nvdisasm"), "-c", cubin).Output()
	if err != nil {
		return "", fmt.Errorf("nvdisasm: %w", err)
	}
	return string(sass), nil
}

func firstLine(err error) string {
	s, _, _ := strings.Cut(err.Error(), "\n")
	return s
}
