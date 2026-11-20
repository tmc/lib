package ptxpass

import (
	"fmt"
	"io/fs"
	"os"
	"os/exec"
	"path/filepath"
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
// module and checks that both parsers read the result. With
// PTXPASS_PTXAS set to a ptxas binary it also assembles the original and
// the rewritten module for the module's target, and requires the
// rewritten one to assemble whenever the original does.
func TestRewriteCorpus(t *testing.T) {
	ptxas := os.Getenv("PTXPASS_PTXAS")
	compile := ptxas != ""
	dir := t.TempDir()
	var files, removed, probed, compiled int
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
		for _, f := range m.Funcs() {
			if f.Body != nil {
				removed += RemoveDeadRegs(f)
			}
		}
		for _, f := range m.Funcs() {
			if f.Entry && f.Body != nil {
				probed++
			}
		}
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
		if !compile {
			continue
		}
		arch := m.Target()
		if !strings.HasPrefix(arch, "sm_") {
			continue
		}
		if err := assemble(ptxas, dir, src, arch); err != nil {
			t.Logf("%s: original does not assemble for %s, skipped: %v", path, arch, firstLine(err))
			continue
		}
		if err := assemble(ptxas, dir, []byte(out), arch); err != nil {
			t.Errorf("%s: rewritten module does not assemble for %s: %v", path, arch, err)
			continue
		}
		compiled++
	}
	t.Logf("%d modules, %d instructions deleted, %d kernels probed, %d assembled by ptxas", files, removed, probed, compiled)
}

func assemble(ptxas, dir string, src []byte, arch string) error {
	in := filepath.Join(dir, "m.ptx")
	if err := os.WriteFile(in, src, 0o644); err != nil {
		return err
	}
	out, err := exec.Command(ptxas, "-arch="+arch, "-o", filepath.Join(dir, "m.cubin"), in).CombinedOutput()
	if err != nil {
		return fmt.Errorf("ptxas: %w\n%s", err, out)
	}
	return nil
}

func firstLine(err error) string {
	s, _, _ := strings.Cut(err.Error(), "\n")
	return s
}
