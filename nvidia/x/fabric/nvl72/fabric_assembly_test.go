package nvl72

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/internal/testdeadline"
	"github.com/tmc/lib/nvidia/x/host/sys"
)

// TestAssemblePTX is a CPU-only CUDA toolkit gate, separate from device tests.
// All source, compiler output, cubins and disassembly stay in the supplied
// task directory for review. No SASS mnemonic is classified by analogy.
func TestAssemblePTX(t *testing.T) {
	dir := os.Getenv("CUDAFABRIC_ASSEMBLY_DIR")
	if dir == "" {
		t.Skip("set CUDAFABRIC_ASSEMBLY_DIR for the CUDA 13.5 compiler gate")
	}
	must := func(t *testing.T, err error) {
		t.Helper()
		if err != nil {
			t.Fatal(err)
		}
	}
	must(t, os.MkdirAll(dir, 0755))
	root := os.Getenv("CUDAFABRIC_TOOLKIT")
	var compiler, nvdisasm string
	if root != "" {
		compiler = filepath.Join(root, "bin", "ptxas")
		nvdisasm = filepath.Join(root, "bin", "nvdisasm")
	} else {
		var err error
		compiler, err = sys.LookCUDATool("ptxas", "")
		must(t, err)
		nvdisasm, err = sys.LookCUDATool("nvdisasm", "")
		must(t, err)
	}
	ctx := testdeadline.Context(t)
	version, err := testdeadline.Command(ctx, compiler, "--version").CombinedOutput()
	must(t, os.WriteFile(filepath.Join(dir, "ptxas-version.txt"), version, 0644))
	must(t, testdeadline.Err(ctx, err))
	if !strings.Contains(string(version), "release 13.5") {
		t.Fatalf("requires CUDA 13.5: %s", version)
	}
	for _, arch := range []string{"sm_100a", "sm_103a", "sm_121a"} {
		for _, op := range []Operation{Put, Get, Reduce, PullReduce} {
			t.Run(arch+"/"+string(op), func(t *testing.T) {
				stem := filepath.Join(dir, arch+"-"+string(op))
				src, err := (FabricPlan{op, 256, arch}).EmitPTX()
				must(t, err)
				must(t, os.WriteFile(stem+".ptx", []byte(src), 0644))
				out, err := testdeadline.Command(ctx, compiler, "-arch="+arch, "-v", stem+".ptx", "-o", stem+".cubin").CombinedOutput()
				must(t, os.WriteFile(stem+".ptxas.log", out, 0644))
				if err != nil {
					t.Fatalf("assemble: %v\n%s", testdeadline.Err(ctx, err), out)
				}
				out, err = testdeadline.Command(ctx, nvdisasm, stem+".cubin").CombinedOutput()
				must(t, os.WriteFile(stem+".sass", out, 0644))
				if err != nil {
					t.Fatalf("disassemble: %v\n%s", testdeadline.Err(ctx, err), out)
				}
				if len(out) == 0 {
					t.Fatal("empty disassembly")
				}
				t.Logf("assembled %s/%s; raw SASS retained, opcode classification pending review", arch, op)
			})
		}
	}
}
