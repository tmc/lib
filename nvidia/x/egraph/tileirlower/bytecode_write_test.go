package tileirlower

import (
	"bytes"
	"crypto/sha256"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/egraph/cudalower"
	"github.com/tmc/lib/nvidia/x/tileir"
)

const bytecodeDirEnv = "TILEIRLOWER_BYTECODE_DIR"

// TestWriteBytecode writes the bytecode and text of the Llama 3.2 1B row
// kernels to the directory named by TILEIRLOWER_BYTECODE_DIR, for a GPU
// runner to assemble with tileiras and launch. Each NAME.tilebc runs with
// one tile block per row and takes its parameters in the order NAME.mlir
// declares them, outputs first. MANIFEST lists each file's SHA-256.
func TestWriteBytecode(t *testing.T) {
	dir := os.Getenv(bytecodeDirEnv)
	if dir == "" {
		t.Skipf("%s is unset", bytecodeDirEnv)
	}
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	var manifest strings.Builder
	for _, k := range []cudalower.RowKernel{
		rmsNormKernel("rmsnorm_2048", 2048, 1e-5),
		residualRMSNormKernel("residual_rmsnorm_2048", 2048, 1e-5),
		swiGLUKernel("swiglu_2048", 2048),
		swiGLUKernel("swiglu_8192", 8192),
	} {
		mod, err := Lower(cudalower.PlanKernel{Row: &k})
		if err != nil {
			t.Fatal(err)
		}
		bc, err := mod.EncodeBytecode()
		if err != nil {
			t.Fatal(err)
		}
		for _, f := range []struct {
			name string
			data []byte
		}{{k.Name + ".tilebc", bc}, {k.Name + ".mlir", []byte(mod.String())}} {
			name, data := f.name, f.data
			if err := os.WriteFile(filepath.Join(dir, name), data, 0o644); err != nil {
				t.Fatal(err)
			}
			fmt.Fprintf(&manifest, "%x  %s\n", sha256.Sum256(data), name)
		}
		// What a runner reads back must decode as the module's bytecode.
		data, err := os.ReadFile(filepath.Join(dir, k.Name+".tilebc"))
		if err != nil {
			t.Fatal(err)
		}
		if _, err := tileir.DecodeBytecodeBytes(data); err != nil || !bytes.Equal(data, bc) {
			t.Fatalf("%s.tilebc does not read back as its bytecode: %v", k.Name, err)
		}
	}
	if err := os.WriteFile(filepath.Join(dir, "MANIFEST"), []byte(manifest.String()), 0o644); err != nil {
		t.Fatal(err)
	}
	t.Logf("wrote to %s:\n%s", dir, manifest.String())
}
