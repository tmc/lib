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
// kernels, and of a 1 by 2048 by 2048 matmul in loop and unrolled form, to
// the directory named by TILEIRLOWER_BYTECODE_DIR, for a GPU runner to
// assemble with tileiras and launch. Each row kernel runs with one tile
// block per row, each matmul with Matmul.Grid's grid, and each takes its
// parameters in the order NAME.mlir declares them, outputs first.
// MANIFEST lists each file's SHA-256.
func TestWriteBytecode(t *testing.T) {
	dir := os.Getenv(bytecodeDirEnv)
	if dir == "" {
		t.Skipf("%s is unset", bytecodeDirEnv)
	}
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	var mods []*tileir.Module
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
		mods = append(mods, mod)
	}
	for _, m := range []Matmul{
		{Name: "mm_decode_2048_loop", M: 1, N: 2048, K: 2048},
		{Name: "mm_decode_2048_unrolled", M: 1, N: 2048, K: 2048, Unroll: true},
	} {
		mod, err := LowerMatmul(m)
		if err != nil {
			t.Fatal(err)
		}
		mods = append(mods, mod)
	}
	var manifest strings.Builder
	for _, mod := range mods {
		name := mod.Functions[0].Name
		bc, err := mod.EncodeBytecode()
		if err != nil {
			t.Fatal(err)
		}
		for _, f := range []struct {
			name string
			data []byte
		}{{name + ".tilebc", bc}, {name + ".mlir", []byte(mod.String())}} {
			if err := os.WriteFile(filepath.Join(dir, f.name), f.data, 0o644); err != nil {
				t.Fatal(err)
			}
			fmt.Fprintf(&manifest, "%x  %s\n", sha256.Sum256(f.data), f.name)
		}
		// What a runner reads back must decode as the module's bytecode.
		data, err := os.ReadFile(filepath.Join(dir, name+".tilebc"))
		if err != nil {
			t.Fatal(err)
		}
		if _, err := tileir.DecodeBytecodeBytes(data); err != nil || !bytes.Equal(data, bc) {
			t.Fatalf("%s.tilebc does not read back as its bytecode: %v", name, err)
		}
	}
	if err := os.WriteFile(filepath.Join(dir, "MANIFEST"), []byte(manifest.String()), 0o644); err != nil {
		t.Fatal(err)
	}
	t.Logf("wrote to %s:\n%s", dir, manifest.String())
}
