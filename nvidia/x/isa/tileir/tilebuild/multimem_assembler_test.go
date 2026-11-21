package tilebuild_test

import (
	"bytes"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/isa/tileir"
)

func TestMultimemFixtureMutants(t *testing.T) {
	for _, tc := range []struct {
		name   string
		mutate func(*tileir.Operation)
		want   string
	}{
		{"wrong_opcode", func(op *tileir.Operation) {
			op.OpCode = "cuda_tile.multimem_wrong_view_tko"
		}, "multimem_wrong_view_tko"},
		{"wrong_operand_order", func(op *tileir.Operation) {
			op.Operands[1], op.Operands[2] = op.Operands[2], op.Operands[1]
		}, "multimem index operands"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			m := mmModule(mmOptions{})
			for _, op := range m.Functions[0].Operations {
				if op.OpCode != "cuda_tile.multimem_store_view_tko" {
					continue
				}
				tc.mutate(op)
				if _, err := m.EncodeBytecodeVersion(v135); err == nil || !strings.Contains(err.Error(), tc.want) {
					t.Fatalf("encode mutated store: %v, want %q", err, tc.want)
				}
				return
			}
			t.Fatal("fixture has no multimem store")
		})
	}
}

// TestMultimemAssemblers is a compile-only probe for a CUDA 13.5 toolkit.
// Run on the GB10 under the GPU lease, with TILEIR_MULTIMEM_TOOLKIT pointing
// to the toolkit's bin directory. The resulting cubins are never launched.
func TestMultimemAssemblers(t *testing.T) {
	bin := os.Getenv("TILEIR_MULTIMEM_TOOLKIT")
	if bin == "" {
		t.Skip("set TILEIR_MULTIMEM_TOOLKIT under the GB10 GPU lease")
	}
	tileiras := filepath.Join(bin, "tileiras")
	ptxas := filepath.Join(bin, "ptxas")
	for _, tool := range []string{tileiras, ptxas} {
		out, err := exec.CommandContext(t.Context(), tool, "--version").CombinedOutput()
		if err != nil {
			t.Fatalf("%s --version: %v\n%s", filepath.Base(tool), err, out)
		}
		t.Logf("%s version:\n%s", filepath.Base(tool), out)
	}

	code, err := mmModule(mmOptions{}).EncodeBytecodeVersion(v135)
	if err != nil {
		t.Fatal(err)
	}
	for _, arch := range []string{"sm_100", "sm_103", "sm_121"} {
		t.Run("tileiras/"+arch, func(t *testing.T) {
			res, err := tileir.Assemble(t.Context(), code, tileir.WithPath(tileiras), tileir.WithGPUName(arch))
			if err != nil {
				var exit *exec.ExitError
				if arch != "sm_121" || !errors.As(err, &exit) || exit.ExitCode() <= 0 {
					t.Fatal(err)
				}
				t.Logf("compiler rejected target: %v", err)
				return
			}
			if arch == "sm_121" {
				t.Error("tileiras accepted multimem bytecode on sm_121")
			}
			if !bytes.HasPrefix(res.CUBIN, []byte("\x7fELF")) {
				t.Fatal("tileiras did not produce an ELF cubin")
			}
			t.Log("compiler emitted an ELF cubin")
		})
		for _, tc := range []struct{ name, inst string }{
			{"load_reduce", "multimem.ld_reduce.relaxed.sys.global.add.f32 %value, [%addr];"},
			{"store", "multimem.st.relaxed.sys.global.f32 [%addr], %value;"},
		} {
			t.Run("ptxas/"+arch+"/"+tc.name, func(t *testing.T) {
				dir := t.TempDir()
				input := filepath.Join(dir, "multimem.ptx")
				output := filepath.Join(dir, "multimem.cubin")
				if err := os.WriteFile(input, fmt.Appendf(nil, multimemPTX, arch, tc.inst), 0o600); err != nil {
					t.Fatal(err)
				}
				out, err := exec.CommandContext(t.Context(), ptxas, "-arch="+arch, "-o", output, input).CombinedOutput()
				if err != nil {
					var exit *exec.ExitError
					if arch != "sm_121" || !errors.As(err, &exit) || exit.ExitCode() <= 0 {
						t.Fatalf("ptxas: %v\n%s", err, out)
					}
					t.Logf("compiler rejected target: %v\n%s", err, out)
					return
				}
				code, err := os.ReadFile(output)
				if err != nil {
					t.Fatal(err)
				}
				if !bytes.HasPrefix(code, []byte("\x7fELF")) {
					t.Fatal("ptxas did not produce an ELF cubin")
				}
				t.Log("compiler emitted an ELF cubin")
			})
		}
	}
}

const multimemPTX = `
.version 8.8
.target %s
.address_size 64

.visible .entry probe(.param .u64 addr, .param .u64 out)
{
    .reg .u64 %%addr, %%out;
    .reg .f32 %%value;

    ld.param.u64 %%addr, [addr];
    ld.param.u64 %%out, [out];
    mov.f32 %%value, 0f3F800000;
    %s
    st.global.f32 [%%out], %%value;
    ret;
}
`
