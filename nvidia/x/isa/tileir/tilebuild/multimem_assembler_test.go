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

const multicastTargetDiagnostic = "error: Incompatibility with architecture 'sm_121': multicast pointers require sm_100 or sm_103 or sm_107"

func isMulticastTargetRejection(err error) bool {
	var exit *exec.ExitError
	if !errors.As(err, &exit) || exit.ExitCode() != 5 {
		return false
	}
	for line := range strings.SplitSeq(err.Error(), "\n") {
		if strings.TrimSpace(line) == multicastTargetDiagnostic {
			return true
		}
	}
	return false
}

func TestMultimemTargetRejection(t *testing.T) {
	for _, tc := range []struct {
		name       string
		status     string
		diagnostic string
		want       bool
	}{
		{"multicast_target", "5", multicastTargetDiagnostic, true},
		{"unrelated_error", "5", "error: input is not valid Tile IR", false},
		{"wrong_status", "1", multicastTargetDiagnostic, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			out, err := exec.CommandContext(t.Context(), "sh", "-c", `printf '%s\n' "$1" >&2; exit "$2"`, "sh", tc.diagnostic, tc.status).CombinedOutput()
			if err == nil || strings.TrimSpace(string(out)) != tc.diagnostic {
				t.Fatalf("control process: %v, output %q", err, out)
			}
			err = fmt.Errorf("tileiras assembly failed: %w\n%s", err, out)
			if got := isMulticastTargetRejection(err); got != tc.want {
				t.Fatalf("isMulticastTargetRejection(%v) = %t, want %t", err, got, tc.want)
			}
		})
	}
}

// TestMultimemAssemblers is a compile-only probe for CUDA 13.5.37.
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
		if tool == tileiras && !bytes.Contains(out, []byte("release 13.5, V13.5.37\n")) {
			t.Fatal("expected tileiras 13.5.37")
		}
	}

	code, err := mmModule(mmOptions{}).EncodeBytecodeVersion(v135)
	if err != nil {
		t.Fatal(err)
	}
	for _, arch := range []string{"sm_100", "sm_103", "sm_121"} {
		t.Run("tileiras/"+arch, func(t *testing.T) {
			res, err := tileir.Assemble(t.Context(), code, tileir.WithPath(tileiras), tileir.WithGPUName(arch))
			if arch == "sm_121" {
				if !isMulticastTargetRejection(err) {
					t.Fatalf("expected tileiras exit 5 with the sm_121 multicast-pointer diagnostic, got %v", err)
				}
				t.Logf("compiler rejected target: %v", err)
				return
			}
			if err != nil {
				t.Fatal(err)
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
					t.Fatalf("ptxas: %v\n%s", err, out)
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
