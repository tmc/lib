package cudamega

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/cudasass"
	"github.com/tmc/lib/nvidia/x/internal/cudatool"
	"github.com/tmc/lib/nvidia/x/sassequiv"
)

// localityRegsPTX is a PTX 9.5 kernel that stores %smid and the two
// locality-domain registers, or, with the literal 0 for both, the null
// control. The %s are the target and the two register operands.
const localityRegsPTX = `.version 9.5
.target %s
.address_size 64
.visible .entry locality_regs(.param .u64 out)
{
	.reg .b32 %%r<4>;
	.reg .b64 %%rd<3>;
	ld.param.u64 %%rd1, [out];
	cvta.to.global.u64 %%rd2, %%rd1;
	mov.u32 %%r1, %%smid;
	mov.u32 %%r2, %s;
	mov.u32 %%r3, %s;
	st.global.u32 [%%rd2], %%r1;
	st.global.u32 [%%rd2+4], %%r2;
	st.global.u32 [%%rd2+8], %%r3;
	ret;
}
`

// localityReads returns the special-register reads in fn other than the
// one %smid lowers to (SR_VIRTUALSMID), and the constant-bank loads with a
// register index, as nvdisasm spells them.
func localityReads(fn *cudasass.Function) []string {
	var reads []string
	for _, in := range fn.Instructions {
		switch op := cudasass.BaseOpcode(in.Opcode); {
		case op == "S2R" || op == "S2UR" || op == "CS2R":
			if !strings.Contains(in.Operands, "SR_VIRTUALSMID") {
				reads = append(reads, in.Opcode+" "+in.Operands)
			}
		case op == "LDC" && strings.Contains(in.Operands, "][R"):
			reads = append(reads, in.Opcode+" "+in.Operands)
		}
	}
	return reads
}

// TestLocalityRegistersSASS checks what ptxas does with
// %locality_domain_id and %locality_domain_supplemental_sm. On sm_121a,
// which has one locality domain, it must read neither: the kernel that
// stores them must compile to the same computation, under [sassequiv],
// as one that stores the literal 0. The sm_100a compilation is the
// positive control: there the registers must be read at run time and the
// kernel must differ from the literal-0 one; if not, the checks cannot
// tell a read from a constant. It is a compile-only check. It skips,
// which is not a pass, without a ptxas of CUDA 13.5 or later, which
// $CUDA_HOME or $CUDAMEGA_PTXAS selects, and an nvdisasm beside it.
func TestLocalityRegistersSASS(t *testing.T) {
	ptxas, err := cudatool.LookTool("ptxas", os.Getenv("CUDAMEGA_PTXAS"))
	if err != nil {
		t.Skipf("SKIPPED, NOT VERIFIED: %v", err)
	}
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Minute)
	defer cancel()
	out, err := cudatool.Run(ctx, ptxas, "", nil, "--version")
	if err != nil {
		t.Fatalf("ptxas --version: %v", err)
	}
	v, ok := cudatool.ParseVersion(out.Stdout)
	if !ok || v.Compare(cudatool.V(13, 5)) < 0 {
		t.Skipf("SKIPPED, NOT VERIFIED: %s is CUDA %v; %%locality_domain_id needs PTX 9.5, CUDA 13.5", ptxas, v)
	}
	nvdisasm := filepath.Join(filepath.Dir(out.Path), "nvdisasm")
	if _, err := os.Stat(nvdisasm); err != nil {
		t.Skipf("SKIPPED, NOT VERIFIED: no nvdisasm beside %s: %v", out.Path, err)
	}
	t.Logf("%s: CUDA %v", out.Path, v)
	dir := t.TempDir()
	sass := func(t *testing.T, target, id, supp string) *cudasass.Function {
		t.Helper()
		name := filepath.Join(dir, target+"-"+strings.Trim(id, "%"))
		if err := os.WriteFile(name+".ptx", fmt.Appendf(nil, localityRegsPTX, target, id, supp), 0o644); err != nil {
			t.Fatal(err)
		}
		if out, err := cudatool.Run(ctx, ptxas, "", nil, "-arch="+target, name+".ptx", "-o", name+".cubin"); err != nil {
			t.Fatalf("ptxas %s: %v\n%s", target, err, out.Stderr)
		}
		cubin, err := os.ReadFile(name + ".cubin")
		if err != nil {
			t.Fatal(err)
		}
		out, err := cudasass.Disassembler{Path: nvdisasm}.Disassemble(ctx, cubin, cudasass.Options{})
		if err != nil {
			t.Fatal(err)
		}
		d, err := cudasass.ParseString(string(out.Stdout))
		if err != nil {
			t.Fatal(err)
		}
		fn := d.Function("locality_regs")
		if fn == nil {
			t.Fatalf("%s: no locality_regs in\n%s", target, out.Stdout)
		}
		var lines []string
		for _, in := range fn.Instructions {
			lines = append(lines, in.Opcode+" "+in.Operands)
		}
		t.Logf("%s %s:\n\t%s", target, id, strings.Join(lines, "\n\t"))
		return fn
	}
	for _, tt := range []struct {
		target string
		reads  bool
	}{
		{"sm_100a", true},
		{"sm_121a", false},
	} {
		t.Run(tt.target, func(t *testing.T) {
			regs := sass(t, tt.target, "%locality_domain_id", "%locality_domain_supplemental_sm")
			zero := sass(t, tt.target, "0", "0")
			if r := localityReads(zero); len(r) > 0 {
				t.Errorf("literal-0 kernel reads %q; the detector fires without a read", r)
			}
			r := localityReads(regs)
			if got := len(r) > 0; got != tt.reads {
				t.Errorf("register reads %q: read %v, want %v", r, got, tt.reads)
			}
			res := sassequiv.Compare(zero, regs)
			t.Logf("against the literal-0 kernel: %v", res)
			if want := sassequiv.Equal; tt.reads == (res.Verdict == want) {
				t.Errorf("against the literal-0 kernel: %v; want Equal %v", res, !tt.reads)
			}
		})
	}
}
