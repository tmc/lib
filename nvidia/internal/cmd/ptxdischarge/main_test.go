package main

import (
	"bytes"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/internal/cudahazard/ptxdischarge"
	"github.com/tmc/lib/nvidia/internal/cudahazard/ptxhazard"
	"github.com/tmc/lib/nvidia/x/host/equiv"
)

const src = `.version 8.3
.target sm_90
.address_size 64
.visible .entry pack(.param .u64 pack_param_0, .param .u32 pack_param_1) {
.reg .b32 %r<6>;
.reg .b64 %rd<4>;
ld.param.u64 %rd0, [pack_param_0];
ld.param.u32 %r0, [pack_param_1];
mov.u32 %r1, %ctaid.y;
shl.b32 %r2, %r1, 6;
mul.lo.s32 %r3, %r2, %r0;
cvt.u64.u32 %rd1, %r3;
shl.b64 %rd1, %rd1, 2;
add.s64 %rd2, %rd0, %rd1;
ld.global.u32 %r4, [%rd2];
ret;
}
`

// TestRun checks that the report prints the contract each entry is held
// to, the product bounds included, and the verdicts it leads to.
func TestRun(t *testing.T) {
	z3 := os.Getenv("PTXDISCHARGE_Z3")
	if z3 == "" {
		var err error
		if z3, err = exec.LookPath("z3"); err != nil {
			t.Skip("z3 not found; set PTXDISCHARGE_Z3 or put z3 on PATH")
		}
	}
	dir := t.TempDir()
	ptx := filepath.Join(dir, "k.ptx")
	contracts := filepath.Join(dir, "k.json")
	if err := os.WriteFile(ptx, []byte(src), 0o666); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(contracts, []byte(`{"rules": [{"match": "pack", "params": {"p1": [1, 65536]},
		"products": [{"terms": ["nctaid.y", "p1"], "max": 1048576}]}]}`), 0o666); err != nil {
		t.Fatal(err)
	}
	for _, tt := range []struct {
		name  string
		files []string
		want  []string
	}{
		{"default", nil, []string{
			"pack: contract default=[0, 2147483647] nctaid.x=",
			"k.ptx:11: COUNTEREXAMPLE: pack limit 4294967295 bound 64*nctaid.y*p1",
			"pack: COUNTEREXAMPLE sites=1 proved=0 (by slice 0) cex=1 unknown=0",
		}},
		{"contract", []string{contracts}, []string{
			"p1=[1, 65536]",
			"nctaid.y*p1<=1048576",
			"k.ptx:11: PROVED: pack limit 4294967295 bound",
			"pack: PROVED sites=1 proved=1 (by slice 0) cex=0 unknown=0",
		}},
	} {
		t.Run(tt.name, func(t *testing.T) {
			k, err := ptxhazard.ReadContractFiles(tt.files)
			if err != nil {
				t.Fatal(err)
			}
			c := &ptxdischarge.Checker{Solver: &equiv.Z3{Path: z3, Timeout: 30 * time.Second}, Contract: k.ForEntry}
			var stdout, stderr bytes.Buffer
			if st := run(c, []string{ptx}, nil, true, &stdout, &stderr); st != 0 {
				t.Fatalf("status %d: %s", st, &stderr)
			}
			for _, w := range tt.want {
				if !strings.Contains(stdout.String(), w) {
					t.Errorf("output lacks %q:\n%s", w, &stdout)
				}
			}
		})
	}
}
