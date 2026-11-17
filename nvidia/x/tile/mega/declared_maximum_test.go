package mega_test

import (
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/internal/testdeadline"
	"github.com/tmc/lib/nvidia/x/host/taskgraph"
	"github.com/tmc/lib/nvidia/x/tile/mega"
)

type extentBody struct{}

func (extentBody) Inputs() int { return 1 }
func (extentBody) Source(in []string, out string) (string, error) {
	return out + " = " + in[0] + ";", nil
}
func (extentBody) Evaluate(in []uint32) uint32 { return in[0] }

func TestProgramRequiresMaximum(t *testing.T) {
	g, _ := taskgraph.New([]taskgraph.Task{{ID: "a", Scope: taskgraph.ScopeDevice}})
	for _, op := range []mega.Operation{{Kind: mega.Add}, {Kind: mega.Multiply}, {Body: extentBody{}}} {
		grid := mega.Grid{CTAs: 1, ThreadsPerCTA: 32}
		ops := map[string]mega.Operation{"a": op}
		if p, err := mega.NewProgram(g, ops, grid, mega.SM80); err == nil || p != nil || !strings.Contains(err.Error(), "nonzero maximum") {
			t.Fatalf("undeclared bound: p=%v err=%v", p, err)
		}
		grid.MaxElements = 4
		p, err := mega.NewProgram(g, ops, grid, mega.SM80)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := p.Invocation(4); err != nil {
			t.Fatal(err)
		}
		if _, err := p.Invocation(5); err == nil {
			t.Fatal("invocation exceeds maximum")
		}
		if _, err := p.Storage(5); err == nil {
			t.Fatal("storage exceeds maximum")
		}
		src, err := p.Source()
		if err != nil {
			t.Fatal(err)
		}
		if strings.Count(src, "if (n > 4u)") != 2 {
			t.Fatal("ordinary/persistent bound mismatch")
		}
	}
}

// Run only the emitted ordinary entry's extent guard as host C++. This is
// not device or synchronization qualification. The stub payload gives an
// independent canary oracle for a bound removed from that actual entry.
func TestOrdinaryDeclaredMaximum(t *testing.T) {
	g, _ := taskgraph.New([]taskgraph.Task{{ID: "a", Scope: taskgraph.ScopeDevice}})
	src, err := mega.ProgramSource(g, map[string]mega.Operation{"a": {Kind: mega.Add, Scalar: 3}}, mega.Grid{CTAs: 1, ThreadsPerCTA: 32, MaxElements: 4}, mega.SM80)
	if err != nil {
		t.Fatal(err)
	}
	start := strings.Index(src, "extern \"C\" __global__ void ordinary_task")
	if start < 0 {
		t.Fatal("ordinary entry missing")
	}
	code := `#include <cstddef>
#define __global__
struct Dim { unsigned x; };
Dim blockIdx{0},blockDim{32},threadIdx{0};
int dependency(unsigned) {return -1;}
unsigned dispatch(unsigned,unsigned x){return x+3;}
` + src[start:] + `
int main(){
 unsigned in[5]={1,2,3,4,5},out[5]={99,99,99,99,99};
 for(threadIdx.x=0;threadIdx.x<5;threadIdx.x++) ordinary_task(in,out,5,0);
 for(unsigned x:out) if(x!=99) return 1;
 for(threadIdx.x=0;threadIdx.x<5;threadIdx.x++) ordinary_task(in,out,4,0);
 for(unsigned i=0;i<4;i++) if(out[i]!=in[i]+3) return 2;
 if(out[4]!=99) return 3;
}
`
	dir := t.TempDir()
	cc, bin := filepath.Join(dir, "bound.cc"), filepath.Join(dir, "bound")
	if err := os.WriteFile(cc, []byte(code), 0600); err != nil {
		t.Fatal(err)
	}
	compiler, err := exec.LookPath("clang++")
	if err != nil {
		t.Fatal(err)
	}
	ctx := testdeadline.Context(t)
	if out, err := testdeadline.Command(ctx, compiler, "-std=c++11", cc, "-o", bin).CombinedOutput(); err != nil {
		t.Fatalf("host ordinary compile: %v %s", testdeadline.Err(ctx, err), out)
	}
	if out, err := exec.Command(bin).CombinedOutput(); err != nil {
		t.Fatalf("host ordinary extent guard: %v %s", err, out)
	}
}
