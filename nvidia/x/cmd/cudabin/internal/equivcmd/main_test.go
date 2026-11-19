package equivcmd

import (
	"bytes"
	"os"
	"os/exec"
	"path/filepath"
	"reflect"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/host/equiv"
)

func TestParseLaunch(t *testing.T) {
	dir := t.TempDir()
	file := filepath.Join(dir, "k.launch")
	if err := os.WriteFile(file, []byte("elems_per_program=1024\nthreads=128\noffset=4\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	tests := []struct {
		name    string
		spec    string
		nparams int
		want    *equiv.Launch
		err     string
	}{
		{
			name: "inline", spec: "threads=64,elems_per_program=64", nparams: 4,
			want: &equiv.Launch{Block: 64, ElemsPerBlock: 64, Params: []int{0, 1, 2, 3}},
		},
		{
			name: "file with extra params", spec: file, nparams: 6,
			want: &equiv.Launch{Block: 128, ElemsPerBlock: 1024, Offset: map[int]uint64{0: 4}, Params: []int{0, 1, 2, 3, -1, -1}},
		},
		{
			name: "fixed grid", spec: "threads=256,grid=96,align=16", nparams: 4,
			want: &equiv.Launch{Block: 256, Grid: 96, Align: 16, Params: []int{0, 1, 2, 3}},
		},
		{name: "both grids", spec: "threads=1,grid=2,elems_per_program=3", nparams: 4, err: "exactly one"},
		{name: "no grid", spec: "threads=1,offset=0", nparams: 4, err: "exactly one"},
		{name: "unknown key", spec: "threads=1,blocks=2", nparams: 4, err: "unknown key"},
		{name: "too few params", spec: "threads=1,grid=1", nparams: 3, err: "parameters"},
	}
	for _, tt := range tests {
		got, err := parseLaunch(tt.spec, tt.nparams, 4)
		if tt.err != "" {
			if err == nil || !strings.Contains(err.Error(), tt.err) {
				t.Errorf("%s: err = %v, want %q", tt.name, err, tt.err)
			}
			continue
		}
		if err != nil {
			t.Errorf("%s: %v", tt.name, err)
			continue
		}
		if !reflect.DeepEqual(got, tt.want) {
			t.Errorf("%s: got %+v, want %+v", tt.name, got, tt.want)
		}
	}
}

func TestParseArgs(t *testing.T) {
	tests := []struct {
		spec string
		want []equiv.Arg
		err  bool
	}{
		{"in:x:4,out:y:2,count:n", []equiv.Arg{{Name: "x", Role: equiv.In, ElemBytes: 4}, {Name: "y", Role: equiv.Out, ElemBytes: 2}, {Name: "n", Role: equiv.Count}}, false},
		{"in:x", nil, true},
		{"inout:x:4", nil, true},
		{"out:y:0", nil, true},
	}
	for _, tt := range tests {
		var c equiv.Contract
		err := parseArgs(tt.spec, &c)
		if (err != nil) != tt.err {
			t.Errorf("%s: err = %v", tt.spec, err)
			continue
		}
		if err == nil && !reflect.DeepEqual(c.Args, tt.want) {
			t.Errorf("%s: got %+v, want %+v", tt.spec, c.Args, tt.want)
		}
	}
}

func TestRun(t *testing.T) {
	if testing.Short() {
		t.Skip("solver test")
	}
	z3, err := exec.LookPath("z3")
	if err != nil {
		t.Skip("z3 not found")
	}
	ptx := filepath.Join("..", "..", "..", "..", "isa", "ptx", "ptxequiv", "testdata", "elementwise.ptx")
	if _, err := os.Stat(ptx); err != nil {
		t.Skip("fixture not found: ", err)
	}
	tests := []struct {
		name string
		args []string
		code int
		out  string
	}{
		{"proved", []string{"-ref-kernel", "vector_add", "-cand-kernel", "vector_add", "-ref-launch", "threads=32,elems_per_program=32", "-cand-launch", "threads=64,elems_per_program=64"}, 0, "verdict: proved"},
		{"refuted", []string{"-ref-kernel", "vector_add", "-cand-kernel", "vector_sub", "-ref-launch", "threads=32,elems_per_program=32", "-cand-launch", "threads=32,elems_per_program=32"}, 1, "verdict: refuted"},
		{"usage", []string{"-ref-kernel", "vector_add"}, 2, ""},
	}
	for _, tt := range tests {
		var stdout, stderr bytes.Buffer
		args := append([]string{"-z3", z3}, tt.args...)
		if tt.code != 2 {
			args = append(args, ptx, ptx)
		}
		if code := run(args, &stdout, &stderr); code != tt.code {
			t.Errorf("%s: exit %d, want %d\n%s%s", tt.name, code, tt.code, stdout.String(), stderr.String())
		}
		if !strings.Contains(stdout.String(), tt.out) {
			t.Errorf("%s: output lacks %q:\n%s", tt.name, tt.out, stdout.String())
		}
	}
}
