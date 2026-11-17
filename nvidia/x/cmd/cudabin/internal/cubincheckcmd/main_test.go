package cubincheckcmd

import (
	"bytes"
	"encoding/hex"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// cubinDir writes the named elfinspect cuobjdump fixtures, and any extra
// files, into a new directory as *.cubin files.
func cubinDir(t *testing.T, fixtures []string, extra map[string]string) string {
	t.Helper()
	dir := t.TempDir()
	for _, name := range fixtures {
		raw, err := os.ReadFile(filepath.Join("../../../../host/elf/testdata/cuobjdump", name+".cubin.hex"))
		if err != nil {
			t.Fatal(err)
		}
		b, err := hex.DecodeString(strings.TrimSpace(string(raw)))
		if err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(dir, name+".cubin"), b, 0o644); err != nil {
			t.Fatal(err)
		}
	}
	for name, data := range extra {
		if from, ok := strings.CutPrefix(data, "nokernels:"); ok {
			// The fixture with its .text sections renamed, so that it
			// holds no kernels.
			b, err := os.ReadFile(filepath.Join(dir, from))
			if err != nil {
				t.Fatal(err)
			}
			data = string(bytes.ReplaceAll(b, []byte(".text."), []byte(".txet.")))
		}
		if err := os.WriteFile(filepath.Join(dir, name), []byte(data), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	return dir
}

func TestRun(t *testing.T) {
	sm121 := []string{"kernels_sm121a", "reqntid_sm121a"}
	tests := []struct {
		name     string
		fixtures []string
		extra    map[string]string
		args     []string // the directory is appended, unless args is nil
		code     int
		stdout   []string // matched with runs of spaces collapsed
		stderr   string
	}{
		{"match", sm121, nil, []string{"-sm", "121"}, 0, []string{"reqntid_sm121a.cubin sm_121 fixed 128,2,1 8", "kernels_sm121a.cubin sm_121 shared_k - 10 5024"}, ""},
		{"no sm", []string{"kernels_sm90a"}, nil, []string{}, 0, []string{"sm_90 bounded"}, ""},
		{"mismatch", []string{"kernels_sm90a", "reqntid_sm121a"}, nil, []string{"-sm", "121"}, 1, []string{"kernels_sm90a.cubin sm_90 FAIL: built for sm_90, want sm_121"}, ""},
		{"not elf", nil, map[string]string{"junk.cubin": "not an elf image at all, padded past the header....."}, []string{}, 1, []string{"FAIL: elfinspect: not a little-endian CUDA ELF image"}, ""},
		{"no kernels", []string{"reqntid_sm90a"}, map[string]string{"empty.cubin": "nokernels:reqntid_sm90a.cubin"}, []string{}, 1, []string{"empty.cubin sm_90 FAIL: no kernels"}, ""},
		{"empty dir", nil, nil, []string{}, 2, nil, "no *.cubin files"},
		{"no args", nil, nil, nil, 2, nil, "usage: cubincheck"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			args := tt.args
			if args != nil {
				args = append(args, cubinDir(t, tt.fixtures, tt.extra))
			}
			var stdout, stderr bytes.Buffer
			if code := run(args, &stdout, &stderr); code != tt.code {
				t.Errorf("exit %d, want %d\nstdout:\n%s\nstderr:\n%s", code, tt.code, &stdout, &stderr)
			}
			out := strings.Join(strings.Fields(stdout.String()), " ") // tabwriter widths vary
			for _, s := range tt.stdout {
				if !strings.Contains(out, s) {
					t.Errorf("stdout lacks %q:\n%s", s, &stdout)
				}
			}
			if !strings.Contains(stderr.String(), tt.stderr) {
				t.Errorf("stderr lacks %q:\n%s", tt.stderr, &stderr)
			}
		})
	}
}

func TestRunJSON(t *testing.T) {
	var stdout, stderr bytes.Buffer
	if code := run([]string{"-json", "-sm", "90", cubinDir(t, []string{"reqntid_sm90a"}, nil)}, &stdout, &stderr); code != 0 {
		t.Fatalf("exit %d: %s", code, &stderr)
	}
	var got []cubin
	if err := json.Unmarshal(stdout.Bytes(), &got); err != nil {
		t.Fatal(err)
	}
	if len(got) != 1 || got[0].SM != 90 || got[0].Error != "" || len(got[0].Kernels) != 1 {
		t.Fatalf("report = %+v", got)
	}
	if k := got[0].Kernels[0]; k.Name != "fixed" || k.ReqNTID != [3]int{128, 2, 1} || k.ParamBytes != 12 {
		t.Errorf("kernel = %+v", k)
	}
}
