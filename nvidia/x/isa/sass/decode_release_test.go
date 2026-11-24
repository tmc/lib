package sass

import (
	"errors"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cuda"
)

func TestReleaseExcludesISATables(t *testing.T) {
	if !errors.Is(ErrNoISATables, cuda.ErrUnsupported) {
		t.Fatal("ErrNoISATables does not wrap cuda.ErrUnsupported")
	}

	if _, err := exec.LookPath("git"); err == nil {
		if topOut, gErr := exec.Command("git", "rev-parse", "--show-toplevel").Output(); gErr == nil {
			repoRoot := strings.TrimSpace(string(topOut))
			lsOut, lErr := exec.Command("git", "-C", repoRoot, "ls-files", "--", "*isa_sm*.gen.go").CombinedOutput()
			if lErr != nil {
				t.Fatalf("git ls-files *isa_sm*.gen.go: %v\n%s", lErr, lsOut)
			}
			if tracked := strings.TrimSpace(string(lsOut)); tracked != "" {
				t.Fatalf("git ls-files lists tracked ISA decoder tables:\n%s", tracked)
			}
			sassDir := filepath.Join(repoRoot, "nvidia", "x", "isa", "sass")
			if _, stErr := os.Stat(sassDir); stErr != nil {
				sassDir = filepath.Join(repoRoot, "x", "isa", "sass")
			}
			if st, stErr := os.Stat(sassDir); stErr == nil && st.IsDir() {
				for _, name := range []string{"isa_sm90.gen.go", "isa_sm100.gen.go", "isa_sm120.gen.go"} {
					if igErr := exec.Command("git", "-C", sassDir, "check-ignore", "-q", name).Run(); igErr != nil {
						t.Errorf("git check-ignore %s failed (%v); want ignored by .gitignore", name, igErr)
					}
				}
			}
		} else {
			t.Log("outside git worktree; skipping git ls-files check")
		}
	} else {
		t.Log("git unavailable; skipping git ls-files check")
	}

	var nop [16]byte
	if _, err := Decode("sm_80", nop); !errors.Is(err, cuda.ErrUnsupported) || errors.Is(err, ErrNoISATables) {
		t.Errorf("Decode(\"sm_80\") err = %v, want cuda.ErrUnsupported without ErrNoISATables", err)
	}

	_, inSourceDirErr := os.Stat("decode.go")
	inSourceDir := inSourceDirErr == nil

	for _, tc := range []struct {
		name    string
		genFile string
		tbl     *isaArchTable
		sms     []string
	}{
		{"SM90", "isa_sm90.gen.go", &isaTableSM90, []string{"sm_90", "sm_90a"}},
		{"SM100", "isa_sm100.gen.go", &isaTableSM100, []string{"sm_100", "sm_100a", "sm_103", "sm_103a"}},
		{"SM120", "isa_sm120.gen.go", &isaTableSM120, []string{"sm_120", "sm_121", "sm_121a"}},
	} {
		populated := tc.tbl.strBlob != "" || len(tc.tbl.dispatch) != 0 || len(tc.tbl.classes) != 0
		if inSourceDir {
			_, fileErr := os.Stat(tc.genFile)
			filePresent := fileErr == nil
			if filePresent && !populated {
				t.Errorf("%s local %s is present on disk, but table is unpopulated", tc.name, tc.genFile)
				continue
			}
			if !filePresent && populated {
				t.Errorf("%s table populated while %s is absent: strBlob=%d dispatch=%d classes=%d",
					tc.name, tc.genFile, len(tc.tbl.strBlob), len(tc.tbl.dispatch), len(tc.tbl.classes))
				continue
			}
		}
		if populated {
			t.Logf("local gitignored %s present; skipping absent-table Decode assertions for %s", tc.genFile, tc.name)
			continue
		}
		for _, sm := range tc.sms {
			_, err := Decode(sm, nop)
			if !errors.Is(err, ErrNoISATables) {
				t.Errorf("Decode(%q) err = %v, want wrapping ErrNoISATables", sm, err)
			}
			if !errors.Is(err, cuda.ErrUnsupported) {
				t.Errorf("Decode(%q) err = %v, want wrapping cuda.ErrUnsupported", sm, err)
			}
		}
	}

	if len(isaTableSM120.dispatch) == 0 && inSourceDir {
		cb := mustReadCubinHex(t, "testdata/roundtrip/sm121a-roundtrip.cubin.hex")
		if _, err := DecodeCUBIN(cb); !errors.Is(err, ErrNoISATables) || !errors.Is(err, cuda.ErrUnsupported) {
			t.Fatalf("DecodeCUBIN err = %v, want wrapping ErrNoISATables and cuda.ErrUnsupported", err)
		}
		if _, err := Native.DisassembleCUBIN(cb); !errors.Is(err, ErrNoISATables) {
			t.Fatalf("Native.DisassembleCUBIN err = %v, want wrapping ErrNoISATables", err)
		}
	}
}
