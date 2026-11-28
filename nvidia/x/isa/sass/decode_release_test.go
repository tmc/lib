package sass

import (
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cuda"
)

// TestReleaseExcludesISATables checks that the decoder tables stay out of
// public trees and that a tree without them reports ErrNoISATables. The
// private trunk tracks isa_sm*.gen.go; public branches and release module
// archives must not. The module archive itself is audited by
// TestReleaseReadinessAndProxyConsumer in x/cmd/cudabin.
func TestReleaseExcludesISATables(t *testing.T) {
	if !errors.Is(ErrNoISATables, cuda.ErrUnsupported) {
		t.Fatal("ErrNoISATables does not wrap cuda.ErrUnsupported")
	}

	checkPublicRefsExcludeISATables(t)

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
			t.Logf("%s present; absent-table Decode assertions apply only to release archives", tc.genFile)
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

// publicRemoteRE matches the URL of the public lib repository on GitHub
// (https, ssh or scp form), not a mirror whose path merely ends in
// github.com/tmc/lib. Its remote-tracking refs are the public tree as last
// fetched.
var publicRemoteRE = regexp.MustCompile(`^(?:https?://|ssh://)?(?:[^@/]+@)?github\.com[:/]tmc/lib(?:\.git)?/?$`)

// checkPublicRefsExcludeISATables fails if any fetched branch of the public
// remote contains an isa_sm*.gen.go file.
func checkPublicRefsExcludeISATables(t *testing.T) {
	t.Helper()
	if _, err := exec.LookPath("git"); err != nil {
		t.Log("git unavailable; not checking public refs")
		return
	}
	if err := exec.Command("git", "rev-parse", "--git-dir").Run(); err != nil {
		t.Log("not in a git repository; not checking public refs")
		return
	}
	refs, found, err := publicISATables(".")
	if err != nil {
		t.Fatal(err)
	}
	for _, f := range found {
		t.Errorf("public ref contains ISA decoder table: %s", f)
	}
	t.Logf("checked %d public refs for ISA decoder tables", refs)
}

// publicISATables lists the isa_sm*.gen.go files on the remote-tracking
// refs of every remote of the git repository at dir whose URL is the public
// lib repository. It returns the number of refs checked and each file found
// as "ref:path".
func publicISATables(dir string) (refs int, found []string, err error) {
	git := func(args ...string) (string, error) {
		out, err := exec.Command("git", append([]string{"-C", dir}, args...)...).Output()
		if err != nil {
			return "", fmt.Errorf("git %s: %w", strings.Join(args, " "), err)
		}
		return string(out), nil
	}
	urls, err := git("config", "--get-regexp", `^remote\..*\.url$`)
	if err != nil {
		// git config exits 1 when no remote is configured.
		return 0, nil, nil
	}
	for _, line := range strings.Split(strings.TrimSpace(urls), "\n") {
		key, url, ok := strings.Cut(line, " ")
		if !ok || !publicRemoteRE.MatchString(url) {
			continue
		}
		remote := strings.TrimSuffix(strings.TrimPrefix(key, "remote."), ".url")
		refList, err := git("for-each-ref", "--format=%(refname)", "refs/remotes/"+remote+"/")
		if err != nil {
			return refs, found, err
		}
		for _, ref := range strings.Fields(refList) {
			if strings.HasSuffix(ref, "/HEAD") {
				continue
			}
			names, err := git("ls-tree", "-r", "--name-only", ref)
			if err != nil {
				return refs, found, err
			}
			refs++
			for _, name := range strings.Fields(names) {
				if isISATableFile(name) {
					found = append(found, ref+":"+name)
				}
			}
		}
	}
	return refs, found, nil
}

// isISATableFile reports whether name is a generated decoder table file
// (isa_sm*.gen.go).
func isISATableFile(name string) bool {
	base := filepath.Base(name)
	return strings.HasPrefix(base, "isa_sm") && strings.HasSuffix(base, ".gen.go")
}

// TestPublicISATablesPlanted plants a decoder table on public, private and
// mirror remote-tracking refs of a scratch repository: only the public one
// is reported.
func TestPublicISATablesPlanted(t *testing.T) {
	if _, err := exec.LookPath("git"); err != nil {
		t.Skip("git unavailable")
	}
	dir := t.TempDir()
	git := func(stdin string, args ...string) string {
		t.Helper()
		cmd := exec.Command("git", append([]string{"-C", dir}, args...)...)
		cmd.Stdin = strings.NewReader(stdin)
		out, err := cmd.Output()
		if err != nil {
			t.Fatalf("git %s: %v", strings.Join(args, " "), err)
		}
		return strings.TrimSpace(string(out))
	}
	git("", "init", "-q")
	blob := git("package sass\n", "hash-object", "-w", "--stdin")
	// Refs point at trees, so no commit (and no signature) is needed.
	withTable := git("100644 blob "+blob+"\tisa_sm120.gen.go\n100644 blob "+blob+"\tdecode.go\n", "mktree")
	without := git("100644 blob "+blob+"\tdecode.go\n", "mktree")
	git("", "remote", "add", "origin", "https://github.com/tmc/lib.git")
	git("", "remote", "add", "private", "https://github.com/tmc/libprivate.git")
	git("", "remote", "add", "mirror", "ssh://dgx/home/tmc/go/src/github.com/tmc/lib")
	git("", "update-ref", "refs/remotes/origin/clean", without)
	git("", "update-ref", "refs/remotes/private/main", withTable)
	git("", "update-ref", "refs/remotes/mirror/main", withTable)

	refs, found, err := publicISATables(dir)
	if err != nil {
		t.Fatal(err)
	}
	if refs != 1 || len(found) != 0 {
		t.Fatalf("clean public ref: refs=%d found=%q, want 1 ref and no tables", refs, found)
	}

	git("", "update-ref", "refs/remotes/origin/leak", withTable)
	refs, found, err = publicISATables(dir)
	if err != nil {
		t.Fatal(err)
	}
	if want := []string{"refs/remotes/origin/leak:isa_sm120.gen.go"}; refs != 2 || len(found) != 1 || found[0] != want[0] {
		t.Fatalf("planted public ref: refs=%d found=%q, want 2 refs and %q", refs, found, want)
	}
}
