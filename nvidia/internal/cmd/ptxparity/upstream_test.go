package main

import (
	"bytes"
	"context"
	"crypto/sha256"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"
)

// TestUpstreamPairs runs pairs on upstream bug and fix builds. The PTX
// is not in the repository; testdata/upstream/builds.tsv records each
// side's commit, compiler and checksum, and the scripts beside it rebuild
// the files. Set PTXPARITY_UPSTREAM to the PTX root (the ptx directory
// under the scripts' work root U) to run it. With the variable set, a missing file
// or a checksum mismatch fails the test; it never skips.
//
// testdata/upstream/want.tsv holds each row's outcome and same_ptx value.
func TestUpstreamPairs(t *testing.T) {
	root := os.Getenv("PTXPARITY_UPSTREAM")
	if root == "" {
		t.Skip("PTXPARITY_UPSTREAM not set: set it to the upstream PTX root to run this test")
	}
	const dir = "testdata/upstream"
	rows, err := readManifest(filepath.Join(dir, "pairs.tsv"))
	if err != nil {
		t.Fatal(err)
	}
	builds, err := readTSV(filepath.Join(dir, "builds.tsv"), 9)
	if err != nil {
		t.Fatal(err)
	}
	sums := make(map[string]string) // glob -> sha256 of its listing
	for _, b := range builds {
		sums[b[6]] = strings.TrimSpace(b[8])
	}
	for _, r := range rows {
		for _, glob := range []string{r.Bug, r.Fix} {
			if glob == noFixColumn {
				continue
			}
			want, ok := sums[glob]
			if !ok {
				t.Fatalf("row %s: %s not in builds.tsv", r.Row, glob)
			}
			got, err := listingSum(root, glob)
			if err != nil {
				t.Fatalf("row %s: %v", r.Row, err)
			}
			if got != want {
				t.Fatalf("row %s: %s: sha256 %s, builds.tsv has %s", r.Row, glob, got, want)
			}
		}
	}
	wantRows, err := readTSV(filepath.Join(dir, "want.tsv"), 3)
	if err != nil {
		t.Fatal(err)
	}
	want := make(map[string][2]string)
	for _, w := range wantRows {
		want[w[0]] = [2]string{w[1], strings.TrimSpace(w[2])}
	}

	exe, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	out := filepath.Join(t.TempDir(), "out.tsv")
	ctx, cancel := context.WithTimeout(context.Background(), time.Hour)
	defer cancel()
	cmd := exec.CommandContext(ctx, exe, "pairs", "-manifest", filepath.Join(dir, "pairs.tsv"),
		"-root", root, "-o", out, "-timeout", "300s", "-j", "6")
	cmd.Env = append(os.Environ(), "PTXPARITY_TEST_MAIN=1")
	var stderr bytes.Buffer
	cmd.Stderr = &stderr
	if err := cmd.Run(); err != nil {
		t.Fatalf("pairs: %v\n%s", err, stderr.String())
	}
	got, err := readTSV(out, 17)
	if err != nil {
		t.Fatal(err)
	}
	seen := 0
	for _, g := range got {
		row, outcome, same := g[0], g[1], g[15]
		w, ok := want[row]
		if !ok {
			t.Errorf("row %s: not in want.tsv", row)
			continue
		}
		seen++
		if outcome != w[0] || same != w[1] {
			t.Errorf("row %s: outcome %s, same_ptx %s; want %s, %s (%s)", row, outcome, same, w[0], w[1], g[16])
		}
	}
	if seen != len(want) || seen != len(rows) {
		t.Errorf("checked %d rows; want.tsv has %d, pairs.tsv %d", seen, len(want), len(rows))
	}
	t.Logf("checked %d rows", seen)
}

// listingSum returns the sha256 of the sha256sum listing of the files
// glob names under root, sorted by path, as gen-builds.sh writes it.
func listingSum(root, glob string) (string, error) {
	files, err := filepath.Glob(filepath.Join(root, glob))
	if err != nil {
		return "", err
	}
	if len(files) == 0 {
		return "", fmt.Errorf("%s: no file under %s", glob, root)
	}
	slices.Sort(files)
	var b bytes.Buffer
	for _, f := range files {
		data, err := os.ReadFile(f)
		if err != nil {
			return "", err
		}
		rel, err := filepath.Rel(root, f)
		if err != nil {
			return "", err
		}
		fmt.Fprintf(&b, "%x  %s\n", sha256.Sum256(data), rel)
	}
	return fmt.Sprintf("%x", sha256.Sum256(b.Bytes())), nil
}
