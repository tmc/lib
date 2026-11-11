package cudamega_test

import (
	"crypto/sha256"
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"testing"
)

// The artifacts under testdata/golden are compiled from the committed .cu by a
// toolchain that is not present on most machines that run these tests. Every
// PTX and SASS assertion in artifact_test.go therefore reads bytes nobody in
// the test run produced, and until this file existed nothing checked that
// those bytes came from the source sitting beside them. Regenerating a .cu and
// forgetting the rebuild left the old artifacts standing as evidence about
// source that is no longer in the tree, and the suite said ok.
//
// PROVENANCE closes that by recording the content hash of every file in the
// directory. The record is deliberately NOT written by -update-golden, which
// is the command that rewrites the .cu: if one command both changed the source
// and re-blessed the artifacts, the gate would have no mechanism behind it. It
// takes its own flag, so recording is a separate act from regenerating.
//
// Content hashes only. A modification time is not a mechanism: a checkout sets
// mtimes to whatever it likes, and a stale artifact checked out after its
// source looks newer than the source it does not match.
var updateProvenance = flag.Bool("update-provenance", false,
	"rewrite testdata/golden/PROVENANCE from the files on disk, after rebuilding the artifacts on the authorized host")

const provenanceFile = "testdata/golden/PROVENANCE"

const provenanceHeader = `# Content hashes of every file under testdata/golden.
#
# Written by:  go test ./x/cudamega/ -run TestArtifactsWereBuiltFromTheCommittedSource -update-provenance
# Checked by:  TestArtifactsWereBuiltFromTheCommittedSource
#
# The .ptx and .sass here are compiled from the .cu by a toolchain that is not
# present on most machines that run these tests, so the tests that assert on
# them are reading bytes the run did not produce. These hashes are what ties
# those bytes to the source beside them.
#
# Regenerating a .cu with -update-golden does NOT update this file. That is the
# point: after changing a .cu you must rebuild its artifacts on the authorized
# host (see README.md) and only then record the result here.
#
# sha256  filename
`

// isSource reports whether name is a source in testdata/golden.
func isSource(name string) bool { return strings.HasSuffix(name, ".cu") }

// isArtifact reports whether name is built from a source in testdata/golden.
func isArtifact(name string) bool {
	return strings.HasSuffix(name, ".ptx") || strings.HasSuffix(name, ".sass")
}

// fileSHA256 returns the hex content hash of one file.
func fileSHA256(t *testing.T, path string) string {
	t.Helper()
	b, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("reading %s: %v", path, err)
	}
	return fmt.Sprintf("%x", sha256.Sum256(b))
}

// goldenDirFiles returns the source and artifact file names in the golden
// directory, from the directory itself.
//
// The listing is the denominator deliberately. A list written in the test
// would be a second place to forget a fixture, and a fixture missing from it
// would be a fixture this gate silently did not cover.
func goldenDirFiles(t *testing.T) (sources, artifacts []string) {
	t.Helper()
	entries, err := os.ReadDir("testdata/golden")
	if err != nil {
		t.Fatalf("reading testdata/golden: %v", err)
	}
	for _, e := range entries {
		if e.IsDir() {
			continue
		}
		switch n := e.Name(); {
		case isSource(n):
			sources = append(sources, n)
		case isArtifact(n):
			artifacts = append(artifacts, n)
		}
	}
	sort.Strings(sources)
	sort.Strings(artifacts)
	return sources, artifacts
}

// builtFrom returns the name of the .cu an artifact was compiled from.
// "device-2cta.sm_80.ptx" and "device-2cta.sm_121a.sass" both come from
// "device-2cta.cu".
func builtFrom(artifact string) string {
	base := artifact
	if i := strings.Index(base, "."); i >= 0 {
		base = base[:i]
	}
	return base + ".cu"
}

// readProvenance parses the committed record into name -> hash.
func readProvenance(t *testing.T) map[string]string {
	t.Helper()
	b, err := os.ReadFile(provenanceFile)
	if err != nil {
		t.Fatalf("reading %s: %v\nthe artifacts under testdata/golden are not anchored to any source; rebuild them on the authorized host and run with -update-provenance", provenanceFile, err)
	}
	rec := map[string]string{}
	for i, line := range strings.Split(string(b), "\n") {
		line = strings.TrimSpace(line)
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		f := strings.Fields(line)
		if len(f) != 2 {
			t.Fatalf("%s:%d: want %q, got %q", provenanceFile, i+1, "<sha256> <filename>", line)
		}
		if _, dup := rec[f[1]]; dup {
			t.Fatalf("%s:%d: %s is recorded twice", provenanceFile, i+1, f[1])
		}
		rec[f[1]] = f[0]
	}
	return rec
}

// TestArtifactsWereBuiltFromTheCommittedSource refuses when a committed .ptx
// or .sass was compiled from a .cu that is no longer the .cu beside it.
//
// This is the mechanism behind every other assertion about those files.
// TestGoldenSourceMatchesGenerator already holds the .cu to what the generator
// emits; nothing held the artifacts to the .cu, so the chain from the Go
// source to the SASS had a missing link in the middle, and a regeneration that
// skipped the rebuild broke it silently.
func TestArtifactsWereBuiltFromTheCommittedSource(t *testing.T) {
	sources, artifacts := goldenDirFiles(t)
	if *updateProvenance {
		writeProvenance(t, append(append([]string{}, sources...), artifacts...))
		return
	}
	if len(sources) == 0 || len(artifacts) == 0 {
		t.Fatalf("testdata/golden holds %d sources and %d artifacts; this gate would pass over an empty directory", len(sources), len(artifacts))
	}
	rec := readProvenance(t)

	// Which .cu files have changed since their artifacts were recorded. The
	// artifacts of a changed source are reported with it rather than
	// separately: their hashes will differ too, and "the PTX changed" is the
	// wrong description of a source that moved underneath it.
	byArtifact := map[string][]string{}
	for _, a := range artifacts {
		byArtifact[builtFrom(a)] = append(byArtifact[builtFrom(a)], a)
	}
	stale := map[string]bool{}
	for _, s := range sources {
		want, ok := rec[s]
		if !ok {
			t.Errorf("%s is in testdata/golden but not in %s; its artifacts are anchored to nothing", s, provenanceFile)
			continue
		}
		if got := fileSHA256(t, filepath.Join("testdata", "golden", s)); got != want {
			stale[s] = true
			t.Errorf("%s has changed since its artifacts were built.\n"+
				"  recorded %s\n  on disk  %s\n"+
				"The committed %s were compiled from a different source, so every assertion about them is evidence about source that is not in this tree.\n"+
				"Rebuild them on the authorized host (see testdata/golden/README.md), then record the result with -update-provenance.",
				s, want, got, strings.Join(byArtifact[s], ", "))
		}
	}
	for _, a := range artifacts {
		want, ok := rec[a]
		if !ok {
			t.Errorf("%s is in testdata/golden but not in %s", a, provenanceFile)
			continue
		}
		if stale[builtFrom(a)] {
			continue // already reported against its source
		}
		if got := fileSHA256(t, filepath.Join("testdata", "golden", a)); got != want {
			t.Errorf("%s differs from the artifact recorded for the current %s.\n"+
				"  recorded %s\n  on disk  %s\n"+
				"It was edited or rebuilt without being recorded. Record it with -update-provenance.",
				a, builtFrom(a), want, got)
		}
	}
	for name := range rec {
		if _, err := os.Stat(filepath.Join("testdata", "golden", name)); err != nil {
			t.Errorf("%s records %s, which is not in testdata/golden", provenanceFile, name)
		}
	}
}

// TestEveryFixtureHasEveryTargetsArtifacts takes its denominator from the
// directory rather than from a list here, so a fixture added without its
// artifacts fails instead of being covered by nothing.
//
// The target set is the union of the targets that appear on any fixture, which
// makes the assertion "every fixture is built for whatever this directory
// builds for" rather than a second copy of ptxTargets that could drift from
// the first.
func TestEveryFixtureHasEveryTargetsArtifacts(t *testing.T) {
	sources, artifacts := goldenDirFiles(t)
	if len(sources) == 0 {
		t.Fatal("testdata/golden holds no .cu; this gate would pass over an empty directory")
	}
	ptxTargetsSeen := map[string]bool{}
	sassTargetsSeen := map[string]bool{}
	have := map[string]bool{}
	for _, a := range artifacts {
		have[a] = true
		rest := strings.TrimPrefix(a, strings.TrimSuffix(builtFrom(a), ".cu")+".")
		switch {
		case strings.HasSuffix(rest, ".ptx"):
			ptxTargetsSeen[strings.TrimSuffix(rest, ".ptx")] = true
		case strings.HasSuffix(rest, ".sass"):
			sassTargetsSeen[strings.TrimSuffix(rest, ".sass")] = true
		}
	}
	if len(ptxTargetsSeen) == 0 || len(sassTargetsSeen) == 0 {
		t.Fatalf("testdata/golden has %d PTX targets and %d SASS targets; the loop below would assert nothing", len(ptxTargetsSeen), len(sassTargetsSeen))
	}
	for _, s := range sources {
		base := strings.TrimSuffix(s, ".cu")
		for target := range ptxTargetsSeen {
			if name := base + "." + target + ".ptx"; !have[name] {
				t.Errorf("%s is missing: other fixtures in testdata/golden are built for %s", name, target)
			}
		}
		for target := range sassTargetsSeen {
			if name := base + "." + target + ".sass"; !have[name] {
				t.Errorf("%s is missing: other fixtures in testdata/golden are disassembled for %s", name, target)
			}
		}
	}
}

// writeProvenance rewrites the record from the files on disk.
func writeProvenance(t *testing.T, names []string) {
	t.Helper()
	sort.Strings(names)
	var b strings.Builder
	b.WriteString(provenanceHeader)
	for _, n := range names {
		fmt.Fprintf(&b, "%s  %s\n", fileSHA256(t, filepath.Join("testdata", "golden", n)), n)
	}
	if err := os.WriteFile(provenanceFile, []byte(b.String()), 0o644); err != nil {
		t.Fatalf("writing %s: %v", provenanceFile, err)
	}
	t.Logf("recorded %d files in %s", len(names), provenanceFile)
}
