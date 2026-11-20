package cubin

import (
	"bytes"
	"encoding/hex"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	elfinspect "github.com/tmc/lib/nvidia/x/host/elf"
)

// corpus returns the cubins checked into the nvidia module, and those
// under $CUBIN_CORPUS when it is set, keyed by path. testdata/corpus.sh
// builds such a corpus from the tree's CUDA sources.
func corpus(t *testing.T) map[string][]byte {
	t.Helper()
	files := make(map[string][]byte)
	walk := func(root string, keep func(string) bool, decode func([]byte) ([]byte, error)) {
		err := filepath.WalkDir(root, func(path string, d fs.DirEntry, err error) error {
			if err != nil || d.IsDir() || !keep(path) {
				return err
			}
			raw, err := os.ReadFile(path)
			if err != nil {
				return err
			}
			data, err := decode(raw)
			if err != nil {
				t.Errorf("%s: %v", path, err)
				return nil
			}
			files[path] = data
			return nil
		})
		if err != nil {
			t.Fatal(err)
		}
	}
	walk("../../..", func(p string) bool { return strings.HasSuffix(p, ".cubin.hex") }, decodeHex)
	if dir := os.Getenv("CUBIN_CORPUS"); dir != "" {
		walk(dir, func(p string) bool {
			return strings.HasSuffix(p, ".cubin") || strings.HasSuffix(p, ".o") || strings.HasSuffix(p, ".fatbin")
		}, func(b []byte) ([]byte, error) { return b, nil })
	}
	// Fatbins contribute the cubins they hold.
	for path, data := range files {
		if !elfinspect.IsFatbin(data) {
			continue
		}
		delete(files, path)
		entries, err := elfinspect.UnwrapCubins(data)
		if err != nil {
			t.Errorf("%s: %v", path, err)
			continue
		}
		for i, e := range entries {
			files[path+"#"+fmt.Sprint(i)] = e.Data
		}
	}
	if len(files) == 0 {
		t.Fatal("no cubins found")
	}
	return files
}

func decodeHex(b []byte) ([]byte, error) {
	return hex.DecodeString(strings.Join(strings.Fields(string(b)), ""))
}

// TestRoundTrip checks that every cubin in the corpus is written back
// byte for byte.
func TestRoundTrip(t *testing.T) {
	n, padded, aliased := 0, 0, 0
	for path, data := range corpus(t) {
		f, err := Parse(data)
		if err != nil {
			t.Errorf("%s: Parse: %v", path, err)
			continue
		}
		out, err := f.Bytes()
		if err != nil {
			t.Errorf("%s: Bytes: %v", path, err)
			continue
		}
		if !bytes.Equal(out, data) {
			t.Errorf("%s: round trip differs: %s", path, firstDiff(out, data))
			continue
		}
		n++
		if f.shpad.n != 0 || f.phpad.n != 0 || slices.ContainsFunc(f.Sections, func(s *Section) bool { return s.pad.n != 0 }) {
			padded++
		}
		if slices.ContainsFunc(f.Sections, func(s *Section) bool { return s.alias != nil }) {
			aliased++
		}
	}
	// Padded files hold zero bytes the layout rules do not explain; the
	// writer keeps them. Aliased files have sections sharing bytes.
	t.Logf("%d cubins round-trip; %d keep recorded padding, %d share section bytes", n, padded, aliased)
}

func firstDiff(got, want []byte) string {
	for i := range min(len(got), len(want)) {
		if got[i] != want[i] {
			return fmt.Sprintf("first difference at offset %#x: got % x, want % x", i, got[i:min(i+8, len(got))], want[i:min(i+8, len(want))])
		}
	}
	return fmt.Sprintf("lengths %d and %d", len(got), len(want))
}
