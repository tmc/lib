package paritydriver

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"os"
	"regexp"
	"strings"
	"testing"
)

func TestVersionMatchesDriver(t *testing.T) {
	want := `DRIVER_VERSION = "` + Version + `"`
	if !bytes.Contains(source, []byte(want)) {
		t.Fatalf("driver.py does not contain %s", want)
	}
}

func TestDigest(t *testing.T) {
	data, err := os.ReadFile("driver.py")
	if err != nil {
		t.Fatal(err)
	}
	sum := sha256.Sum256(data)
	if got, want := Digest(), "sha256:"+hex.EncodeToString(sum[:]); got != want {
		t.Fatalf("Digest() = %s, want %s", got, want)
	}
}

// The driver may import only the standard library, torch and numpy.
func TestDriverImports(t *testing.T) {
	allowed := map[string]bool{
		"argparse": true, "hashlib": true, "importlib": true, "inspect": true,
		"json": true, "os": true, "platform": true, "sys": true, "traceback": true,
		"torch": true, "numpy": true,
	}
	re := regexp.MustCompile(`(?m)^\s*(?:import|from)\s+([A-Za-z_][\w.]*)`)
	for _, m := range re.FindAllSubmatch(source, -1) {
		mod := strings.SplitN(string(m[1]), ".", 2)[0]
		if !allowed[mod] {
			t.Errorf("driver.py imports %s", m[1])
		}
	}
}

func TestInstall(t *testing.T) {
	dir := t.TempDir()
	path, cleanup, err := Install(dir)
	if err != nil {
		t.Fatal(err)
	}
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(data, source) {
		t.Fatal("installed driver differs from embedded bytes")
	}
	cleanup()
	if _, err := os.Stat(path); !os.IsNotExist(err) {
		t.Fatalf("after cleanup, stat %s: %v", path, err)
	}
}
