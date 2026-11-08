package ncclinspector

import (
	"crypto/sha256"
	"encoding/hex"
	"os"
	"regexp"
	"testing"
)

// TestOTLPFixturePin checks that the OTLP fixtures are the bytes whose
// provenance testdata/README.md records.
func TestOTLPFixturePin(t *testing.T) {
	readme, err := os.ReadFile("testdata/README.md")
	if err != nil {
		t.Fatal(err)
	}
	m := regexp.MustCompile("(?m)^\t([0-9a-f]{64})  (otlp/[a-z]+\\.(?:json|headers))$").FindAllSubmatch(readme, -1)
	if len(m) != 4 {
		t.Fatalf("README pins %d OTLP fixtures, want 4", len(m))
	}
	for _, x := range m {
		b, err := os.ReadFile("testdata/" + string(x[2]))
		if err != nil {
			t.Fatal(err)
		}
		sum := sha256.Sum256(b)
		if got := hex.EncodeToString(sum[:]); got != string(x[1]) {
			t.Errorf("%s: SHA256 %s, README %s", x[2], got, x[1])
		}
	}
}
