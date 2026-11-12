package cudainject_test

import (
	"regexp"
	"testing"

	assets "github.com/tmc/lib/nvidia/internal/cudainject"
)

// TestEmbeddedSourcesAreComplete checks that every file an embedded source
// includes by a quoted name is embedded too. A stub compiler cannot see a
// missing header, so without this the embedded build breaks only where a
// real compiler runs.
func TestEmbeddedSourcesAreComplete(t *testing.T) {
	entries, err := assets.Sources.ReadDir("native")
	if err != nil {
		t.Fatal(err)
	}
	have := map[string]bool{}
	for _, e := range entries {
		have[e.Name()] = true
	}
	if !have["cupti_agent.c"] {
		t.Fatal("cupti_agent.c is not embedded")
	}
	include := regexp.MustCompile(`(?m)^[ \t]*#[ \t]*include[ \t]*"([^"]+)"`)
	checked := 0
	for name := range have {
		data, err := assets.Sources.ReadFile("native/" + name)
		if err != nil {
			t.Fatal(err)
		}
		for _, m := range include.FindAllSubmatch(data, -1) {
			checked++
			if !have[string(m[1])] {
				t.Errorf("%s includes %q, which is not embedded", name, m[1])
			}
		}
	}
	if checked == 0 {
		t.Fatal("found no quoted include to check")
	}
}
