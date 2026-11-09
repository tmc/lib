package cudaptx

import (
	"strings"
	"testing"
)

func TestAuditSyntaxCoverage(t *testing.T) {
	for name := range instructionKeywords {
		if _, ok := instructionQualifiers[name]; !ok {
			t.Errorf("instruction %s lacks audit syntax", name)
		}
	}
	for name, qualifiers := range instructionQualifiers {
		for _, placeholder := range []string{".type", ".ss", ".scope", ".level::cache_hint", ".collector::buffer::op", ".collector::buffer_a::op"} {
			if strings.Contains(qualifiers, " "+placeholder+" ") {
				t.Errorf("%s admits placeholder %s", name, placeholder)
			}
		}
	}
}
