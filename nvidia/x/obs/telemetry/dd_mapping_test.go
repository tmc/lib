package telemetry

import (
	"fmt"
	"slices"
	"strings"
	"testing"
)

func TestDDMetricMappings(t *testing.T) {
	seen := map[string]bool{}
	for _, m := range DDMetricMappings {
		if seen[m.Datadog] || !strings.HasPrefix(m.Datadog, "gpu.") || !strings.HasPrefix(m.OTLP, "hw.") {
			t.Fatalf("invalid mapping %+v", m)
		}
		if !slices.Contains([]string{"%", "1", "By", "By/s", "Cel", "J", "MHz", "W", "{error}"}, m.Unit) || m.Type != "gauge" && m.Type != "sum" && m.Type != "updownsum" {
			t.Fatalf("invalid unit/type %+v", m)
		}
		seen[m.Datadog] = true
	}
}

func ExampleFormatDDMappingMarkdown() {
	var b strings.Builder
	if err := FormatDDMappingMarkdown(&b); err != nil {
		panic(err)
	}
	header, _, _ := strings.Cut(b.String(), "\n")
	fmt.Println(header)
	// Output: | Datadog | OTLP | Unit | Type | Conversion |
}
