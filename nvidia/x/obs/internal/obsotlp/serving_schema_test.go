package obsotlp

import (
	"fmt"
	"testing"

	"github.com/tmc/lib/nvidia/x/host/otlp"
)

func TestServingAttributeKeys(t *testing.T) {
	for _, k := range []string{"settings.generation", "settings.activation_generation", "settings.warm_duration_ms", "settings.scheduler_version", "settings.prefill_version", "settings.tracing_version", "graph.eager_fallback", "trace.selection_reason", "SampleRate"} {
		if !otlp.Valid(k) {
			t.Errorf("missing serving key %s", k)
		}
	}
}

func ExampleSGLangSchemaVersion() {
	fmt.Println(SGLangSchemaVersion)
	// Output: serving.v1
}

func TestSGLangUsesRegisteredVocabulary(t *testing.T) {
	for _, key := range SGLangAttributeKeys() {
		if !otlp.Valid(key) {
			t.Errorf("unregistered SGLang key %q", key)
		}
	}
	if _, err := InspectExport(sglangFixture()); err != nil {
		t.Fatal(err)
	}
	bad := sglangFixture()
	bad[1].SpanID = "8899aabbccddeeff0"
	if _, err := InspectExport(bad); err == nil {
		t.Fatal("InspectExport accepted 17-hex-char SpanID")
	}
}
