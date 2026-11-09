package cudaotlp

import (
	"fmt"
	"testing"
)

func TestServingAttributeKeys(t *testing.T) {
	keys := AttributeKeys()
	seen := map[string]bool{}
	for _, k := range keys {
		if k == "" || seen[k] {
			t.Fatalf("invalid or duplicate key %q", k)
		}
		seen[k] = true
	}
	for _, k := range []string{"settings.generation", "settings.activation_generation", "settings.warm_duration_ms", "settings.scheduler_version", "settings.prefill_version", "settings.tracing_version", "graph.eager_fallback", "trace.selection_reason", "SampleRate"} {
		if !seen[k] {
			t.Errorf("missing serving key %s", k)
		}
	}
	keys[0] = "mutated"
	if AttributeKeys()[0] == "mutated" {
		t.Fatal("registry is mutable")
	}
}

func ExampleAttributeKeys() {
	fmt.Println(AttributeKeys()[0])
	// Output: CUDARuntimeVersion
}

func ExampleSGLangSchemaVersion() {
	fmt.Println(SGLangSchemaVersion)
	// Output: serving.v1
}

func TestSGLangUsesRegisteredVocabulary(t *testing.T) {
	for _, key := range SGLangAttributeKeys() {
		if !ValidAttributeKey(key) {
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
