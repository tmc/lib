package weightdist

import (
	"bytes"
	"strings"
	"testing"
)

func baseIdentity() SourceIdentity {
	return SourceIdentity{
		MXVersion:            "0.8.0",
		SourceType:           SourceWeights,
		ModelName:            "deepseek-ai/DeepSeek-V3",
		BackendFramework:     FrameworkVLLM,
		TensorParallelSize:   8,
		PipelineParallelSize: 1,
		ExpertParallelSize:   0,
		DType:                "bfloat16",
	}
}

func TestComputeSourceIDVectors(t *testing.T) {
	withRev := baseIdentity()
	withRev.Revision = "abc123def4567890"

	withCaseCollision := baseIdentity()
	withCaseCollision.ExtraParameters = map[string]string{
		"Foo": "a",
		"foo": "b",
	}

	withUnicode := baseIdentity()
	withUnicode.ModelName = "模型/Café"
	withUnicode.ExtraParameters = map[string]string{
		"标签": "Crème 𐐀",
	}
	withUnicode.CompileConfigDigest = "编译-Ä"

	tests := []struct {
		name string
		id   SourceIdentity
		want string
	}{
		{
			name: "base_identity",
			id:   baseIdentity(),
			want: "e0d1bc7459cb4cde",
		},
		{
			name: "with_revision",
			id:   withRev,
			want: "96db7e109daf9e53",
		},
		{
			name: "case_colliding_extra_parameters",
			id:   withCaseCollision,
			want: "f4eeab03e859b088",
		},
		{
			name: "unicode_fields",
			id:   withUnicode,
			want: "5c25d40f31327f9e",
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got, err := ComputeSourceID(tc.id)
			if err != nil {
				t.Fatalf("ComputeSourceID(%s): %v", tc.name, err)
			}
			if got != tc.want {
				canon, _ := CanonicalJSON(tc.id)
				t.Fatalf("ComputeSourceID(%s) = %q, want %q (canonical=%s)", tc.name, got, tc.want, string(canon))
			}
		})
	}
}

func TestCanonicalJSONNoHTMLEscape(t *testing.T) {
	id := baseIdentity()
	id.ModelName = "org/model<v1>&tag>0"
	canon, err := CanonicalJSON(id)
	if err != nil {
		t.Fatalf("CanonicalJSON: %v", err)
	}
	if bytes.Contains(canon, []byte(`\u003c`)) || bytes.Contains(canon, []byte(`\u003e`)) || bytes.Contains(canon, []byte(`\u0026`)) {
		t.Fatalf("CanonicalJSON escaped HTML characters: %s", string(canon))
	}
	if !bytes.Contains(canon, []byte(`"model_name":"org/model<v1>&tag>0"`)) {
		t.Fatalf("CanonicalJSON missing raw HTML chars: %s", string(canon))
	}
}

func TestCanonicalJSONOptionalFieldsAndCaseInsensitivity(t *testing.T) {
	baseCanon, err := CanonicalJSON(baseIdentity())
	if err != nil {
		t.Fatalf("CanonicalJSON(base): %v", err)
	}
	for _, optKey := range []string{
		"backend_framework_version",
		"torch_version",
		"cuda_version",
		"triton_version",
		"gpu_arch",
		"compile_config_digest",
	} {
		if bytes.Contains(baseCanon, []byte(optKey)) {
			t.Errorf("empty optional field %q must be omitted from canonical JSON: %s", optKey, string(baseCanon))
		}
	}

	upper := baseIdentity()
	upper.ModelName = "DEEPSEEK-AI/DEEPSEEK-V3"
	upper.DType = "BFLOAT16"
	upper.GPUArch = "SM90"

	lower := baseIdentity()
	lower.GPUArch = "sm90"

	idUpper, err := ComputeSourceID(upper)
	if err != nil {
		t.Fatalf("ComputeSourceID(upper): %v", err)
	}
	idLower, err := ComputeSourceID(lower)
	if err != nil {
		t.Fatalf("ComputeSourceID(lower): %v", err)
	}
	if idUpper != idLower {
		t.Fatalf("case-insensitive mismatch: upper=%q lower=%q", idUpper, idLower)
	}

	baseID, err := ComputeSourceID(baseIdentity())
	if err != nil {
		t.Fatalf("ComputeSourceID(base): %v", err)
	}
	if idLower == baseID {
		t.Fatalf("setting gpu_arch must change mx_source_id, both got %q", idLower)
	}
}

func TestValidateIdentity(t *testing.T) {
	if err := ValidateIdentity(baseIdentity()); err != nil {
		t.Fatalf("ValidateIdentity(valid) = %v, want nil", err)
	}
	empty := baseIdentity()
	empty.ModelName = ""
	if err := ValidateIdentity(empty); err == nil {
		t.Fatal("ValidateIdentity(empty model_name) = nil, want error")
	}
}

func TestValidateWorkerID(t *testing.T) {
	valid := []string{
		"3f2504e0-4f89-41d3-9a0c-0305e82c3301",
		"worker-0",
		"rank0.replica1",
		"0",
		"a.b",
		"a-b.c-d",
		strings.Repeat("a", 63),
	}
	for _, id := range valid {
		if err := ValidateWorkerID(id); err != nil {
			t.Errorf("ValidateWorkerID(%q) = %v, want nil", id, err)
		}
	}

	invalid := []string{
		"",
		strings.Repeat("a", 64),
		"Worker-0",
		"ABC",
		"-abc",
		"abc-",
		".abc",
		"abc.",
		"-",
		"a..b",
		"a.-b",
		"a-.b",
		"a.b-.c",
		"a/../b",
		"a/b",
		"a b",
		"a\nb",
		"a:b",
		"a=b",
		"a,b",
		"a%2Fb",
		`a"b`,
		"a$b",
		"wörker",
		"worker\u200b0",
	}
	for _, id := range invalid {
		if err := ValidateWorkerID(id); err == nil {
			t.Errorf("ValidateWorkerID(%q) = nil, want error", id)
		}
	}
}
