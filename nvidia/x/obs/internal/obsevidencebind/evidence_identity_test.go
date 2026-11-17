package obsevidencebind_test

import (
	"encoding/json"
	"fmt"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda/kernel"
	"github.com/tmc/lib/nvidia/x/obs/internal/obsevidencebind"
)

func evidenceArtifact(t *testing.T) *kernel.Artifact {
	t.Helper()
	schema, err := kernel.NewSchema()
	if err != nil {
		t.Fatal(err)
	}
	a, err := kernel.NewArtifact(kernel.KindPTX, []byte(".version 8.0\n.target sm_70\n.address_size 64\n.entry kernel() { ret; }"), "kernel", schema, "sm_70")
	if err != nil {
		t.Fatal(err)
	}
	return a
}

func TestEvidenceIdentityPreservesProducerKeys(t *testing.T) {
	a := evidenceArtifact(t)
	w := nvrtc.WorkloadIdentity{ProgramID: "fixture", ShapeDims: []int{3, 5}, NumericalMode: "fp32"}
	c := nvrtc.CacheCompilerIdentity{NVRTCVersion: "13.4", DriverSONAME: "libcuda.so.1", TargetArch: "sm_70", OutputKind: nvrtc.OutputPTX}
	key := nvrtc.CompilerCacheKey("original-source-and-dependencies-key", c)
	id, err := obsevidencebind.BindEvidence(a, w, key)
	if err != nil {
		t.Fatal(err)
	}
	if id.ArtifactDigest != a.Digest() || id.CompilerKey != key || id.WorkloadKey != w.Key() || id.Entry != a.EntryPoint() || id.Target != a.Target() {
		t.Fatalf("lost producer identity: %+v", id)
	}
	if id.CompilerKey == nvrtc.CompilerCacheKey(a.Digest(), c) {
		t.Fatal("rehash substituted final image as compiler input")
	}
	unknownKind := a.Spec()
	unknownKind.Kind = 255
	for _, tc := range []struct {
		name   string
		spec   *kernel.ArtifactSpec // nil keeps a
		change func(*nvrtc.WorkloadIdentity, *string)
	}{
		{"unknown kind", &unknownKind, func(w *nvrtc.WorkloadIdentity, k *string) {}},
		{"unknown key", nil, func(w *nvrtc.WorkloadIdentity, k *string) { *k = "" }},
		{"missing workload", nil, func(w *nvrtc.WorkloadIdentity, k *string) { w.ProgramID = "" }},
		{"missing mode", nil, func(w *nvrtc.WorkloadIdentity, k *string) { w.NumericalMode = "" }},
		{"negative extent", nil, func(w *nvrtc.WorkloadIdentity, k *string) { w.ShapeDims = []int{-1} }},
	} {
		t.Run(tc.name, func(t *testing.T) {
			badA := a
			if tc.spec != nil {
				var err error
				if badA, err = kernel.NewArtifactFromSpec(*tc.spec); err != nil {
					t.Fatal(err)
				}
			}
			badW := w
			badKey := key
			tc.change(&badW, &badKey)
			if _, err := obsevidencebind.BindEvidence(badA, badW, badKey); err == nil {
				t.Fatal("accepted bad identity")
			}
		})
	}
	// A corrupt image or missing entry cannot be constructed; BindEvidence
	// still rejects the invalid zero handle.
	if _, err := obsevidencebind.BindEvidence(&kernel.Artifact{}, w, key); err == nil {
		t.Fatal("accepted invalid artifact")
	}
	data, err := json.Marshal(a)
	if err != nil {
		t.Fatal(err)
	}
	for _, edit := range [][2]string{{`"entry_point":"kernel"`, `"entry_point":""`}, {`"raw":"`, `"raw":"AAAA`}} {
		bad := strings.Replace(string(data), edit[0], edit[1], 1)
		if bad == string(data) {
			t.Fatalf("fixture lacks %s", edit[0])
		}
		if _, err := kernel.ParseArtifact([]byte(bad)); err == nil {
			t.Fatalf("parsed artifact with %s", edit[1])
		}
	}
	if _, err := obsevidencebind.BindEvidence(nil, w, key); err == nil {
		t.Fatal("accepted nil artifact")
	}
}

func ExampleBindEvidence() {
	_, err := obsevidencebind.BindEvidence(nil, nvrtc.WorkloadIdentity{}, "")
	fmt.Println(err)
	// Output: bind evidence: nil artifact
}
