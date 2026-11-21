package cudalsp

import (
	"strings"
	"testing"
)

func TestCorrelateFullProvenanceChain(t *testing.T) {
	eng := NewEngine(EngineOptions{})
	goURI := "file:///ws/launch.go"
	cuURI := "file:///ws/saxpy.cu"
	tirURI := "file:///ws/saxpy.tileir"
	ptxURI := "cudalsp://compile/1111222233334444/saxpy.ptx"
	sassURI := "cudalsp://compile/5555666677778888/saxpy.sass"

	eng.OpenDocument(goURI, "go", 1, sampleGo)
	eng.OpenDocument(cuURI, "cuda", 1, sampleCUDA)
	eng.OpenDocument(tirURI, "tileir", 1, sampleTileIR)
	if _, _, err := eng.PutVirtualDocument(ptxURI, LangPTX, samplePTX, "nvrtc:sm_90"); err != nil {
		t.Fatalf("PutVirtualDocument(ptx): %v", err)
	}
	if _, _, err := eng.PutVirtualDocument(sassURI, LangSASS, sampleSASS, "ptxas:sm_90"); err != nil {
		t.Fatalf("PutVirtualDocument(sass): %v", err)
	}

	snap := eng.Snapshot()
	links := []ProvenanceLink{
		{
			FromURI: goURI, FromDigest: snap.Document(goURI).SHA256,
			ToURI: cuURI, ToDigest: snap.Document(cuURI).SHA256,
			Kind: "go-launch", Entry: "saxpy", Provenance: "launchgo:embed",
		},
		{
			FromURI: cuURI, FromDigest: snap.Document(cuURI).SHA256,
			ToURI: tirURI, ToDigest: snap.Document(tirURI).SHA256,
			Kind: "cuda-to-tileir", Entry: "saxpy", Provenance: "tileir-lower",
		},
		{
			FromURI: cuURI, FromDigest: snap.Document(cuURI).SHA256,
			ToURI: ptxURI, ToDigest: snap.Document(ptxURI).SHA256,
			Kind: "cuda-to-ptx", Entry: "saxpy", Provenance: "nvrtc:sm_90",
		},
		{
			FromURI: ptxURI, FromDigest: snap.Document(ptxURI).SHA256,
			ToURI: sassURI, ToDigest: snap.Document(sassURI).SHA256,
			Kind: "ptx-to-sass", Entry: "saxpy", Provenance: "ptxas:sm_90",
		},
	}
	for _, l := range links {
		if _, err := eng.LinkArtifacts(l); err != nil {
			t.Fatalf("LinkArtifacts(%s): %v", l.Kind, err)
		}
	}

	sassDigest := eng.Snapshot().Document(sassURI).SHA256
	profJSON := makeValidAdviseJSON(t, "saxpy", sassDigest, "saxpy.cu", 6, 0x0020)
	if _, _, err := eng.AttachProfile("saxpy.cudaprof.json", profJSON, ProfileProvenance{
		ArtifactDigest: sassDigest,
		Provenance:     "cupti:sm_90",
	}); err != nil {
		t.Fatalf("AttachProfile: %v", err)
	}

	// Correlate from CUDA line 6 (0-based line 5 -> 1-based line 6).
	res := eng.Snapshot().Correlate(cuURI, Position{Line: 5, Character: 0})
	if res.Origin.Layer != "cuda" || res.Origin.URI != cuURI {
		t.Fatalf("unexpected origin: %+v", res.Origin)
	}
	if len(res.Go) == 0 || res.Go[0].URI != goURI {
		t.Errorf("expected Go correlation, got %+v", res.Go)
	}
	if len(res.TileIR) == 0 || res.TileIR[0].URI != tirURI {
		t.Errorf("expected TileIR correlation, got %+v", res.TileIR)
	}
	if len(res.PTX) == 0 || res.PTX[0].URI != ptxURI {
		t.Errorf("expected PTX correlation, got %+v", res.PTX)
	}
	if len(res.SASS) == 0 || res.SASS[0].URI != sassURI {
		t.Errorf("expected SASS correlation, got %+v", res.SASS)
	}
	if len(res.Profile) == 0 || res.Profile[0].EvidenceClass != "derived" {
		t.Errorf("expected Profile correlation with derived class, got %+v", res.Profile)
	}
	if len(res.UnresolvedReasons) != 0 {
		t.Errorf("expected zero unresolved reasons on complete proven chain, got %+v", res.UnresolvedReasons)
	}
}

func TestCorrelateNegativeNoBareSymbolJoin(t *testing.T) {
	eng := NewEngine(EngineOptions{})
	goURI := "file:///ws/launch.go"
	cuURI := "file:///ws/saxpy.cu"
	tirURI := "file:///ws/saxpy.tileir"
	ptxURI := "file:///ws/saxpy.ptx"
	sassURI := "file:///ws/saxpy.sass"

	// All 5 files define or reference "saxpy" and even share "saxpy.cu" in .file / //## File,
	// yet NO ProvenanceLink joins their content digests!
	eng.OpenDocument(goURI, "go", 1, sampleGo)
	eng.OpenDocument(cuURI, "cuda", 1, sampleCUDA)
	eng.OpenDocument(tirURI, "tileir", 1, sampleTileIR)
	eng.OpenDocument(ptxURI, "ptx", 1, samplePTX)
	eng.OpenDocument(sassURI, "sass", 1, sampleSASS)

	// Attach a profile bound to an unrelated digest (not matching any open doc).
	unrelatedDigest := strings.Repeat("9", 64)
	profJSON := makeValidAdviseJSON(t, "saxpy", unrelatedDigest, "saxpy.cu", 6, 0x0020)
	if _, _, err := eng.AttachProfile("other.cudaprof.json", profJSON, ProfileProvenance{
		ArtifactDigest: unrelatedDigest,
		Provenance:     "cupti:unrelated",
	}); err != nil {
		t.Fatalf("AttachProfile: %v", err)
	}

	res := eng.Snapshot().Correlate(cuURI, Position{Line: 5, Character: 0})
	if len(res.Go) != 0 || len(res.TileIR) != 0 || len(res.PTX) != 0 || len(res.SASS) != 0 || len(res.Profile) != 0 {
		t.Fatalf("PROVENANCE VIOLATION: correlated layers without explicit provenance link: %+v", res)
	}
	if len(res.UnresolvedReasons) != 5 {
		t.Errorf("expected 5 explicit UnresolvedReasons (go, tileir, ptx, sass, profile), got %d: %+v", len(res.UnresolvedReasons), res.UnresolvedReasons)
	}

	// Also verify stale digest links stop correlating immediately after document edits!
	snap := eng.Snapshot()
	if _, err := eng.LinkArtifacts(ProvenanceLink{
		FromURI: cuURI, FromDigest: snap.Document(cuURI).SHA256,
		ToURI: ptxURI, ToDigest: snap.Document(ptxURI).SHA256,
		Kind: "cuda-to-ptx", Entry: "saxpy", Provenance: "nvrtc:stale-test",
	}); err != nil {
		t.Fatalf("LinkArtifacts: %v", err)
	}
	if got := eng.Snapshot().Correlate(cuURI, Position{Line: 5}); len(got.PTX) == 0 {
		t.Fatalf("expected PTX correlation before edit")
	}
	// Mutate CUDA source so its SHA-256 changes; old link must NOT match.
	if _, err := eng.ChangeDocument(cuURI, 2, []TextDocumentContentChangeEvent{{Text: "// edited\n" + sampleCUDA}}); err != nil {
		t.Fatalf("ChangeDocument: %v", err)
	}
	afterEdit := eng.Snapshot().Correlate(cuURI, Position{Line: 6})
	if len(afterEdit.PTX) != 0 {
		t.Errorf("PROVENANCE VIOLATION: stale digest link still joined PTX after CUDA edit: %+v", afterEdit.PTX)
	}
}

func TestLinkArtifactsValidation(t *testing.T) {
	eng := NewEngine(EngineOptions{})
	cases := []struct {
		name string
		link ProvenanceLink
	}{
		{"empty from_uri", ProvenanceLink{ToURI: "b", FromDigest: "1", ToDigest: "2", Kind: "k", Provenance: "p"}},
		{"empty to_uri", ProvenanceLink{FromURI: "a", FromDigest: "1", ToDigest: "2", Kind: "k", Provenance: "p"}},
		{"empty from_digest", ProvenanceLink{FromURI: "a", ToURI: "b", ToDigest: "2", Kind: "k", Provenance: "p"}},
		{"empty to_digest", ProvenanceLink{FromURI: "a", ToURI: "b", FromDigest: "1", Kind: "k", Provenance: "p"}},
		{"empty kind", ProvenanceLink{FromURI: "a", ToURI: "b", FromDigest: "1", ToDigest: "2", Provenance: "p"}},
		{"empty provenance", ProvenanceLink{FromURI: "a", ToURI: "b", FromDigest: "1", ToDigest: "2", Kind: "k"}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if _, err := eng.LinkArtifacts(tc.link); err == nil {
				t.Errorf("expected error for %s, got nil", tc.name)
			}
		})
	}
}
