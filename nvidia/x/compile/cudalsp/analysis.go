package cudalsp

import (
	"slices"
	"sort"
)

// rebuildLocked constructs a fresh immutable Snapshot from e's current state.
// Caller must hold e.mu.
func (e *Engine) rebuildLocked() {
	e.rev++
	snap := &Snapshot{
		Rev:         e.rev,
		Docs:        make(map[string]*Document, len(e.docs)),
		Virtual:     make(map[string]*VirtualDocument, len(e.virtual)),
		Links:       slices.Clone(e.links),
		Profiles:    slices.Clone(e.profiles),
		BudgetFacts: e.budgetFacts,
		Options:     e.opts,
	}
	for k, v := range e.virtual {
		cp := *v
		snap.Virtual[k] = &cp
	}

	// Pass 1: materialize documents and run independent single-file analyzers
	// (PTX, TileIR, SASS, CUDA) so Go and cross-layer checks can inspect them.
	var goDocs []*Document
	var cudaDocs []*Document
	for _, uri := range sortedRawURIs(e.docs) {
		rd := e.docs[uri]
		doc := &Document{
			URI:            rd.uri,
			Path:           PathFromURI(rd.uri),
			Language:       rd.language,
			Version:        rd.version,
			Text:           rd.text,
			SHA256:         rd.sha256,
			Virtual:        rd.virtual,
			Provenance:     rd.provenance,
			CubinResources: slices.Clone(rd.cubinRes),
		}
		snap.Docs[uri] = doc
		switch doc.Language {
		case LangPTX:
			analyzePTXDoc(doc, snap.Options)
		case LangTileIR:
			analyzeTileIRDoc(doc)
		case LangSASS:
			analyzeSASSDoc(doc, snap.Options)
		case LangCUDA:
			cudaDocs = append(cudaDocs, doc)
		case LangGo:
			goDocs = append(goDocs, doc)
		}
	}

	// Pass 2: CUDA (uses PTX links + budget facts) and Go (grouped by dir).
	for _, doc := range cudaDocs {
		analyzeCUDADoc(doc, snap)
	}
	analyzeGoDocs(goDocs, snap)

	// Pass 3: project validated cudaprof/advise findings onto provenance-matched docs.
	for _, uri := range snap.URIs() {
		projectProfileDiagnostics(snap.Docs[uri], snap)
	}

	e.snap = snap
}

func sortedRawURIs(m map[string]*rawDoc) []string {
	out := make([]string, 0, len(m))
	for k := range m {
		out = append(out, k)
	}
	sort.Strings(out)
	return out
}
