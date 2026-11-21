package cudalsp

import (
	"fmt"
	"sort"
	"strings"

	"github.com/tmc/lib/nvidia/x/isa/lineinfo"
)

// LocationRef identifies the starting coordinate of a correlation query.
type LocationRef struct {
	Layer  string `json:"layer"`
	URI    string `json:"uri"`
	Range  Range  `json:"range"`
	Symbol string `json:"symbol,omitempty"`
	PC     uint64 `json:"pc,omitempty"`
	Digest string `json:"digest,omitempty"`
}

// CorrelatedSite is one provenance-verified coordinate in another layer.
type CorrelatedSite struct {
	Layer         string `json:"layer"`
	URI           string `json:"uri"`
	Range         Range  `json:"range"`
	Symbol        string `json:"symbol,omitempty"`
	PC            uint64 `json:"pc,omitempty"`
	Digest        string `json:"digest,omitempty"`
	Provenance    string `json:"provenance"`
	EvidenceClass string `json:"evidence_class,omitempty"`
	Detail        string `json:"detail,omitempty"`
}

// UnresolvedReason states explicitly why a layer was not correlated.
type UnresolvedReason struct {
	Layer  string `json:"layer"`
	Reason string `json:"reason"`
}

// CorrelationResult maps a source or assembly coordinate across all six layers
// using only verified provenance (digests, ProvenanceLink records, lineinfo,
// and validated cudaprof/advise evidence).
type CorrelationResult struct {
	Origin            LocationRef        `json:"origin"`
	Go                []CorrelatedSite   `json:"go,omitempty"`
	CUDA              []CorrelatedSite   `json:"cuda,omitempty"`
	TileIR            []CorrelatedSite   `json:"tileir,omitempty"`
	PTX               []CorrelatedSite   `json:"ptx,omitempty"`
	SASS              []CorrelatedSite   `json:"sass,omitempty"`
	Profile           []CorrelatedSite   `json:"profile,omitempty"`
	UnresolvedReasons []UnresolvedReason `json:"unresolved_reasons,omitempty"`
}

// Correlate maps (uri, pos) across Go, CUDA, Tile IR, PTX, SASS, and cudaprof
// layers. Two documents are joined only when connected by verified SHA-256
// provenance links; bare symbol name matches are never joined.
func (s *Snapshot) Correlate(uri string, pos Position) CorrelationResult {
	doc := s.Document(uri)
	if doc == nil {
		return CorrelationResult{
			Origin: LocationRef{Layer: string(LangUnknown), URI: uri, Range: Range{Start: pos, End: pos}},
			UnresolvedReasons: []UnresolvedReason{{
				Layer:  "origin",
				Reason: fmt.Sprintf("document %q is not open in workspace", uri),
			}},
		}
	}

	origin := originRefFor(doc, pos)
	res := CorrelationResult{Origin: origin}

	// Collect all documents reachable from doc via verified digest-matching ProvenanceLinks.
	type reached struct {
		doc        *Document
		link       ProvenanceLink
		provenance string
	}
	reachable := make(map[string]reached)
	visited := map[string]bool{doc.URI: true}
	type node struct {
		doc  *Document
		prov string
	}
	queue := []node{{doc: doc}}
	for len(queue) > 0 {
		cur := queue[0]
		queue = queue[1:]
		for _, link := range s.Links {
			var nextURI, nextDigest string
			if link.FromURI == cur.doc.URI && link.FromDigest == cur.doc.SHA256 {
				nextURI, nextDigest = link.ToURI, link.ToDigest
			} else if link.ToURI == cur.doc.URI && link.ToDigest == cur.doc.SHA256 {
				nextURI, nextDigest = link.FromURI, link.FromDigest
			} else {
				continue
			}
			nextDoc := s.Docs[nextURI]
			if nextDoc == nil || nextDoc.SHA256 != nextDigest {
				continue
			}
			if visited[nextURI] {
				continue
			}
			visited[nextURI] = true
			prov := link.Provenance
			if cur.prov != "" {
				prov = cur.prov + " -> " + link.Provenance
			}
			reachable[nextURI] = reached{doc: nextDoc, link: link, provenance: prov}
			queue = append(queue, node{doc: nextDoc, prov: prov})
		}
	}

	// Track which layers had provenance-linked documents vs matched coordinates.
	layerLinked := make(map[Language]bool)
	layerLinked[doc.Language] = true

	// Determine the canonical source file/line when available (from CUDA/TileIR/PTX/SASS lineinfo).
	srcFile, srcLine := sourceCoordAt(doc, pos)

	// Walk reachable docs in deterministic URI order.
	reachedURIs := make([]string, 0, len(reachable))
	for u := range reachable {
		reachedURIs = append(reachedURIs, u)
	}
	sort.Strings(reachedURIs)

	for _, targetURI := range reachedURIs {
		rc := reachable[targetURI]
		target := rc.doc
		layerLinked[target.Language] = true
		entryHint := origin.Symbol
		if entryHint == "" {
			entryHint = rc.link.Entry
		}

		var sites []CorrelatedSite
		switch target.Language {
		case LangGo:
			sites = correlateToGo(target, entryHint, rc.provenance)
		case LangCUDA:
			sites = correlateToCUDA(target, srcFile, srcLine, entryHint, rc.provenance, rc.link.Attribution)
		case LangTileIR:
			sites = correlateToTileIR(target, srcFile, srcLine, entryHint, rc.provenance)
		case LangPTX:
			sites = correlateToPTX(target, doc, pos, srcFile, srcLine, entryHint, rc.provenance, rc.link.Attribution)
		case LangSASS:
			sites = correlateToSASS(target, doc, pos, srcFile, srcLine, entryHint, rc.provenance, rc.link.Attribution)
		}

		switch target.Language {
		case LangGo:
			res.Go = append(res.Go, sites...)
		case LangCUDA:
			res.CUDA = append(res.CUDA, sites...)
		case LangTileIR:
			res.TileIR = append(res.TileIR, sites...)
		case LangPTX:
			res.PTX = append(res.PTX, sites...)
		case LangSASS:
			res.SASS = append(res.SASS, sites...)
		}
	}

	// Correlate validated cudaprof/advise findings attached to any digest in the proven chain.
	for _, p := range s.Profiles {
		if p == nil || p.Report == nil {
			continue
		}
		for _, item := range p.Report.Items {
			if !itemMatchesDoc(p, item, doc, s) {
				continue
			}
			if origin.Symbol != "" && item.Location.Kernel != "" && item.Location.Kernel != origin.Symbol {
				continue
			}
			if origin.PC > 0 && item.Location.PC > 0 && item.Location.PC != origin.PC {
				continue
			}
			cls := string(evidenceClassOf(item))
			res.Profile = append(res.Profile, CorrelatedSite{
				Layer:         string(LangProfile),
				URI:           p.VirtualURI,
				Range:         Range{},
				Symbol:        item.Location.Kernel,
				PC:            item.Location.PC,
				Digest:        p.SHA256,
				Provenance:    p.Provenance.Provenance,
				EvidenceClass: cls,
				Detail:        fmt.Sprintf("%s: %s", item.Rule, item.Finding),
			})
		}
	}

	// Emit explicit unresolved reasons for every layer without correlated sites.
	recordMissing := func(layer Language, count int) {
		if layer == doc.Language || count > 0 {
			return
		}
		if layer == LangProfile {
			if len(s.Profiles) == 0 {
				res.UnresolvedReasons = append(res.UnresolvedReasons, UnresolvedReason{
					Layer:  string(layer),
					Reason: "no cudaprof/advise profile attached",
				})
			} else {
				res.UnresolvedReasons = append(res.UnresolvedReasons, UnresolvedReason{
					Layer:  string(layer),
					Reason: fmt.Sprintf("no attached profile has verified provenance matching digest %s", shortDigest(doc.SHA256)),
				})
			}
			return
		}
		if !layerLinked[layer] {
			res.UnresolvedReasons = append(res.UnresolvedReasons, UnresolvedReason{
				Layer:  string(layer),
				Reason: fmt.Sprintf("no verified provenance link from %s (%s) to %s", doc.Language, shortDigest(doc.SHA256), layer),
			})
			return
		}
		res.UnresolvedReasons = append(res.UnresolvedReasons, UnresolvedReason{
			Layer:  string(layer),
			Reason: fmt.Sprintf("provenance link to %s exists, but no coordinate matched %s line %d", layer, doc.Language, pos.Line+1),
		})
	}

	recordMissing(LangGo, len(res.Go))
	recordMissing(LangCUDA, len(res.CUDA))
	recordMissing(LangTileIR, len(res.TileIR))
	recordMissing(LangPTX, len(res.PTX))
	recordMissing(LangSASS, len(res.SASS))
	recordMissing(LangProfile, len(res.Profile))

	return res
}

func originRefFor(doc *Document, pos Position) LocationRef {
	ref := LocationRef{
		Layer:  string(doc.Language),
		URI:    doc.URI,
		Range:  lineRange(doc.Text, pos.Line),
		Digest: doc.SHA256,
	}
	line1 := pos.Line + 1
	switch doc.Language {
	case LangGo:
		if doc.goData != nil {
			for _, li := range doc.goData.Launches {
				if li.Line == pos.Line {
					ref.Symbol = li.Symbol
					return ref
				}
			}
			ref.Symbol = enclosingGoFunc(doc.goData.Funcs, pos.Line)
		}
	case LangCUDA:
		if doc.cudaData != nil && doc.cudaData.Parsed != nil {
			for _, fn := range doc.cudaData.Parsed.Functions {
				if line1 >= fn.Line && line1 <= fn.EndLine {
					ref.Symbol = fn.Name
					return ref
				}
			}
		}
	case LangTileIR:
		if doc.tileirData != nil && doc.tileirData.Module != nil {
			for _, fn := range doc.tileirData.Module.Functions {
				if line1 >= fn.StartLine && line1 <= fn.EndLine {
					ref.Symbol = fn.Name
					return ref
				}
			}
		}
	case LangPTX:
		if doc.ptxData != nil && doc.ptxData.Module != nil {
			for _, k := range doc.ptxData.Module.Kernels {
				if line1 >= k.StartLine && line1 <= k.EndLine {
					ref.Symbol = k.Name
					return ref
				}
			}
		}
	case LangSASS:
		if doc.sassData != nil {
			if r, ok := doc.sassData.PCByLine[pos.Line]; ok {
				ref.Symbol = r.Func.Name
				ref.PC = r.Inst.Address
				return ref
			}
			for _, fn := range doc.sassData.Disassembly.Functions {
				ref.Symbol = fn.Name
				break
			}
		}
	}
	return ref
}

func sourceCoordAt(doc *Document, pos Position) (string, int) {
	line1 := pos.Line + 1
	switch doc.Language {
	case LangCUDA:
		return doc.Path, line1
	case LangTileIR:
		if doc.tileirData != nil && doc.tileirData.Module != nil {
			for _, fn := range doc.tileirData.Module.Functions {
				if op := fn.OperationAtLine(line1); op != nil && op.Loc.File != "" && op.Loc.Line > 0 {
					return op.Loc.File, op.Loc.Line
				}
			}
		}
	case LangPTX:
		if doc.ptxData != nil && doc.ptxData.Module != nil {
			for _, k := range doc.ptxData.Module.Kernels {
				for _, in := range k.Instructions {
					if in.Line == line1 && in.Loc.File != "" && in.Loc.Line > 0 {
						return in.Loc.File, in.Loc.Line
					}
				}
			}
		}
	case LangSASS:
		if doc.sassData != nil {
			if r, ok := doc.sassData.PCByLine[pos.Line]; ok && r.Inst.SourceFile != "" && r.Inst.SourceLine > 0 {
				return r.Inst.SourceFile, r.Inst.SourceLine
			}
		}
	}
	return "", 0
}

func correlateToGo(target *Document, symbol, prov string) []CorrelatedSite {
	if target.goData == nil {
		return nil
	}
	var out []CorrelatedSite
	for _, li := range target.goData.Launches {
		if symbol != "" && li.Symbol != "" && li.Symbol != symbol {
			continue
		}
		out = append(out, CorrelatedSite{
			Layer:      string(LangGo),
			URI:        target.URI,
			Range:      Range{Start: Position{Line: li.Line, Character: li.Column}, End: Position{Line: li.Line, Character: li.EndColumn}},
			Symbol:     li.Symbol,
			Digest:     target.SHA256,
			Provenance: prov,
			Detail:     fmt.Sprintf("%s in %s", li.Form, li.Caller),
		})
	}
	return out
}

func correlateToCUDA(target *Document, srcFile string, srcLine int, symbol, prov string, attr *lineinfo.Attribution) []CorrelatedSite {
	var out []CorrelatedSite
	if srcLine > 0 && (srcFile == "" || sameBase(target.Path, srcFile)) {
		out = append(out, CorrelatedSite{
			Layer:      string(LangCUDA),
			URI:        target.URI,
			Range:      lineRange(target.Text, srcLine-1),
			Symbol:     symbol,
			Digest:     target.SHA256,
			Provenance: prov,
			Detail:     "lineinfo source coordinate",
		})
		return out
	}
	if attr != nil && srcLine > 0 {
		for s, lines := range attr.CUDA {
			if s.Line == srcLine && (srcFile == "" || sameBase(s.File, srcFile)) {
				for _, l := range lines {
					out = append(out, CorrelatedSite{
						Layer:      string(LangCUDA),
						URI:        target.URI,
						Range:      lineRange(target.Text, max(0, l-1)),
						Symbol:     symbol,
						Digest:     target.SHA256,
						Provenance: prov,
						Detail:     "lineinfo attribution",
					})
				}
			}
		}
		if len(out) > 0 {
			return out
		}
	}
	if target.cudaData != nil && target.cudaData.Parsed != nil {
		for _, fn := range target.cudaData.Parsed.Functions {
			if symbol == "" || fn.Name == symbol {
				out = append(out, CorrelatedSite{
					Layer:      string(LangCUDA),
					URI:        target.URI,
					Range:      lineRange(target.Text, max(0, fn.Line-1)),
					Symbol:     fn.Name,
					Digest:     target.SHA256,
					Provenance: prov,
					Detail:     fn.Qualifier,
				})
			}
		}
	}
	return out
}

func correlateToTileIR(target *Document, srcFile string, srcLine int, symbol, prov string) []CorrelatedSite {
	if target.tileirData == nil || target.tileirData.Module == nil {
		return nil
	}
	var out []CorrelatedSite
	for _, fn := range target.tileirData.Module.Functions {
		if symbol != "" && fn.Name != symbol {
			continue
		}
		matchedOp := false
		if srcLine > 0 {
			for _, op := range fn.AllOperations() {
				if op.Loc.Line == srcLine && (srcFile == "" || sameBase(op.Loc.File, srcFile)) {
					matchedOp = true
					out = append(out, CorrelatedSite{
						Layer:      string(LangTileIR),
						URI:        target.URI,
						Range:      lineRange(target.Text, max(0, op.Line-1)),
						Symbol:     fn.Name,
						Digest:     target.SHA256,
						Provenance: prov,
						Detail:     op.OpCode,
					})
				}
			}
		}
		if !matchedOp {
			out = append(out, CorrelatedSite{
				Layer:      string(LangTileIR),
				URI:        target.URI,
				Range:      lineRange(target.Text, max(0, fn.StartLine-1)),
				Symbol:     fn.Name,
				Digest:     target.SHA256,
				Provenance: prov,
				Detail:     "tileir function",
			})
		}
	}
	return out
}

func correlateToPTX(target, origin *Document, originPos Position, srcFile string, srcLine int, symbol, prov string, attr *lineinfo.Attribution) []CorrelatedSite {
	if target.ptxData == nil || target.ptxData.Module == nil {
		return nil
	}
	var out []CorrelatedSite

	// Direct SASS PTXLine reference when linked.
	if origin.Language == LangSASS && origin.sassData != nil {
		if ref, ok := origin.sassData.PCByLine[originPos.Line]; ok && ref.Inst.PTXLine > 0 {
			out = append(out, CorrelatedSite{
				Layer:      string(LangPTX),
				URI:        target.URI,
				Range:      lineRange(target.Text, ref.Inst.PTXLine-1),
				Symbol:     ref.Func.Name,
				Digest:     target.SHA256,
				Provenance: prov,
				Detail:     "sass ptx_line",
			})
			return out
		}
	}

	// Attribution map lines if present.
	if attr != nil && srcLine > 0 {
		for s, lines := range attr.PTXLines {
			if s.Line == srcLine && (srcFile == "" || sameBase(s.File, srcFile)) {
				for _, l := range lines {
					out = append(out, CorrelatedSite{
						Layer:      string(LangPTX),
						URI:        target.URI,
						Range:      lineRange(target.Text, max(0, l-1)),
						Symbol:     symbol,
						Digest:     target.SHA256,
						Provenance: prov,
						Detail:     "lineinfo .loc",
					})
				}
			}
		}
		if len(out) > 0 {
			return out
		}
	}

	// Match PTX instructions carrying matching .loc coordinates.
	for _, k := range target.ptxData.Module.Kernels {
		if symbol != "" && k.Name != symbol {
			continue
		}
		matchedInst := false
		if srcLine > 0 {
			for _, in := range k.Instructions {
				if in.Loc.Line == srcLine && (srcFile == "" || sameBase(in.Loc.File, srcFile)) {
					matchedInst = true
					out = append(out, CorrelatedSite{
						Layer:      string(LangPTX),
						URI:        target.URI,
						Range:      lineRange(target.Text, max(0, in.Line-1)),
						Symbol:     k.Name,
						Digest:     target.SHA256,
						Provenance: prov,
						Detail:     in.Opcode,
					})
				}
			}
		}
		if !matchedInst {
			out = append(out, CorrelatedSite{
				Layer:      string(LangPTX),
				URI:        target.URI,
				Range:      lineRange(target.Text, max(0, k.StartLine-1)),
				Symbol:     k.Name,
				Digest:     target.SHA256,
				Provenance: prov,
				Detail:     "ptx kernel entry",
			})
		}
	}
	return out
}

func correlateToSASS(target, origin *Document, originPos Position, srcFile string, srcLine int, symbol, prov string, attr *lineinfo.Attribution) []CorrelatedSite {
	if target.sassData == nil || target.sassData.Disassembly == nil {
		return nil
	}
	var out []CorrelatedSite

	// Attribution map if present.
	if attr != nil && srcLine > 0 {
		for s, insts := range attr.SASS {
			if s.Line == srcLine && (srcFile == "" || sameBase(s.File, srcFile)) {
				for _, in := range insts {
					fnName := symbol
					if fnName == "" && len(target.sassData.Disassembly.Functions) > 0 {
						fnName = target.sassData.Disassembly.Functions[0].Name
					}
					line := target.sassData.lineFor(fnName, in.Address)
					out = append(out, CorrelatedSite{
						Layer:      string(LangSASS),
						URI:        target.URI,
						Range:      lineRange(target.Text, line),
						Symbol:     fnName,
						PC:         in.Address,
						Digest:     target.SHA256,
						Provenance: prov,
						Detail:     in.Opcode,
					})
				}
			}
		}
		if len(out) > 0 {
			return out
		}
	}

	originPTXLine := 0
	if origin.Language == LangPTX {
		originPTXLine = originPos.Line + 1
	}

	for _, fn := range target.sassData.Disassembly.Functions {
		if symbol != "" && fn.Name != symbol && !strings.Contains(fn.Name, symbol) {
			continue
		}
		matched := false
		for _, in := range fn.Instructions {
			byPTX := originPTXLine > 0 && in.PTXLine == originPTXLine
			bySrc := srcLine > 0 && in.SourceLine == srcLine && (srcFile == "" || sameBase(in.SourceFile, srcFile))
			if byPTX || bySrc {
				matched = true
				line := target.sassData.lineFor(fn.Name, in.Address)
				out = append(out, CorrelatedSite{
					Layer:      string(LangSASS),
					URI:        target.URI,
					Range:      lineRange(target.Text, line),
					Symbol:     fn.Name,
					PC:         in.Address,
					Digest:     target.SHA256,
					Provenance: prov,
					Detail:     in.Opcode,
				})
			}
		}
		if !matched && len(fn.Instructions) > 0 {
			first := fn.Instructions[0]
			line := target.sassData.lineFor(fn.Name, first.Address)
			out = append(out, CorrelatedSite{
				Layer:      string(LangSASS),
				URI:        target.URI,
				Range:      lineRange(target.Text, line),
				Symbol:     fn.Name,
				PC:         first.Address,
				Digest:     target.SHA256,
				Provenance: prov,
				Detail:     "sass kernel entry",
			})
		}
	}
	return out
}
