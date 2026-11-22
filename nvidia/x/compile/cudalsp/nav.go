package cudalsp

import (
	"fmt"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"

	"github.com/tmc/lib/nvidia/x/isa/sass"
)

// Definition resolves Go-to-Definition within a document or across
// provenance-linked layers. Bare symbol names never join separate files.
func (s *Snapshot) Definition(uri string, pos Position) []Location {
	doc := s.Document(uri)
	if doc == nil {
		return nil
	}
	var locs []Location

	switch doc.Language {
	case LangGo:
		if doc.goData != nil {
			for _, li := range doc.goData.Launches {
				if li.Line != pos.Line {
					continue
				}
				// Jump to provenance-linked GPU kernel entry.
				corr := s.Correlate(uri, pos)
				for _, site := range append(append(append(corr.CUDA, corr.TileIR...), corr.PTX...), corr.SASS...) {
					locs = append(locs, Location{URI: site.URI, Range: site.Range})
				}
			}
		}
	case LangCUDA:
		if doc.cudaData != nil && doc.cudaData.Parsed != nil {
			line1 := pos.Line + 1
			// 1. #include "..." -> open workspace document matching include path.
			for _, inc := range doc.cudaData.Parsed.Includes {
				if inc.Line == line1 && !inc.System {
					for _, other := range s.Docs {
						if other.URI != doc.URI && (strings.HasSuffix(filepath.ToSlash(other.Path), filepath.ToSlash(inc.Path)) || sameBase(other.Path, inc.Path)) {
							locs = append(locs, Location{URI: other.URI, Range: Range{}})
						}
					}
				}
			}
			// 2. Device helper call within the same translation unit.
			tok := tokenAt(lineAt(doc.Text, pos.Line), byteColumn(lineAt(doc.Text, pos.Line), pos.Character))
			if tok != "" {
				for _, fn := range doc.cudaData.Parsed.Functions {
					if fn.Name == tok && fn.Line != line1 {
						locs = append(locs, Location{URI: doc.URI, Range: lineRange(doc.Text, fn.Line-1)})
					}
				}
			}
			// 3. Provenance-linked lowered PTX / SASS virtual doc.
			if len(locs) == 0 {
				corr := s.Correlate(uri, pos)
				for _, site := range append(corr.PTX, corr.SASS...) {
					locs = append(locs, Location{URI: site.URI, Range: site.Range})
				}
			}
		}
	case LangPTX:
		if doc.ptxData != nil && doc.ptxData.Module != nil {
			tok := tokenAt(lineAt(doc.Text, pos.Line), byteColumn(lineAt(doc.Text, pos.Line), pos.Character))
			if tok != "" {
				// Jump to label or .entry/.func within the same PTX module.
				for _, k := range doc.ptxData.Module.Kernels {
					if k.Name == tok {
						locs = append(locs, Location{URI: doc.URI, Range: lineRange(doc.Text, max(0, k.StartLine-1))})
					}
					for _, lbl := range k.Labels {
						if lbl.Name == tok {
							locs = append(locs, Location{URI: doc.URI, Range: lineRange(doc.Text, max(0, lbl.Line-1))})
						}
					}
				}
			}
			if len(locs) == 0 {
				corr := s.Correlate(uri, pos)
				for _, site := range append(corr.CUDA, corr.SASS...) {
					locs = append(locs, Location{URI: site.URI, Range: site.Range})
				}
			}
		}
	case LangSASS:
		if doc.sassData != nil {
			if ref, ok := doc.sassData.PCByLine[pos.Line]; ok {
				// Branch target PC or label jump within the same SASS function.
				if targetAddr, found := parseSASSBranchTarget(ref.Func, ref.Inst); found {
					if line, ok := doc.sassData.LineByPC[ref.Func.Name][targetAddr]; ok {
						locs = append(locs, Location{URI: doc.URI, Range: lineRange(doc.Text, line)})
					}
				}
			}
			if len(locs) == 0 {
				corr := s.Correlate(uri, pos)
				for _, site := range append(corr.CUDA, corr.PTX...) {
					locs = append(locs, Location{URI: site.URI, Range: site.Range})
				}
			}
		}
	case LangTileIR:
		corr := s.Correlate(uri, pos)
		for _, site := range append(corr.CUDA, corr.SASS...) {
			locs = append(locs, Location{URI: site.URI, Range: site.Range})
		}
	}

	return dedupLocations(locs)
}

var (
	reHexTarget   = regexp.MustCompile(`0x([0-9a-fA-F]+)`)
	reLabelTarget = regexp.MustCompile(`\(\.([A-Za-z0-9_]+)\)`)
)

func parseSASSBranchTarget(fn *sass.Function, inst sass.Instruction) (uint64, bool) {
	base := sass.BaseOpcode(inst.Opcode)
	if base != "BRA" && base != "JMP" && base != "CALL" {
		return 0, false
	}
	if m := reLabelTarget.FindStringSubmatch(inst.Operands); len(m) == 2 {
		lbl := "." + m[1]
		if addr, ok := fn.Labels[lbl]; ok {
			return addr, true
		}
	}
	if m := reHexTarget.FindStringSubmatch(inst.Operands); len(m) == 2 {
		if addr, err := strconv.ParseUint(m[1], 16, 64); err == nil {
			return addr, true
		}
	}
	return 0, false
}

// References returns references to the symbol under pos within doc and across
// provenance-linked documents.
func (s *Snapshot) References(uri string, pos Position, includeDecl bool) []Location {
	doc := s.Document(uri)
	if doc == nil {
		return nil
	}
	line := lineAt(doc.Text, pos.Line)
	col := byteColumn(line, pos.Character)
	tok := identifierAt(line, col)
	if tok == "" {
		return nil
	}
	var locs []Location
	re := regexp.MustCompile(regexp.QuoteMeta(tok))
	scanDoc := func(d *Document) {
		lines := strings.Split(d.Text, "\n")
		for idx, l := range lines {
			for _, m := range re.FindAllStringIndex(l, -1) {
				if (m[0] > 0 && isIdentifierByte(l[m[0]-1])) || (m[1] < len(l) && isIdentifierByte(l[m[1]])) {
					continue
				}
				if !includeDecl && d.URI == doc.URI && idx == pos.Line && col >= m[0] && col < m[1] {
					continue
				}
				locs = append(locs, Location{
					URI:   d.URI,
					Range: byteRange(l, idx, m[0], m[1]),
				})
			}
		}
	}
	scanDoc(doc)
	// Also scan provenance-linked documents (never unlinked documents).
	for _, otherURI := range s.URIs() {
		if otherURI == doc.URI {
			continue
		}
		other := s.Docs[otherURI]
		if digestsLinked(s, doc.SHA256, other.SHA256) {
			scanDoc(other)
		}
	}
	return dedupLocations(locs)
}

// DocumentSymbols returns hierarchical symbols for uri.
func (s *Snapshot) DocumentSymbols(uri string) []DocumentSymbol {
	doc := s.Document(uri)
	if doc == nil {
		return nil
	}
	var out []DocumentSymbol
	switch doc.Language {
	case LangGo:
		if doc.goData != nil {
			for _, fn := range doc.goData.Funcs {
				r := Range{Start: Position{Line: fn.Line}, End: Position{Line: fn.EndLine, Character: lineWidth(doc.Text, fn.EndLine)}}
				out = append(out, DocumentSymbol{
					Name:           fn.Name,
					Kind:           SymbolKindFunction,
					Range:          r,
					SelectionRange: lineRange(doc.Text, fn.Line),
				})
			}
		}
	case LangCUDA:
		if doc.cudaData != nil && doc.cudaData.Parsed != nil {
			for _, fn := range doc.cudaData.Parsed.Functions {
				start := max(0, fn.Line-1)
				end := max(start, fn.EndLine-1)
				r := Range{Start: Position{Line: start}, End: Position{Line: end, Character: lineWidth(doc.Text, end)}}
				out = append(out, DocumentSymbol{
					Name:           fn.Name,
					Detail:         fn.Qualifier,
					Kind:           SymbolKindFunction,
					Range:          r,
					SelectionRange: lineRange(doc.Text, start),
				})
			}
		}
	case LangTileIR:
		if doc.tileirData != nil && doc.tileirData.Module != nil {
			for _, fn := range doc.tileirData.Module.Functions {
				start := max(0, fn.StartLine-1)
				end := max(start, fn.EndLine-1)
				detail := "cuda_tile.func"
				if fn.Entry {
					detail = "cuda_tile.entry"
				}
				r := Range{Start: Position{Line: start}, End: Position{Line: end, Character: lineWidth(doc.Text, end)}}
				out = append(out, DocumentSymbol{
					Name:           fn.Name,
					Detail:         detail,
					Kind:           SymbolKindFunction,
					Range:          r,
					SelectionRange: lineRange(doc.Text, start),
				})
			}
		}
	case LangPTX:
		if doc.ptxData != nil && doc.ptxData.Module != nil {
			for _, k := range doc.ptxData.Module.Kernels {
				start := max(0, k.StartLine-1)
				end := max(start, k.EndLine-1)
				detail := ".func"
				if k.Entry {
					detail = ".entry"
				}
				sym := DocumentSymbol{
					Name:           k.Name,
					Detail:         detail,
					Kind:           SymbolKindFunction,
					Range:          Range{Start: Position{Line: start}, End: Position{Line: end, Character: lineWidth(doc.Text, end)}},
					SelectionRange: lineRange(doc.Text, start),
				}
				for _, lbl := range k.Labels {
					ll := max(0, lbl.Line-1)
					sym.Children = append(sym.Children, DocumentSymbol{
						Name:           lbl.Name,
						Kind:           SymbolKindKey,
						Range:          lineRange(doc.Text, ll),
						SelectionRange: lineRange(doc.Text, ll),
					})
				}
				out = append(out, sym)
			}
		}
	case LangSASS:
		if doc.sassData != nil && doc.sassData.Disassembly != nil {
			for _, fn := range doc.sassData.Disassembly.Functions {
				startLine := 0
				endLine := 0
				if len(fn.Instructions) > 0 {
					startLine = doc.sassData.lineFor(fn.Name, fn.Instructions[0].Address)
					endLine = doc.sassData.lineFor(fn.Name, fn.Instructions[len(fn.Instructions)-1].Address)
				}
				sym := DocumentSymbol{
					Name:           fn.Name,
					Detail:         fmt.Sprintf("%d instructions", len(fn.Instructions)),
					Kind:           SymbolKindFunction,
					Range:          Range{Start: Position{Line: startLine}, End: Position{Line: endLine, Character: lineWidth(doc.Text, endLine)}},
					SelectionRange: lineRange(doc.Text, startLine),
				}
				for i, bb := range sass.BasicBlocks(fn) {
					bbStart := doc.sassData.lineFor(fn.Name, bb.Start)
					bbEnd := bbStart
					if len(bb.Instructions) > 0 {
						bbEnd = doc.sassData.lineFor(fn.Name, bb.Instructions[len(bb.Instructions)-1].Address)
					}
					sym.Children = append(sym.Children, DocumentSymbol{
						Name:           fmt.Sprintf("BB%d (0x%04x)", i, bb.Start),
						Detail:         fmt.Sprintf("%d insts", len(bb.Instructions)),
						Kind:           SymbolKindNamespace,
						Range:          Range{Start: Position{Line: bbStart}, End: Position{Line: bbEnd, Character: lineWidth(doc.Text, bbEnd)}},
						SelectionRange: lineRange(doc.Text, bbStart),
					})
				}
				out = append(out, sym)
			}
		}
	}
	return out
}

// WorkspaceSymbols returns symbols across all documents matching query.
func (s *Snapshot) WorkspaceSymbols(query string) []SymbolInformation {
	q := strings.ToLower(strings.TrimSpace(query))
	var out []SymbolInformation
	for _, uri := range s.URIs() {
		for _, sym := range s.DocumentSymbols(uri) {
			if q == "" || strings.Contains(strings.ToLower(sym.Name), q) {
				out = append(out, SymbolInformation{
					Name:     sym.Name,
					Kind:     sym.Kind,
					Location: Location{URI: uri, Range: sym.SelectionRange},
				})
			}
			for _, child := range sym.Children {
				if q == "" || strings.Contains(strings.ToLower(child.Name), q) {
					out = append(out, SymbolInformation{
						Name:          child.Name,
						Kind:          child.Kind,
						ContainerName: sym.Name,
						Location:      Location{URI: uri, Range: child.SelectionRange},
					})
				}
			}
		}
	}
	return out
}
