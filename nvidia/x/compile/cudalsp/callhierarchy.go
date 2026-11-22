package cudalsp

import (
	"strings"
)

// PrepareCallHierarchy resolves a CallHierarchyItem at (uri, pos).
func (s *Snapshot) PrepareCallHierarchy(uri string, pos Position) []CallHierarchyItem {
	doc := s.Document(uri)
	if doc == nil {
		return nil
	}
	for _, sym := range s.DocumentSymbols(uri) {
		if pos.Line >= sym.Range.Start.Line && pos.Line <= sym.Range.End.Line {
			return []CallHierarchyItem{{
				Name:           sym.Name,
				Kind:           sym.Kind,
				Detail:         string(doc.Language),
				URI:            uri,
				Range:          sym.Range,
				SelectionRange: sym.SelectionRange,
			}}
		}
	}
	return nil
}

// OutgoingCalls returns provenance-verified outgoing calls from item (including
// Go host function -> GPU kernel entries and device-to-device calls).
func (s *Snapshot) OutgoingCalls(item CallHierarchyItem) []CallHierarchyOutgoingCall {
	doc := s.Document(item.URI)
	if doc == nil {
		return nil
	}
	var out []CallHierarchyOutgoingCall

	switch doc.Language {
	case LangGo:
		if doc.goData != nil {
			for _, li := range doc.goData.Launches {
				if li.Line < item.Range.Start.Line || li.Line > item.Range.End.Line {
					continue
				}
				corr := s.Correlate(doc.URI, Position{Line: li.Line, Character: li.Column})
				for _, site := range append(append(append(corr.CUDA, corr.TileIR...), corr.PTX...), corr.SASS...) {
					out = append(out, CallHierarchyOutgoingCall{
						To: CallHierarchyItem{
							Name:           site.Symbol,
							Kind:           SymbolKindFunction,
							Detail:         site.Layer,
							URI:            site.URI,
							Range:          site.Range,
							SelectionRange: site.Range,
						},
						FromRanges: []Range{{
							Start: Position{Line: li.Line, Character: li.Column},
							End:   Position{Line: li.Line, Character: li.EndColumn},
						}},
					})
				}
			}
		}
	case LangCUDA:
		if doc.cudaData != nil && doc.cudaData.Parsed != nil {
			for _, fn := range doc.cudaData.Parsed.Functions {
				if fn.Name != item.Name {
					continue
				}
				for _, c := range fn.Calls {
					for _, target := range doc.cudaData.Parsed.Functions {
						if target.Name == c.Callee {
							r := lineRange(doc.Text, max(0, target.Line-1))
							out = append(out, CallHierarchyOutgoingCall{
								To: CallHierarchyItem{
									Name:           target.Name,
									Kind:           SymbolKindFunction,
									Detail:         "cuda",
									URI:            doc.URI,
									Range:          r,
									SelectionRange: r,
								},
								FromRanges: []Range{lineRange(doc.Text, max(0, c.Line-1))},
							})
						}
					}
				}
			}
		}
	case LangPTX:
		if doc.ptxData != nil && doc.ptxData.Module != nil {
			if k := doc.ptxData.Module.Kernel(item.Name); k != nil {
				for _, ins := range k.Instructions {
					if ins.Mnemonic != "call" {
						continue
					}
					for _, target := range doc.ptxData.Module.Kernels {
						if target.Name != k.Name && strings.Contains(ins.Operands, target.Name) {
							r := lineRange(doc.Text, max(0, target.StartLine-1))
							out = append(out, CallHierarchyOutgoingCall{
								To: CallHierarchyItem{
									Name:           target.Name,
									Kind:           SymbolKindFunction,
									Detail:         "ptx",
									URI:            doc.URI,
									Range:          r,
									SelectionRange: r,
								},
								FromRanges: []Range{lineRange(doc.Text, max(0, ins.Line-1))},
							})
						}
					}
				}
			}
		}
	}
	return out
}

// IncomingCalls returns provenance-verified callers of item (such as Go launch
// sites invoking a GPU kernel, or CUDA/PTX callers of a device function).
func (s *Snapshot) IncomingCalls(item CallHierarchyItem) []CallHierarchyIncomingCall {
	var out []CallHierarchyIncomingCall
	for _, uri := range s.URIs() {
		for _, sym := range s.DocumentSymbols(uri) {
			caller := CallHierarchyItem{
				Name:           sym.Name,
				Kind:           sym.Kind,
				Detail:         string(s.Docs[uri].Language),
				URI:            uri,
				Range:          sym.Range,
				SelectionRange: sym.SelectionRange,
			}
			for _, call := range s.OutgoingCalls(caller) {
				if call.To.URI == item.URI && call.To.Name == item.Name {
					out = append(out, CallHierarchyIncomingCall{
						From:       caller,
						FromRanges: call.FromRanges,
					})
				}
			}
		}
	}
	return out
}
