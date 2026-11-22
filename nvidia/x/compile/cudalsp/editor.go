package cudalsp

import (
	"bytes"
	"fmt"
	"strings"

	"github.com/tmc/lib/nvidia/x/isa/ptx"
	"github.com/tmc/lib/nvidia/x/isa/ptx/ptxast"
	"github.com/tmc/lib/nvidia/x/isa/sass"
	"github.com/tmc/lib/nvidia/x/isa/tileir"
)

// InlayHints returns inline contract, resource, and evidence-tagged profile
// hints overlapping r.
func (s *Snapshot) InlayHints(uri string, r Range) []InlayHint {
	doc := s.Document(uri)
	if doc == nil {
		return nil
	}
	inRange := func(line int) bool {
		if r.End.Line == 0 && r.End.Character == 0 && r.Start.Line == 0 && r.Start.Character == 0 {
			return true
		}
		return line >= r.Start.Line && line <= r.End.Line
	}

	var hints []InlayHint
	switch doc.Language {
	case LangPTX:
		if doc.ptxData != nil && doc.ptxData.Module != nil {
			for _, k := range doc.ptxData.Module.Kernels {
				line := max(0, k.StartLine-1)
				if !inRange(line) {
					continue
				}
				if ci, ok := doc.ptxData.Contracts[k.Name]; ok && len(ci.Alignments) > 0 {
					hints = append(hints, InlayHint{
						Position:    Position{Line: line, Character: lineWidth(doc.Text, line)},
						Label:       "align: " + strings.Join(ci.Alignments, ", "),
						Kind:        InlayHintType,
						PaddingLeft: true,
					})
				}
			}
		}
	case LangCUDA:
		if doc.cudaData != nil && doc.cudaData.Parsed != nil {
			for _, fn := range doc.cudaData.Parsed.Functions {
				line := max(0, fn.Line-1)
				if !inRange(line) {
					continue
				}
				for _, fact := range doc.cudaData.MatchedFacts {
					if fact.Entry == fn.Name {
						hints = append(hints, InlayHint{
							Position:    Position{Line: line, Character: lineWidth(doc.Text, line)},
							Label:       fmt.Sprintf("budget(%s): block=%d smem=%dB", fact.Arch, fact.Block, fact.SharedMem),
							Kind:        InlayHintType,
							PaddingLeft: true,
						})
					}
				}
			}
		}
	case LangGo:
		if doc.goData != nil {
			for _, li := range doc.goData.Launches {
				if !inRange(li.Line) {
					continue
				}
				label := "kernel: unresolved"
				if li.Symbol != "" && li.Provenance != "" {
					label = fmt.Sprintf("kernel: %s (%s)", li.Symbol, li.Provenance)
				}
				hints = append(hints, InlayHint{
					Position:    Position{Line: li.Line, Character: li.EndColumn},
					Label:       label,
					Kind:        InlayHintParameter,
					PaddingLeft: true,
				})
			}
		}
	}

	for _, pa := range projectedAdviceForDoc(doc, s) {
		if !inRange(pa.Line) {
			continue
		}
		label := fmt.Sprintf("[%s] %s", pa.Class, pa.Item.Rule)
		if pa.Item.ClassifiedShare != nil {
			if rec := pa.Item.ClassifiedShare.Record(); rec.Number != nil {
				label = fmt.Sprintf("[%s %.1f%%] %s", pa.Class, *rec.Number, pa.Item.Rule)
			}
		}
		hints = append(hints, InlayHint{
			Position:    Position{Line: pa.Line, Character: lineWidth(doc.Text, pa.Line)},
			Label:       label,
			Kind:        InlayHintType,
			PaddingLeft: true,
			Tooltip:     &MarkupContent{Kind: "markdown", Value: pa.Item.Finding},
		})
	}
	return hints
}

// CodeLenses returns actionable code lenses for launch sites and GPU kernels.
func (s *Snapshot) CodeLenses(uri string) []CodeLens {
	doc := s.Document(uri)
	if doc == nil {
		return nil
	}
	var lenses []CodeLens
	addKernelLenses := func(line int, name string) {
		r := lineRange(doc.Text, line)
		lenses = append(lenses,
			CodeLens{
				Range: r,
				Command: &Command{
					Title:     "Correlate Layers",
					Command:   "cudalsp.correlate",
					Arguments: []any{CorrelateParams{URI: uri, Line: line, Column: 0}},
				},
			},
			CodeLens{
				Range: r,
				Command: &Command{
					Title:     "Export Bundle",
					Command:   "cudalsp.exportBundle",
					Arguments: []any{ExportBundleParams{Scope: name, URI: uri}},
				},
			},
		)
	}
	switch doc.Language {
	case LangGo:
		if doc.goData != nil {
			for _, li := range doc.goData.Launches {
				addKernelLenses(li.Line, li.Symbol)
			}
		}
	case LangCUDA:
		if doc.cudaData != nil && doc.cudaData.Parsed != nil {
			for _, fn := range doc.cudaData.Parsed.Functions {
				if fn.Entry {
					addKernelLenses(max(0, fn.Line-1), fn.Name)
				}
			}
		}
	case LangTileIR:
		if doc.tileirData != nil && doc.tileirData.Module != nil {
			for _, fn := range doc.tileirData.Module.Functions {
				addKernelLenses(max(0, fn.StartLine-1), fn.Name)
			}
		}
	case LangPTX:
		if doc.ptxData != nil && doc.ptxData.Module != nil {
			for _, k := range doc.ptxData.Module.Kernels {
				if k.Entry {
					addKernelLenses(max(0, k.StartLine-1), k.Name)
				}
			}
		}
	case LangSASS:
		if doc.sassData != nil && doc.sassData.Disassembly != nil {
			for _, fn := range doc.sassData.Disassembly.Functions {
				line := 0
				if len(fn.Instructions) > 0 {
					line = doc.sassData.lineFor(fn.Name, fn.Instructions[0].Address)
				}
				addKernelLenses(line, fn.Name)
			}
		}
	}
	return lenses
}

// Completion returns language-aware ISA, opcode, register, and keyword items.
func (s *Snapshot) Completion(uri string, pos Position) *CompletionList {
	doc := s.Document(uri)
	if doc == nil {
		return &CompletionList{}
	}
	prefix := strings.ToLower(prefixAt(lineAt(doc.Text, pos.Line), byteColumn(lineAt(doc.Text, pos.Line), pos.Character)))
	var items []CompletionItem

	switch doc.Language {
	case LangPTX:
		for _, d := range ptx.AllDocs() {
			if prefix != "" && !strings.Contains(strings.ToLower(d.Name), prefix) {
				continue
			}
			kind := CompletionKeyword
			switch d.Kind {
			case ptx.DocKindInstruction:
				kind = CompletionOperator
			case ptx.DocKindRegister:
				kind = CompletionVariable
			}
			items = append(items, CompletionItem{
				Label:         d.Name,
				Kind:          kind,
				Detail:        string(d.Kind),
				Documentation: &MarkupContent{Kind: "markdown", Value: d.Summary},
			})
			if len(items) >= 64 {
				break
			}
		}
	case LangTileIR:
		tileOps := []string{
			"cuda_tile.make_tensor_view", "cuda_tile.make_partition_view",
			"cuda_tile.load_view_tko", "cuda_tile.store_view_tko",
			"cuda_tile.load_ptr_tko", "cuda_tile.atomic_cas_tko",
			"cuda_tile.atomic_rmw_tko", "cuda_tile.mmaf", "cuda_tile.mmai",
			"cuda_tile.addf", "cuda_tile.mulf", "cuda_tile.fma",
			"cuda_tile.reshape", "cuda_tile.permute", "cuda_tile.broadcast",
			"cuda_tile.reduce", "cuda_tile.scan", "cuda_tile.select",
			"cuda_tile.cmpf", "cuda_tile.cmpi", "cuda_tile.constant",
			"cuda_tile.make_token", "cuda_tile.join_tokens",
			"cuda_tile.for", "cuda_tile.if", "cuda_tile.return",
			"cuda_tile.get_tile_block_id", "cuda_tile.iota",
		}
		for _, op := range tileOps {
			if prefix != "" && !strings.Contains(strings.ToLower(op), prefix) {
				continue
			}
			detail := "Tile IR op"
			docText := ""
			if d := tileir.LookupDoc(op); d != nil {
				detail = d.Category.String()
				docText = d.Summary
			}
			items = append(items, CompletionItem{
				Label:         op,
				Kind:          CompletionFunction,
				Detail:        detail,
				Documentation: &MarkupContent{Kind: "markdown", Value: docText},
			})
		}
	case LangCUDA:
		cudaKeywords := []struct{ label, detail string }{
			{"__global__", "CUDA kernel entry qualifier"},
			{"__device__", "CUDA device function qualifier"},
			{"__host__", "CUDA host function qualifier"},
			{"__shared__", "CTA shared memory qualifier"},
			{"__constant__", "Constant memory qualifier"},
			{"__syncthreads()", "Whole-CTA execution barrier"},
			{"__syncwarp()", "Warp-level barrier"},
			{"threadIdx.x", "Thread X index within CTA"},
			{"blockIdx.x", "Block X index within grid"},
			{"blockDim.x", "Threads per CTA along X"},
			{"gridDim.x", "CTAs per grid along X"},
		}
		for _, kw := range cudaKeywords {
			if prefix != "" && !strings.Contains(strings.ToLower(kw.label), prefix) {
				continue
			}
			items = append(items, CompletionItem{
				Label:  kw.label,
				Kind:   CompletionKeyword,
				Detail: kw.detail,
			})
		}
	case LangSASS:
		sassOps := []string{"FFMA", "FADD", "FMUL", "IADD3", "IMAD", "LDG", "STG", "LDS", "STS", "BAR.SYNC", "BRA", "ISETP", "S2R", "MOV", "EXIT"}
		for _, op := range sassOps {
			if prefix != "" && !strings.Contains(strings.ToLower(op), prefix) {
				continue
			}
			items = append(items, CompletionItem{
				Label:  op,
				Kind:   CompletionOperator,
				Detail: string(sass.ClassifyRole(op)),
			})
		}
	}

	return &CompletionList{Items: items}
}

// Format formats PTX (via ptxast.Print) and Tile IR (via tileir.Module.String).
func (s *Snapshot) Format(uri string) ([]TextEdit, error) {
	doc := s.Document(uri)
	if doc == nil {
		return nil, fmt.Errorf("cudalsp: document not open: %s", uri)
	}
	var formatted string
	switch doc.Language {
	case LangPTX:
		m, err := ptxast.ParseString(doc.Text)
		if err != nil {
			return nil, fmt.Errorf("cudalsp: format ptx: %w", err)
		}
		var b bytes.Buffer
		if err := ptxast.Print(&b, m); err != nil {
			return nil, fmt.Errorf("cudalsp: print ptx: %w", err)
		}
		formatted = b.String()
	case LangTileIR:
		m, err := tileir.ParseString(doc.Text)
		if err != nil {
			return nil, fmt.Errorf("cudalsp: format tileir: %w", err)
		}
		if diags := tileIRSyntaxDiagnostics(doc, m); len(diags) != 0 {
			return nil, fmt.Errorf("cudalsp: format tileir: %s", diags[0].Message)
		}
		formatted = m.String()
		check, err := tileir.ParseString(formatted)
		if err != nil || len(check.Functions) != len(m.Functions) {
			return nil, fmt.Errorf("cudalsp: format tileir: formatted functions do not round-trip")
		}
	default:
		return nil, nil
	}
	if formatted == doc.Text {
		return nil, nil
	}
	return []TextEdit{{
		Range:   fullDocumentRange(doc.Text),
		NewText: formatted,
	}}, nil
}

// CodeActions returns quick fixes and inspection actions for uri and range r.
func (s *Snapshot) CodeActions(uri string, r Range) []CodeAction {
	doc := s.Document(uri)
	if doc == nil {
		return nil
	}
	var actions []CodeAction
	if doc.Language == LangPTX || doc.Language == LangTileIR {
		if edits, err := s.Format(uri); err == nil && len(edits) > 0 {
			actions = append(actions, CodeAction{
				Title: fmt.Sprintf("Format %s document", doc.Language),
				Kind:  "source.formatDocument",
				Edit:  &WorkspaceEdit{Changes: map[string][]TextEdit{uri: edits}},
			})
		}
	}
	actions = append(actions,
		CodeAction{
			Title: "Correlate across GPU layers",
			Kind:  "refactor.inspect",
			Command: &Command{
				Title:     "Correlate Layers",
				Command:   "cudalsp.correlate",
				Arguments: []any{CorrelateParams{URI: uri, Line: r.Start.Line, Column: r.Start.Character}},
			},
		},
		CodeAction{
			Title: "Export kernel bundle",
			Kind:  "source.exportBundle",
			Command: &Command{
				Title:     "Export Bundle",
				Command:   "cudalsp.exportBundle",
				Arguments: []any{ExportBundleParams{URI: uri}},
			},
		},
	)
	return actions
}
