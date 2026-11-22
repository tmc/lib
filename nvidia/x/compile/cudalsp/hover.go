package cudalsp

import (
	"fmt"
	"strings"

	"github.com/tmc/lib/nvidia/x/isa/ptx"
	"github.com/tmc/lib/nvidia/x/isa/sass"
	"github.com/tmc/lib/nvidia/x/isa/tileir"
)

// Hover returns markdown hover information at (uri, pos), or nil if none.
func (s *Snapshot) Hover(uri string, pos Position) *Hover {
	doc := s.Document(uri)
	if doc == nil {
		return nil
	}
	var sections []string

	switch doc.Language {
	case LangGo:
		if h := hoverGo(doc, pos, s); h != "" {
			sections = append(sections, h)
		}
	case LangCUDA:
		if h := hoverCUDA(doc, pos, s); h != "" {
			sections = append(sections, h)
		}
	case LangTileIR:
		if h := hoverTileIR(doc, pos); h != "" {
			sections = append(sections, h)
		}
	case LangPTX:
		if h := hoverPTX(doc, pos); h != "" {
			sections = append(sections, h)
		}
	case LangSASS:
		if h := hoverSASS(doc, pos, s); h != "" {
			sections = append(sections, h)
		}
	}

	// Append provenance-bound cudaprof/advise findings on this line.
	for _, pa := range projectedAdviceForDoc(doc, s) {
		if pa.Line != pos.Line {
			continue
		}
		share := "unmeasured"
		if pa.Item.ClassifiedShare != nil {
			rec := pa.Item.ClassifiedShare.Record()
			if rec.Number != nil {
				share = fmt.Sprintf("%.2f%% (%s)", *rec.Number, pa.Class)
			} else {
				share = fmt.Sprintf("unread (%s)", rec.Reason)
			}
		}
		sections = append(sections, fmt.Sprintf(
			"### Profile Advice `%s` `[%s]`\n- **Evidence Level:** `%s`\n- **Share:** %s\n- **Finding:** %s",
			pa.Item.Rule, pa.Class, pa.Item.EvidenceLevel, share, pa.Item.Finding,
		))
	}

	if len(sections) == 0 {
		return nil
	}
	r := lineRange(doc.Text, pos.Line)
	return &Hover{
		Contents: MarkupContent{Kind: "markdown", Value: strings.Join(sections, "\n\n---\n\n")},
		Range:    &r,
	}
}

func hoverGo(doc *Document, pos Position, snap *Snapshot) string {
	if doc.goData == nil {
		return ""
	}
	for _, li := range doc.goData.Launches {
		if li.Line != pos.Line {
			continue
		}
		var b strings.Builder
		fmt.Fprintf(&b, "### CUDA Launch `%s`\n", li.Form)
		if li.Caller != "" {
			fmt.Fprintf(&b, "- **Caller:** `%s`\n", li.Caller)
		}
		if li.Symbol != "" {
			fmt.Fprintf(&b, "- **Kernel Symbol:** `%s`\n", li.Symbol)
		}
		if li.Provenance != "" {
			fmt.Fprintf(&b, "- **Provenance:** `%s`", li.Provenance)
			if li.Digest != "" {
				fmt.Fprintf(&b, " (sha256 `%s`)", shortDigest(li.Digest))
			}
			b.WriteByte('\n')
		} else if li.Reason != "" {
			fmt.Fprintf(&b, "- **Status:** unresolved (%s)\n", li.Reason)
		}
		// Attach provenance-linked PTX contract summary if present.
		for _, link := range snap.Links {
			if link.FromURI == doc.URI && link.FromDigest == doc.SHA256 {
				if ptxDoc := snap.Docs[link.ToURI]; ptxDoc != nil && ptxDoc.SHA256 == link.ToDigest && ptxDoc.ptxData != nil {
					if ci, ok := ptxDoc.ptxData.Contracts[link.Entry]; ok && len(ci.Alignments) > 0 {
						fmt.Fprintf(&b, "- **PTX Alignment Contract:** %s\n", strings.Join(ci.Alignments, ", "))
					}
				}
			}
		}
		return strings.TrimRight(b.String(), "\n")
	}
	return ""
}

func hoverCUDA(doc *Document, pos Position, snap *Snapshot) string {
	if doc.cudaData == nil || doc.cudaData.Parsed == nil {
		return ""
	}
	line1 := pos.Line + 1
	for _, fn := range doc.cudaData.Parsed.Functions {
		if line1 < fn.Line || line1 > fn.EndLine {
			continue
		}
		var b strings.Builder
		fmt.Fprintf(&b, "### CUDA `%s %s`\n", fn.Qualifier, fn.Name)
		if fn.Signature != "" {
			fmt.Fprintf(&b, "\n```cuda\n%s\n```\n", fn.Signature)
		}
		fmt.Fprintf(&b, "- **Lines:** %d–%d\n", fn.Line, fn.EndLine)
		fmt.Fprintf(&b, "- **Frontend:** `%s`\n", doc.cudaData.Parsed.Frontend)
		fmt.Fprintf(&b, "- **Source SHA-256:** `%s`\n", shortDigest(doc.SHA256))
		for _, fact := range doc.cudaData.MatchedFacts {
			if fact.Entry == fn.Name || strings.Contains(fact.Entry, fn.Name) {
				fmt.Fprintf(&b, "- **Budget Census (%s):** block=%d smem=%dB\n", fact.Arch, fact.Block, fact.SharedMem)
				for _, pl := range fact.PTXAS {
					fmt.Fprintf(&b, "  - `%s`\n", pl)
				}
			}
		}
		// Provenance-linked PTX contract info.
		for _, link := range snap.Links {
			if link.FromURI == doc.URI && link.FromDigest == doc.SHA256 {
				if ptxDoc := snap.Docs[link.ToURI]; ptxDoc != nil && ptxDoc.SHA256 == link.ToDigest && ptxDoc.ptxData != nil {
					if ci, ok := ptxDoc.ptxData.Contracts[fn.Name]; ok {
						if len(ci.Alignments) > 0 {
							fmt.Fprintf(&b, "- **Derived Alignment:** %s\n", strings.Join(ci.Alignments, ", "))
						}
						if ci.YieldNote != "" {
							fmt.Fprintf(&b, "- **Yield:** %s\n", ci.YieldNote)
						}
					}
				}
			}
		}
		return strings.TrimRight(b.String(), "\n")
	}
	return ""
}

func hoverTileIR(doc *Document, pos Position) string {
	lineText := lineAt(doc.Text, pos.Line)
	if doc.tileirData != nil && doc.tileirData.Module != nil {
		line1 := pos.Line + 1
		for _, fn := range doc.tileirData.Module.Functions {
			if op := fn.OperationAtLine(line1); op != nil {
				var b strings.Builder
				b.WriteString(tileir.HoverInfo(op.OpCode))
				if op.Type != "" {
					fmt.Fprintf(&b, "\n\n- **Type:** `%s`", op.Type)
				}
				if op.Loc.File != "" {
					fmt.Fprintf(&b, "\n- **Source Loc:** `%s`", op.Loc.String())
				}
				for _, r := range op.Remarks {
					msg := r.Remark
					if msg == "" {
						msg = r.Reason
					}
					fmt.Fprintf(&b, "\n- **Remark (%s):** %s", r.Pass, msg)
				}
				return b.String()
			}
		}
	}
	tok := tokenAt(lineText, byteColumn(lineText, pos.Character))
	if tok != "" {
		if d := tileir.LookupDoc(tok); d != nil {
			return tileir.HoverInfo(d.OpCode)
		}
	}
	return ""
}

func hoverPTX(doc *Document, pos Position) string {
	lineText := strings.TrimSpace(lineAt(doc.Text, pos.Line))
	if lineText == "" || strings.HasPrefix(lineText, "//") {
		return ""
	}
	// Check if hovering on a .entry kernel header with derived contract.
	if doc.ptxData != nil && doc.ptxData.Module != nil {
		line1 := pos.Line + 1
		for _, k := range doc.ptxData.Module.Kernels {
			if k.StartLine == line1 {
				var b strings.Builder
				kind := ".func"
				if k.Entry {
					kind = ".entry"
				}
				fmt.Fprintf(&b, "### PTX `%s %s`\n", kind, k.Name)
				fmt.Fprintf(&b, "- **Params:** %d | **Instructions:** %d\n", len(k.Params), len(k.Instructions))
				if ci, ok := doc.ptxData.Contracts[k.Name]; ok {
					if len(ci.Alignments) > 0 {
						fmt.Fprintf(&b, "- **Derived Alignment:** %s\n", strings.Join(ci.Alignments, ", "))
					}
					if len(ci.Reads) > 0 || len(ci.Writes) > 0 {
						fmt.Fprintf(&b, "- **Derived Access:** reads=%v writes=%v\n", ci.Reads, ci.Writes)
					}
					if ci.YieldNote != "" {
						fmt.Fprintf(&b, "- **Yield:** %s\n", ci.YieldNote)
					}
				}
				return strings.TrimRight(b.String(), "\n")
			}
		}
	}

	tok := tokenAt(lineAt(doc.Text, pos.Line), byteColumn(lineAt(doc.Text, pos.Line), pos.Character))
	if tok != "" {
		if d := ptx.LookupDoc(tok); d != nil {
			h := &ptx.HoverInfo{Opcode: d.Name, Mnemonic: d.Name, Doc: d, MinPTX: d.MinPTX, MinTarget: d.MinTarget}
			return strings.TrimRight(h.Markdown(), "\n")
		}
	}
	if info := ptx.Explain(lineText); info != nil && (info.Doc != nil || len(info.Modifiers) > 0) {
		return strings.TrimRight(info.Markdown(), "\n")
	}
	return ""
}

func hoverSASS(doc *Document, pos Position, snap *Snapshot) string {
	if doc.sassData == nil {
		return ""
	}
	ref, ok := doc.sassData.PCByLine[pos.Line]
	if !ok {
		return ""
	}
	inst := ref.Inst
	var b strings.Builder
	fmt.Fprintf(&b, "### SASS `%s` at `0x%04x`\n", inst.Opcode, inst.Address)
	fmt.Fprintf(&b, "- **Function:** `%s`\n", ref.Func.Name)
	fmt.Fprintf(&b, "- **Role:** `%s`\n", sass.ClassifyRole(inst.Opcode))
	if inst.Predicate != "" {
		fmt.Fprintf(&b, "- **Predicate:** `%s`\n", inst.Predicate)
	}
	if inst.LiveGPR > 0 || inst.LiveUGPR > 0 {
		fmt.Fprintf(&b, "- **Live Pressure:** GPR=%d Pred=%d UGPR=%d UPred=%d\n", inst.LiveGPR, inst.LivePred, inst.LiveUGPR, inst.LiveUPred)
	}
	if inst.SourceFile != "" && inst.SourceLine > 0 {
		fmt.Fprintf(&b, "- **Source LineInfo:** `%s:%d`\n", inst.SourceFile, inst.SourceLine)
	}
	if inst.PTXLine > 0 {
		fmt.Fprintf(&b, "- **PTX Line:** `%d`\n", inst.PTXLine)
	}
	// Static occupancy calculation only when CUBIN resource metadata + arch are known.
	arch := doc.sassData.Disassembly.Target
	if arch == "" {
		arch = snap.Options.TargetArch
	}
	occReported := false
	for _, r := range doc.CubinResources {
		if r.Name == ref.Func.Name && arch != "" {
			threads := snap.Options.BlockDims[0]
			if threads <= 0 {
				threads = 256
			}
			if rep, err := r.Calculate(arch, threads, 0); err == nil && rep.Available {
				fmt.Fprintf(&b, "- **Theoretical Occupancy (%s, %d threads):** %.1f%% (%d/%d warps, limit=%s) `[modeled]`\n",
					rep.Architecture, threads, rep.Occupancy*100, rep.TheoreticalWarps, rep.MaxWarps, rep.LimitingFactor)
				occReported = true
			}
			break
		}
	}
	if !occReported {
		b.WriteString("- **Occupancy:** unmeasured (no compiled cubin resource metadata attached)\n")
	}
	return strings.TrimRight(b.String(), "\n")
}
