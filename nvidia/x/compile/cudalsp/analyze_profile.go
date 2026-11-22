package cudalsp

import (
	"fmt"
	"strings"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof/advise"
	"github.com/tmc/lib/nvidia/x/obs/diag/obsevidence"
)

type projectedAdvice struct {
	Profile *AttachedProfile
	Item    advise.Item
	Line    int // 0-based
	Class   obsevidence.Class
}

func evidenceClassOf(item advise.Item) obsevidence.Class {
	if item.ClassifiedShare != nil {
		cls := item.ClassifiedShare.Record().Class
		if cls == obsevidence.Unread {
			return "unread"
		}
		return cls
	}
	switch item.EvidenceLevel {
	case advise.EvidenceObserved:
		return obsevidence.EvidenceMeasured
	case advise.EvidenceSuspected:
		return obsevidence.Inferred
	case advise.EvidenceUnmeasured:
		return "unread"
	default:
		return "unread"
	}
}

func profileMatchesDoc(p *AttachedProfile, doc *Document, snap *Snapshot) bool {
	if p == nil || doc == nil {
		return false
	}
	if p.Provenance.ArtifactDigest != "" {
		digestOK := strings.EqualFold(p.Provenance.ArtifactDigest, doc.SHA256) ||
			digestsLinked(snap, doc.SHA256, p.Provenance.ArtifactDigest)
		if !digestOK {
			return false
		}
		if p.Provenance.TargetURI != "" && p.Provenance.TargetURI != doc.URI {
			return digestsLinked(snap, doc.SHA256, p.Provenance.ArtifactDigest)
		}
		return true
	}
	return p.Provenance.TargetURI != "" && p.Provenance.TargetURI == doc.URI
}

func itemMatchesDoc(p *AttachedProfile, item advise.Item, doc *Document, snap *Snapshot) bool {
	if profileMatchesDoc(p, doc, snap) {
		return true
	}
	if item.ClassifiedShare != nil {
		id := item.ClassifiedShare.Record().Source.Identity
		if id.ArtifactDigest != "" {
			if strings.EqualFold(id.ArtifactDigest, doc.SHA256) || digestsLinked(snap, doc.SHA256, id.ArtifactDigest) {
				return true
			}
		}
	}
	return false
}

func digestsLinked(snap *Snapshot, digestA, digestB string) bool {
	a := strings.ToLower(digestA)
	b := strings.ToLower(digestB)
	if a == "" || b == "" {
		return false
	}
	if a == b {
		return true
	}
	visited := map[string]bool{a: true}
	queue := []string{a}
	for len(queue) > 0 {
		cur := queue[0]
		queue = queue[1:]
		for _, link := range snap.Links {
			var next string
			if link.FromDigest == cur {
				next = link.ToDigest
			} else if link.ToDigest == cur {
				next = link.FromDigest
			}
			if next == "" || visited[next] {
				continue
			}
			if next == b {
				return true
			}
			visited[next] = true
			queue = append(queue, next)
		}
	}
	return false
}

func projectedAdviceForDoc(doc *Document, snap *Snapshot) []projectedAdvice {
	if doc == nil || snap == nil || len(snap.Profiles) == 0 {
		return nil
	}
	var out []projectedAdvice
	for _, p := range snap.Profiles {
		if p == nil || p.Report == nil {
			continue
		}
		for _, item := range p.Report.Items {
			if !itemMatchesDoc(p, item, doc, snap) {
				continue
			}
			line, ok := resolveAdviceLine(doc, item)
			if !ok {
				continue
			}
			out = append(out, projectedAdvice{
				Profile: p,
				Item:    item,
				Line:    line,
				Class:   evidenceClassOf(item),
			})
		}
	}
	return out
}

func resolveAdviceLine(doc *Document, item advise.Item) (int, bool) {
	loc := item.Location
	switch doc.Language {
	case LangSASS:
		if doc.sassData != nil {
			if loc.PC > 0 {
				if loc.Kernel != "" {
					if m := doc.sassData.LineByPC[loc.Kernel]; m != nil {
						if l, ok := m[loc.PC]; ok {
							return l, true
						}
					}
				}
				for _, m := range doc.sassData.LineByPC {
					if l, ok := m[loc.PC]; ok {
						return l, true
					}
				}
			}
			if loc.Kernel != "" {
				if fn := doc.sassData.Disassembly.Function(loc.Kernel); fn != nil && len(fn.Instructions) > 0 {
					return doc.sassData.lineFor(fn.Name, fn.Instructions[0].Address), true
				}
			}
		}
	case LangPTX:
		if doc.ptxData != nil && doc.ptxData.Module != nil {
			if loc.Kernel != "" {
				if k := doc.ptxData.Module.Kernel(loc.Kernel); k != nil {
					if loc.File != "" && loc.Line > 0 {
						for _, in := range k.Instructions {
							if sameBase(in.Loc.File, loc.File) && in.Loc.Line == loc.Line {
								return max(0, in.Line-1), true
							}
						}
					}
					return max(0, k.StartLine-1), true
				}
			}
		}
	case LangCUDA:
		if loc.File != "" && loc.Line > 0 && sameBase(doc.Path, loc.File) {
			return max(0, loc.Line-1), true
		}
		if doc.cudaData != nil && doc.cudaData.Parsed != nil && loc.Kernel != "" {
			for _, fn := range doc.cudaData.Parsed.Functions {
				if fn.Name == loc.Kernel {
					return max(0, fn.Line-1), true
				}
			}
		}
	case LangGo:
		if loc.File != "" && loc.Line > 0 && sameBase(doc.Path, loc.File) {
			return max(0, loc.Line-1), true
		}
		if doc.goData != nil && loc.Kernel != "" {
			for _, l := range doc.goData.Launches {
				if l.Symbol == loc.Kernel {
					return l.Line, true
				}
			}
		}
	case LangTileIR:
		if doc.tileirData != nil && doc.tileirData.Module != nil && loc.Kernel != "" {
			if fn := doc.tileirData.Module.FindFunction(loc.Kernel); fn != nil {
				return max(0, fn.StartLine-1), true
			}
		}
	}
	if loc.Line > 0 && (loc.File == "" || sameBase(doc.Path, loc.File)) {
		return max(0, loc.Line-1), true
	}
	return 0, true
}

func projectProfileDiagnostics(doc *Document, snap *Snapshot) {
	for _, pa := range projectedAdviceForDoc(doc, snap) {
		sev := SeverityInformation
		switch pa.Item.Severity {
		case advise.SeverityReadFirst:
			sev = SeverityWarning
		case advise.SeverityCost:
			sev = SeverityInformation
		case advise.SeverityContext:
			sev = SeverityHint
		}
		msg := fmt.Sprintf("[%s] %s: %s", pa.Class, pa.Item.Rule, pa.Item.Finding)
		if pa.Item.ActionableRecommendation != "" {
			msg += " — " + pa.Item.ActionableRecommendation
		}
		doc.Diagnostics = append(doc.Diagnostics, Diagnostic{
			Range:    lineRange(doc.Text, pa.Line),
			Severity: sev,
			Code:     pa.Item.Rule,
			Source:   "cudalsp/cudaprof",
			Message:  msg,
			Data: map[string]any{
				"evidence_class": string(pa.Class),
				"evidence_level": string(pa.Item.EvidenceLevel),
				"profile_uri":    pa.Profile.VirtualURI,
			},
		})
	}
}
