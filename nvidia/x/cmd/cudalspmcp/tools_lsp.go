package main

import (
	"context"
	"fmt"
	"strings"

	"github.com/modelcontextprotocol/go-sdk/mcp"
	"github.com/tmc/lib/nvidia/x/compile/cudalsp"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/advise"
	"github.com/tmc/lib/nvidia/x/obs/diag/obsevidence"
)

type lspDiagnosticsInput struct {
	Path string `json:"path,omitempty"`
}

type lspDiagnosticsOutput struct {
	Rev               uint64                          `json:"rev"`
	DiagnosticsByPath map[string][]cudalsp.Diagnostic `json:"diagnostics_by_path"`
	TotalDiagnostics  int                             `json:"total_diagnostics"`
	ErrorCount        int                             `json:"error_count"`
	WarningCount      int                             `json:"warning_count"`
}

type lspPosInput struct {
	Path string `json:"path"`
	Line int    `json:"line" jsonschema:"0-based LSP line"`
	Col  int    `json:"col" jsonschema:"0-based LSP column"`
}

type lspHoverOutput struct {
	Path     string         `json:"path"`
	Line     int            `json:"line"`
	Col      int            `json:"col"`
	Found    bool           `json:"found"`
	Contents string         `json:"contents,omitempty"`
	Range    *cudalsp.Range `json:"range,omitempty"`
}

type lspProfileAdviseInput struct {
	Path   string `json:"path,omitempty"`
	Kernel string `json:"kernel,omitempty"`
}

type profileSummary struct {
	ID         string                    `json:"id"`
	Name       string                    `json:"name"`
	VirtualURI string                    `json:"virtual_uri"`
	SHA256     string                    `json:"sha256"`
	Provenance cudalsp.ProfileProvenance `json:"provenance"`
	ItemCount  int                       `json:"item_count"`
}

type profileAdviseItem struct {
	ProfileID                string                    `json:"profile_id"`
	Provenance               cudalsp.ProfileProvenance `json:"provenance"`
	Rule                     string                    `json:"rule"`
	Severity                 advise.Severity           `json:"severity"`
	Category                 advise.Category           `json:"category"`
	EvidenceLevel            advise.EvidenceLevel      `json:"evidence_level"`
	EvidenceClass            string                    `json:"evidence_class"`
	Share                    *float64                  `json:"share,omitempty"`
	ShareUnit                string                    `json:"share_unit,omitempty"`
	Location                 advise.Location           `json:"location"`
	Finding                  string                    `json:"finding"`
	ActionableRecommendation string                    `json:"actionable_recommendation"`
}

type lspProfileAdviseOutput struct {
	Attached   bool                `json:"attached"`
	Profiles   []profileSummary    `json:"profiles"`
	Items      []profileAdviseItem `json:"items"`
	Unmeasured []string            `json:"unmeasured,omitempty"`
}

func (h *harness) registerLSPTools(s *mcp.Server) {
	mcp.AddTool(s, &mcp.Tool{
		Name:        "lsp_link_artifacts",
		Description: "Register explicit SHA-256 provenance between two workspace artifacts. Use VFS paths and digests from vfs_list.",
	}, h.handleLSPLinkArtifacts)

	mcp.AddTool(s, &mcp.Tool{
		Name:        "lsp_diagnostics",
		Description: "Return cudalsp diagnostics for a virtual path (or all open workspace paths when path is empty) across Go, CUDA, TileIR, PTX, SASS, and cudaprof/advise.",
	}, h.handleLSPDiagnostics)

	mcp.AddTool(s, &mcp.Tool{
		Name:        "lsp_hover",
		Description: "Return markdown hover information at (path, line, col) using 0-based LSP line and column coordinates.",
	}, h.handleLSPHover)

	mcp.AddTool(s, &mcp.Tool{
		Name:        "lsp_correlate",
		Description: "Return provenance-verified cross-layer correlation across Go, CUDA, TileIR, PTX, SASS, and cudaprof at (path, line, col) using 0-based LSP coordinates.",
	}, h.handleLSPCorrelate)

	mcp.AddTool(s, &mcp.Tool{
		Name:        "lsp_profile_advise",
		Description: "Return ValidateEvidence()-verified cudaprof/advise findings attached with provenance, optionally filtered by virtual path or kernel name.",
	}, h.handleLSPProfileAdvise)
}

func (h *harness) handleLSPDiagnostics(_ context.Context, _ *mcp.CallToolRequest, q lspDiagnosticsInput) (*mcp.CallToolResult, any, error) {
	h.mu.Lock()
	defer h.mu.Unlock()

	snap := h.engine.Snapshot()
	out := collectDiagnostics(snap, h.vfs.Rev(), q.Path)
	if q.Path != "" {
		uri := vfsURI(q.Path)
		if snap.Document(uri) == nil {
			return toolJSON(nil, true, fmt.Errorf("lsp_diagnostics: document %q not found in workspace", q.Path))
		}
	}
	return toolJSON(out, false, nil)
}

func collectDiagnostics(snap *cudalsp.Snapshot, rev uint64, filterPath string) lspDiagnosticsOutput {
	out := lspDiagnosticsOutput{
		Rev:               rev,
		DiagnosticsByPath: make(map[string][]cudalsp.Diagnostic),
	}
	var uris []string
	if strings.TrimSpace(filterPath) != "" {
		uris = []string{vfsURI(filterPath)}
	} else {
		uris = snap.URIs()
	}
	for _, uri := range uris {
		if snap.Document(uri) == nil {
			continue
		}
		diags := snap.Diagnostics(uri)
		if diags == nil {
			diags = []cudalsp.Diagnostic{}
		}
		vp := uriToVFSPath(uri)
		out.DiagnosticsByPath[vp] = diags
		out.TotalDiagnostics += len(diags)
		for _, d := range diags {
			switch d.Severity {
			case cudalsp.SeverityError:
				out.ErrorCount++
			case cudalsp.SeverityWarning:
				out.WarningCount++
			}
		}
	}
	return out
}

func (h *harness) handleLSPHover(_ context.Context, _ *mcp.CallToolRequest, q lspPosInput) (*mcp.CallToolResult, any, error) {
	h.mu.Lock()
	defer h.mu.Unlock()

	if strings.TrimSpace(q.Path) == "" {
		return toolJSON(nil, true, fmt.Errorf("lsp_hover: path is required"))
	}
	uri := vfsURI(q.Path)
	snap := h.engine.Snapshot()
	if snap.Document(uri) == nil {
		return toolJSON(nil, true, fmt.Errorf("lsp_hover: document %q not found in workspace", q.Path))
	}
	pos := cudalsp.Position{Line: max(0, q.Line), Character: max(0, q.Col)}
	hov := snap.Hover(uri, pos)
	if hov == nil {
		return toolJSON(lspHoverOutput{
			Path:  uriToVFSPath(uri),
			Line:  pos.Line,
			Col:   pos.Character,
			Found: false,
		}, false, nil)
	}
	return toolJSON(lspHoverOutput{
		Path:     uriToVFSPath(uri),
		Line:     pos.Line,
		Col:      pos.Character,
		Found:    true,
		Contents: hov.Contents.Value,
		Range:    hov.Range,
	}, false, nil)
}

func (h *harness) handleLSPCorrelate(_ context.Context, _ *mcp.CallToolRequest, q lspPosInput) (*mcp.CallToolResult, any, error) {
	h.mu.Lock()
	defer h.mu.Unlock()

	if strings.TrimSpace(q.Path) == "" {
		return toolJSON(nil, true, fmt.Errorf("lsp_correlate: path is required"))
	}
	uri := vfsURI(q.Path)
	pos := cudalsp.Position{Line: max(0, q.Line), Character: max(0, q.Col)}
	res := h.engine.Snapshot().Correlate(uri, pos)
	return toolJSON(res, false, nil)
}

func (h *harness) handleLSPProfileAdvise(_ context.Context, _ *mcp.CallToolRequest, q lspProfileAdviseInput) (*mcp.CallToolResult, any, error) {
	h.mu.Lock()
	defer h.mu.Unlock()

	snap := h.engine.Snapshot()
	out := lspProfileAdviseOutput{
		Attached: len(snap.Profiles) > 0,
		Profiles: []profileSummary{},
		Items:    []profileAdviseItem{},
	}
	if len(snap.Profiles) == 0 {
		out.Unmeasured = []string{"profile timing", "hardware counters (no cudaprof/advise report attached)"}
		return toolJSON(out, false, nil)
	}

	var filterDoc *cudalsp.Document
	if strings.TrimSpace(q.Path) != "" {
		filterDoc = snap.Document(vfsURI(q.Path))
		if filterDoc == nil {
			return toolJSON(nil, true, fmt.Errorf("lsp_profile_advise: document %q not found in workspace", q.Path))
		}
	}

	for _, p := range snap.Profiles {
		if p == nil || p.Report == nil {
			continue
		}
		out.Profiles = append(out.Profiles, profileSummary{
			ID:         p.ID,
			Name:       p.Name,
			VirtualURI: p.VirtualURI,
			SHA256:     p.SHA256,
			Provenance: p.Provenance,
			ItemCount:  len(p.Report.Items),
		})
		for _, item := range p.Report.Items {
			if q.Kernel != "" && item.Location.Kernel != q.Kernel {
				continue
			}
			if filterDoc != nil && !profileItemMatchesDoc(p, item, filterDoc) {
				continue
			}
			cls := adviseEvidenceClass(item)
			pi := profileAdviseItem{
				ProfileID:                p.ID,
				Provenance:               p.Provenance,
				Rule:                     item.Rule,
				Severity:                 item.Severity,
				Category:                 item.Category,
				EvidenceLevel:            item.EvidenceLevel,
				EvidenceClass:            cls,
				Location:                 item.Location,
				Finding:                  item.Finding,
				ActionableRecommendation: item.ActionableRecommendation,
			}
			if item.ClassifiedShare != nil {
				rec := item.ClassifiedShare.Record()
				if rec.Number != nil {
					v := *rec.Number
					pi.Share = &v
					pi.ShareUnit = rec.Unit
				}
			}
			out.Items = append(out.Items, pi)
		}
	}
	return toolJSON(out, false, nil)
}

func profileItemMatchesDoc(p *cudalsp.AttachedProfile, item advise.Item, doc *cudalsp.Document) bool {
	if p == nil || doc == nil {
		return false
	}
	if p.Provenance.ArtifactDigest != "" {
		if !strings.EqualFold(p.Provenance.ArtifactDigest, doc.SHA256) {
			return false
		}
		if p.Provenance.TargetURI != "" && p.Provenance.TargetURI != doc.URI {
			return false
		}
		return true
	}
	if item.ClassifiedShare != nil {
		if d := item.ClassifiedShare.Record().Source.Identity.ArtifactDigest; d != "" {
			return strings.EqualFold(d, doc.SHA256)
		}
	}
	if p.Provenance.TargetURI != "" {
		return p.Provenance.TargetURI == doc.URI
	}
	return false
}

func adviseEvidenceClass(item advise.Item) string {
	if item.ClassifiedShare != nil {
		cls := item.ClassifiedShare.Record().Class
		if cls == obsevidence.Unread {
			return "unread"
		}
		return string(cls)
	}
	switch item.EvidenceLevel {
	case advise.EvidenceObserved:
		return string(obsevidence.EvidenceMeasured)
	case advise.EvidenceSuspected:
		return string(obsevidence.Inferred)
	default:
		return "unread"
	}
}

type lspLinkInput struct {
	FromPath   string `json:"from_path"`
	FromDigest string `json:"from_digest"`
	ToPath     string `json:"to_path"`
	ToDigest   string `json:"to_digest"`
	Kind       string `json:"kind"`
	Entry      string `json:"entry,omitempty"`
	Provenance string `json:"provenance"`
}

func (h *harness) handleLSPLinkArtifacts(_ context.Context, _ *mcp.CallToolRequest, q lspLinkInput) (*mcp.CallToolResult, any, error) {
	h.mu.Lock()
	defer h.mu.Unlock()
	for _, side := range []struct{ path, digest string }{{q.FromPath, q.FromDigest}, {q.ToPath, q.ToDigest}} {
		file, err := h.vfs.Read(side.path, 0, 0)
		if err != nil {
			return toolJSON(nil, true, err)
		}
		if !strings.EqualFold(file.SHA256, side.digest) {
			return toolJSON(nil, true, fmt.Errorf("digest does not match workspace file %q", side.path))
		}
	}
	_, err := h.engine.LinkArtifacts(cudalsp.ProvenanceLink{
		FromURI: vfsURI(q.FromPath), FromDigest: q.FromDigest,
		ToURI: vfsURI(q.ToPath), ToDigest: q.ToDigest,
		Kind: q.Kind, Entry: q.Entry, Provenance: q.Provenance,
	})
	if err != nil {
		return toolJSON(nil, true, err)
	}
	return toolJSON(map[string]uint64{"rev": h.vfs.Rev()}, false, nil)
}
