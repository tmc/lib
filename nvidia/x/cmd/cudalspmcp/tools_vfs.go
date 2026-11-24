package main

import (
	"context"
	"errors"
	"fmt"
	"strings"

	"github.com/modelcontextprotocol/go-sdk/mcp"
	"github.com/tmc/lib/nvidia/x/compile/cudalsp"
	"github.com/tmc/lib/nvidia/x/host/txtar"
	"github.com/tmc/lib/treesitter/astedit"
)

type vfsListInput struct{}

type vfsListOutput struct {
	Rev   uint64           `json:"rev"`
	Files []txtar.FileInfo `json:"files"`
}

type vfsReadInput struct {
	Path      string `json:"path"`
	StartLine int    `json:"start_line,omitempty" jsonschema:"1-based inclusive line"`
	EndLine   int    `json:"end_line,omitempty" jsonschema:"1-based inclusive line"`
	Symbol    string `json:"symbol,omitempty"`
	Part      string `json:"part,omitempty"`
}

type vfsReadSymbolOutput struct {
	Path      string              `json:"path"`
	Mode      txtar.Mode          `json:"mode"`
	Lang      string              `json:"lang,omitempty"`
	Rev       uint64              `json:"rev"`
	SHA256    string              `json:"sha256"`
	Symbol    string              `json:"symbol"`
	Part      string              `json:"part"`
	StartLine int                 `json:"start_line"`
	EndLine   int                 `json:"end_line"`
	StartByte int                 `json:"start_byte"`
	EndByte   int                 `json:"end_byte"`
	Text      string              `json:"text"`
	Node      astedit.NodeSummary `json:"node"`
	Backend   string              `json:"backend"`
}

type vfsASTOutlineInput struct {
	Path       string `json:"path"`
	Query      string `json:"query,omitempty"`
	MaxMatches int    `json:"max_matches,omitempty"`
}

type vfsASTOutlineOutput struct {
	Path    string                `json:"path"`
	Lang    string                `json:"lang,omitempty"`
	Rev     uint64                `json:"rev"`
	Backend string                `json:"backend"`
	Query   string                `json:"query,omitempty"`
	Nodes   []astedit.NodeSummary `json:"nodes,omitempty"`
	Matches []astedit.QueryMatch  `json:"matches,omitempty"`
}

type vfsEditInput struct {
	Path             string         `json:"path"`
	ExpectedRev      uint64         `json:"expected_rev"`
	Edits            []astedit.Edit `json:"edits"`
	AllowSyntaxError bool           `json:"allow_syntax_error,omitempty"`
}

type vfsEditOutput struct {
	Code          string               `json:"code,omitempty"`
	WritablePaths []string             `json:"writable_paths,omitzero"`
	Path          string               `json:"path"`
	OldRev        uint64               `json:"old_rev"`
	NewRev        uint64               `json:"new_rev"`
	SHA256        string               `json:"sha256"`
	Bytes         int                  `json:"bytes"`
	Diff          string               `json:"diff"`
	Backend       string               `json:"backend,omitempty"`
	SyntaxErrors  []txtar.CheckFinding `json:"syntax_errors,omitempty"`
	GuardErrors   []txtar.CheckFinding `json:"guard_errors,omitempty"`
	Warnings      []txtar.CheckFinding `json:"warnings,omitempty"`
	Diagnostics   []cudalsp.Diagnostic `json:"diagnostics,omitempty"`
}

type vfsDiffInput struct {
	FromRev uint64  `json:"from_rev"`
	ToRev   *uint64 `json:"to_rev,omitempty"`
}

type vfsDiffOutput struct {
	FromRev uint64 `json:"from_rev"`
	ToRev   uint64 `json:"to_rev"`
	Diff    string `json:"diff"`
}

type vfsRevertInput struct {
	TargetRev uint64 `json:"target_rev"`
}

type vfsRevertOutput struct {
	TargetRev uint64           `json:"target_rev"`
	NewRev    uint64           `json:"new_rev"`
	Files     []txtar.FileInfo `json:"files"`
}

func (h *harness) registerVFSTools(s *mcp.Server) {
	mcp.AddTool(s, &mcp.Tool{
		Name:        "vfs_list",
		Description: "List all virtual workspace files with access mode, language, revision, byte size, and SHA-256.",
	}, h.handleVFSList)

	mcp.AddTool(s, &mcp.Tool{
		Name:        "vfs_read",
		Description: "Read a virtual file by optional 1-based line range (start_line/end_line) or by AST symbol and part (whole or body).",
	}, h.handleVFSRead)

	mcp.AddTool(s, &mcp.Tool{
		Name:        "vfs_ast_outline",
		Description: "Return structural AST outline (tree-sitter for C/C++/CUDA/Go, cudalsp symbols for PTX/TileIR/SASS) or run a bounded tree-sitter S-expression query.",
	}, h.handleVFSASTOutline)

	mcp.AddTool(s, &mcp.Tool{
		Name:        "vfs_edit",
		Description: "Atomically apply AST or line-anchored edits (replace_node, insert_before_node, insert_after_node, replace_symbol_body, replace_query_match, replace_lines with 1-based inclusive lines, replace_text with a literal expected_old and expect_matches defaulting to 1) with CAS expected_rev, writable policy, CUDA signature lock, syntax gate, and LSP sync.",
	}, h.handleVFSEdit)

	mcp.AddTool(s, &mcp.Tool{
		Name:        "vfs_diff",
		Description: "Return a deterministic unified diff between two virtual workspace revisions (to_rev defaults to the current revision).",
	}, h.handleVFSDiff)

	mcp.AddTool(s, &mcp.Tool{
		Name:        "vfs_revert",
		Description: "Revert the virtual workspace to target_rev (appending a new immutable revision) and resync LSP documents.",
	}, h.handleVFSRevert)
}

func (h *harness) handleVFSList(_ context.Context, _ *mcp.CallToolRequest, _ vfsListInput) (*mcp.CallToolResult, any, error) {
	h.mu.Lock()
	defer h.mu.Unlock()
	return toolJSON(vfsListOutput{
		Rev:   h.vfs.Rev(),
		Files: h.vfs.List(),
	}, false, nil)
}

func (h *harness) handleVFSRead(_ context.Context, _ *mcp.CallToolRequest, q vfsReadInput) (*mcp.CallToolResult, any, error) {
	h.mu.Lock()
	defer h.mu.Unlock()

	if strings.TrimSpace(q.Symbol) != "" {
		rr, err := h.vfs.Read(q.Path, 0, 0)
		if err != nil {
			return toolJSON(nil, true, err)
		}
		sl, backend, err := h.ast.ReadSymbol(rr.Path, rr.Lang, []byte(rr.Text), q.Symbol, q.Part, h.engine.Snapshot())
		if err != nil {
			return toolJSON(nil, true, err)
		}
		return toolJSON(vfsReadSymbolOutput{
			Path:      rr.Path,
			Mode:      rr.Mode,
			Lang:      rr.Lang,
			Rev:       rr.Rev,
			SHA256:    rr.SHA256,
			Symbol:    sl.Symbol,
			Part:      sl.Part,
			StartLine: sl.Node.StartLine,
			EndLine:   sl.Node.EndLine,
			StartByte: sl.Node.StartByte,
			EndByte:   sl.Node.EndByte,
			Text:      sl.Text,
			Node:      sl.Node,
			Backend:   backend,
		}, false, nil)
	}

	rr, err := h.vfs.Read(q.Path, q.StartLine, q.EndLine)
	if err != nil {
		return toolJSON(nil, true, err)
	}
	return toolJSON(rr, false, nil)
}

func (h *harness) handleVFSASTOutline(_ context.Context, _ *mcp.CallToolRequest, q vfsASTOutlineInput) (*mcp.CallToolResult, any, error) {
	h.mu.Lock()
	defer h.mu.Unlock()

	rr, err := h.vfs.Read(q.Path, 0, 0)
	if err != nil {
		return toolJSON(nil, true, err)
	}

	if strings.TrimSpace(q.Query) != "" {
		matches, backend, err := h.ast.QueryOutline(rr.Path, rr.Lang, []byte(rr.Text), q.Query, q.MaxMatches)
		if err != nil {
			return toolJSON(nil, true, err)
		}
		return toolJSON(vfsASTOutlineOutput{
			Path:    rr.Path,
			Lang:    rr.Lang,
			Rev:     rr.Rev,
			Backend: backend,
			Query:   q.Query,
			Matches: matches,
		}, false, nil)
	}

	nodes, backend, err := h.ast.Outline(rr.Path, rr.Lang, []byte(rr.Text), h.engine.Snapshot())
	if err != nil {
		return toolJSON(nil, true, err)
	}
	return toolJSON(vfsASTOutlineOutput{
		Path:    rr.Path,
		Lang:    rr.Lang,
		Rev:     rr.Rev,
		Backend: backend,
		Nodes:   nodes,
	}, false, nil)
}

func (h *harness) handleVFSEdit(_ context.Context, _ *mcp.CallToolRequest, q vfsEditInput) (*mcp.CallToolResult, any, error) {
	h.mu.Lock()
	defer h.mu.Unlock()

	if len(q.Edits) == 0 {
		return toolJSON(nil, true, errors.New("vfs_edit: edits must not be empty"))
	}

	// Pre-check file existence, ModeWritable, and CAS expected_rev before
	// computing AST transforms so policy/CAS errors are always exact.
	rr, err := h.vfs.Read(q.Path, 0, 0)
	if err != nil {
		return toolJSON(nil, true, err)
	}
	if rr.Mode == txtar.ModeReadOnly {
		paths := []string{}
		for _, f := range h.vfs.List() {
			if f.Mode == txtar.ModeWritable {
				paths = append(paths, f.Path)
			}
		}
		return toolJSON(vfsEditOutput{
			Path: rr.Path, OldRev: rr.Rev, NewRev: rr.Rev,
			Code: "vfs.readonly", WritablePaths: paths,
		}, true, fmt.Errorf("edit %q: %w", rr.Path, txtar.ErrReadOnly))
	}
	if rr.Mode == txtar.ModeDerived {
		return toolJSON(vfsEditOutput{Path: rr.Path, OldRev: rr.Rev, NewRev: rr.Rev}, true,
			fmt.Errorf("edit %q: %w", rr.Path, txtar.ErrDerived))
	}
	if q.ExpectedRev != rr.Rev {
		return toolJSON(vfsEditOutput{Path: rr.Path, OldRev: rr.Rev, NewRev: rr.Rev}, true,
			fmt.Errorf("edit %q: expected rev %d, current rev %d: %w", rr.Path, q.ExpectedRev, rr.Rev, txtar.ErrRevMismatch))
	}

	opts := txtar.EditOptions{
		AllowSyntaxError: q.AllowSyntaxError,
	}

	// Pure line-anchored edits can go directly through VFS.EditLines, which
	// enforces CAS, anchors, unified diff, syntax gate, and signature-lock guard.
	if allReplaceLines(q.Edits) {
		lineEdits := make([]txtar.LineEdit, len(q.Edits))
		for i, ed := range q.Edits {
			lineEdits[i] = txtar.LineEdit{
				StartLine:   ed.StartLine,
				EndLine:     ed.EndLine,
				ExpectedOld: ed.ExpectedOld,
				NewText:     ed.NewText,
			}
		}
		eres, err := h.vfs.EditLines(rr.Path, q.ExpectedRev, lineEdits, opts)
		return h.finishVFSEditLocked(rr.Path, "vfs/lines", eres, err)
	}

	// AST or mixed edits run through astedit (or fallback), then commit atomically
	// through VFS.ApplyBytes so CAS, diff, syntax gate, and guards remain unified.
	applyOpts := astedit.ApplyOptions{
		SyntaxGate:        astedit.GateStrict,
		AllowSyntaxError:  q.AllowSyntaxError,
		LockedCUDAEntries: h.lockedEntriesForPath(rr.Path),
		DiffPath:          rr.Path,
	}
	ares, backend, err := h.ast.ApplyEdits(rr.Path, rr.Lang, []byte(rr.Text), q.Edits, applyOpts, h.engine.Snapshot())
	if err != nil {
		out := vfsEditOutput{
			Path:         rr.Path,
			OldRev:       rr.Rev,
			NewRev:       rr.Rev,
			SHA256:       rr.SHA256,
			Bytes:        len(rr.Text),
			Diff:         ares.Diff,
			Backend:      backend,
			SyntaxErrors: astSyntaxToCheckFindings(ares.SyntaxErrors),
		}
		if errors.Is(err, astedit.ErrSignatureDrift) {
			out.GuardErrors = []txtar.CheckFinding{{
				Severity: txtar.SeverityError,
				Code:     "cuda.signature_lock",
				Message:  err.Error(),
			}}
		}
		return toolJSON(out, true, err)
	}

	// AST edit already ran syntax gate with incremental tree-sitter; avoid
	// duplicate syntax rejection while still surfacing findings and running VFS guards.
	applyVFSOpts := txtar.EditOptions{
		AllowSyntaxError: true,
		SyntaxChecker: func(_ string, _, _ []byte) (txtar.CheckReport, error) {
			return txtar.CheckReport{Errors: astSyntaxToCheckFindings(ares.SyntaxErrors)}, nil
		},
	}
	eres, err := h.vfs.ApplyBytes(rr.Path, q.ExpectedRev, ares.NewSource, applyVFSOpts)
	return h.finishVFSEditLocked(rr.Path, backend, eres, err)
}

func (h *harness) finishVFSEditLocked(p, backend string, eres txtar.EditResult, err error) (*mcp.CallToolResult, any, error) {
	if err != nil {
		out := vfsEditOutput{
			Path:         eres.Path,
			OldRev:       eres.OldRev,
			NewRev:       eres.NewRev,
			SHA256:       eres.SHA256,
			Bytes:        eres.Bytes,
			Diff:         eres.UnifiedDiff,
			Backend:      backend,
			SyntaxErrors: eres.SyntaxErrors,
			GuardErrors:  eres.GuardErrors,
			Warnings:     eres.Warnings,
		}
		return toolJSON(out, true, err)
	}

	h.syncDocLocked(p)
	if err := h.invalidateLatestLocked(); err != nil {
		return toolJSON(nil, true, err)
	}
	h.recordAttemptEditLocked(eres)
	diags := h.engine.Snapshot().Diagnostics(vfsURI(p))
	if diags == nil {
		diags = []cudalsp.Diagnostic{}
	}
	return toolJSON(vfsEditOutput{
		Path:         eres.Path,
		OldRev:       eres.OldRev,
		NewRev:       eres.NewRev,
		SHA256:       eres.SHA256,
		Bytes:        eres.Bytes,
		Diff:         eres.UnifiedDiff,
		Backend:      backend,
		SyntaxErrors: eres.SyntaxErrors,
		GuardErrors:  eres.GuardErrors,
		Warnings:     eres.Warnings,
		Diagnostics:  diags,
	}, false, nil)
}

func (h *harness) handleVFSDiff(_ context.Context, _ *mcp.CallToolRequest, q vfsDiffInput) (*mcp.CallToolResult, any, error) {
	h.mu.Lock()
	defer h.mu.Unlock()

	toRev := h.vfs.Rev()
	if q.ToRev != nil {
		toRev = *q.ToRev
	}
	diff, err := h.vfs.Diff(q.FromRev, toRev)
	if err != nil {
		return toolJSON(nil, true, err)
	}
	return toolJSON(vfsDiffOutput{
		FromRev: q.FromRev,
		ToRev:   toRev,
		Diff:    diff,
	}, false, nil)
}

func (h *harness) handleVFSRevert(_ context.Context, _ *mcp.CallToolRequest, q vfsRevertInput) (*mcp.CallToolResult, any, error) {
	h.mu.Lock()
	defer h.mu.Unlock()

	newRev, err := h.vfs.Revert(q.TargetRev)
	if err != nil {
		return toolJSON(nil, true, err)
	}
	h.syncAllDocsLocked()
	if err := h.invalidateLatestLocked(); err != nil {
		return toolJSON(nil, true, err)
	}
	h.recordAttemptLogLocked(fmt.Sprintf("vfs_revert target_rev=%d new_rev=%d", q.TargetRev, newRev))
	return toolJSON(vfsRevertOutput{
		TargetRev: q.TargetRev,
		NewRev:    newRev,
		Files:     h.vfs.List(),
	}, false, nil)
}

func allReplaceLines(edits []astedit.Edit) bool {
	for _, ed := range edits {
		if ed.Op != astedit.ReplaceLines {
			return false
		}
	}
	return len(edits) > 0
}

func astSyntaxToCheckFindings(errs []astedit.SyntaxError) []txtar.CheckFinding {
	if len(errs) == 0 {
		return nil
	}
	out := make([]txtar.CheckFinding, len(errs))
	for i, e := range errs {
		msg := e.Kind
		if e.Snippet != "" {
			msg += ": " + e.Snippet
		}
		out[i] = txtar.CheckFinding{
			Line:     e.StartLine,
			Column:   e.StartCol,
			Severity: txtar.SeverityError,
			Code:     "treesitter.syntax",
			Message:  msg,
		}
	}
	return out
}
