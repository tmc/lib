package main

import (
	"context"
	"encoding/json"
	"fmt"
	"strings"

	"github.com/tmc/lib/nvidia/x/compile/cudalsp"
)

func (h *harness) connectLSP(ctx context.Context, addr string) error {
	client, err := cudalsp.Dial(ctx, addr)
	if err != nil {
		return err
	}
	if _, err := client.Initialize(ctx, cudalsp.InitializeParams{}); err != nil {
		client.Close()
		return err
	}
	h.remote = client
	h.remoteDocs = make(map[string]string)
	if err := h.syncRemote(); err != nil {
		h.closeRemote()
		return err
	}
	for _, p := range h.engine.Snapshot().Profiles {
		raw, err := json.Marshal(p.Report)
		if err == nil {
			_, err = client.AttachProfile(ctx, cudalsp.AttachProfileParams{
				Name: p.Name, Report: raw, TargetURI: p.Provenance.TargetURI,
				ArtifactDigest: p.Provenance.ArtifactDigest, Provenance: p.Provenance.Provenance,
			})
		}
		if err != nil {
			h.closeRemote()
			return err
		}
	}
	return nil
}

// syncRemote mirrors VFS documents before remote LSP queries. A transport
// failure leaves the local VFS commit and embedded analysis intact.
func (h *harness) syncRemote() error {
	snap := h.engine.Snapshot()
	for uri := range h.remoteDocs {
		if snap.Document(uri) == nil {
			if err := h.remote.DidClose(uri); err != nil {
				return err
			}
			delete(h.remoteDocs, uri)
		}
	}
	for _, uri := range snap.URIs() {
		doc := snap.Document(uri)
		if doc == nil || doc.Virtual || doc.Language == cudalsp.LangUnknown {
			continue
		}
		old, opened := h.remoteDocs[uri]
		switch {
		case !opened:
			err := h.remote.DidOpen(cudalsp.TextDocumentItem{
				URI: uri, LanguageID: string(doc.Language), Version: doc.Version, Text: doc.Text,
			})
			if err != nil {
				return err
			}
		case old != doc.SHA256:
			err := h.remote.DidChange(cudalsp.VersionedTextDocumentIdentifier{URI: uri, Version: doc.Version},
				[]cudalsp.TextDocumentContentChangeEvent{{Text: doc.Text}})
			if err != nil {
				return err
			}
		}
		h.remoteDocs[uri] = doc.SHA256
	}
	return nil
}

func (h *harness) closeRemote() {
	h.remote.Close()
	h.remote = nil
}

func (h *harness) remoteDiagnostics(ctx context.Context, path string) (lspDiagnosticsOutput, error) {
	out := lspDiagnosticsOutput{Rev: h.vfs.Rev(), DiagnosticsByPath: make(map[string][]cudalsp.Diagnostic)}
	if err := h.syncRemote(); err != nil {
		return out, err
	}
	if strings.TrimSpace(path) != "" {
		uri := vfsURI(path)
		if _, ok := h.remoteDocs[uri]; !ok {
			return out, fmt.Errorf("document %q not found in remote workspace", path)
		}
		report, err := h.remote.Diagnostics(ctx, uri)
		if err != nil {
			return out, err
		}
		out.add(uri, report.Items)
		return out, nil
	}
	for _, uri := range h.engine.Snapshot().URIs() {
		if _, ok := h.remoteDocs[uri]; ok {
			report, err := h.remote.Diagnostics(ctx, uri)
			if err != nil {
				return out, err
			}
			out.add(uri, report.Items)
		}
	}
	return out, nil
}
