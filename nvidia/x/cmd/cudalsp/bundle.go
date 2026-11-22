package main

import (
	"context"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"os"
	"path"
	"path/filepath"
	"slices"
	"sort"
	"strings"

	"github.com/tmc/lib/nvidia/x/compile/cudalsp"
	"github.com/tmc/lib/nvidia/x/host/txtar"
)

type bundleDiagnosticFile struct {
	Path        string               `json:"path"`
	URI         string               `json:"uri"`
	Language    string               `json:"language"`
	SHA256      string               `json:"sha256"`
	Diagnostics []cudalsp.Diagnostic `json:"diagnostics"`
}

type bundleDiagnosticsPayload struct {
	Rev     uint64                 `json:"rev"`
	Files   []bundleDiagnosticFile `json:"files"`
	Summary checkSummary           `json:"summary"`
}

type bundleBuildOptions struct {
	Header      string
	BaseDir     string
	FilterURIs  map[string]bool
	RawProfiles map[string][]byte
}

func runBundle(args []string, stdout, stderr io.Writer) int {
	var (
		outPath string
		header  string
		profile string
	)
	f := flag.NewFlagSet("cudalsp bundle", flag.ContinueOnError)
	f.SetOutput(stderr)
	f.StringVar(&outPath, "out", "", "destination txtar archive path (required)")
	f.StringVar(&header, "header", "", "optional header comment for the txtar archive")
	f.StringVar(&profile, "profile", "", "optional cudaprof/advise JSON report to attach and include")
	if err := f.Parse(args); err != nil {
		return handleFlagError(err, stderr)
	}
	if strings.TrimSpace(outPath) == "" {
		fmt.Fprintln(stderr, "cudalsp bundle: --out is required")
		return exitError
	}
	if f.NArg() == 0 {
		fmt.Fprintln(stderr, "cudalsp bundle: at least one input file is required")
		return exitError
	}

	eng := cudalsp.NewEngine(cudalsp.EngineOptions{})
	absPaths := make([]string, 0, f.NArg())
	for _, arg := range f.Args() {
		_, absPath, err := loadFileIntoEngine(eng, arg)
		if err != nil {
			fmt.Fprintf(stderr, "cudalsp bundle: %v\n", err)
			return exitError
		}
		absPaths = append(absPaths, absPath)
	}

	rawProfiles := make(map[string][]byte)
	if profile != "" {
		prof, raw, err := attachProfileFile(eng, profile)
		if err != nil {
			fmt.Fprintf(stderr, "cudalsp bundle: %v\n", err)
			return exitError
		}
		rawProfiles[prof.ID] = raw
	}

	archive, err := buildSnapshotArchive(eng.Snapshot(), bundleBuildOptions{
		Header:      header,
		BaseDir:     commonParentDir(absPaths),
		RawProfiles: rawProfiles,
	})
	if err != nil {
		fmt.Fprintf(stderr, "cudalsp bundle: %v\n", err)
		return exitError
	}

	formatted := txtar.Format(archive)
	if err := writeFileAtomic(outPath, formatted, 0o644); err != nil {
		fmt.Fprintf(stderr, "cudalsp bundle: %v\n", err)
		return exitError
	}

	fmt.Fprintf(stdout, "wrote %s (%d files, sha256=%s)\n", outPath, len(archive.Files), shortHash(archive.Digest()))
	return exitOK
}

// newBundleExporter constructs a cudalsp.BundleExporter backed by nvidia/x/host/txtar.
func newBundleExporter(rootDir, bundleDir string, rawProfiles func() map[string][]byte) cudalsp.BundleExporter {
	return cudalsp.BundleExporterFunc(func(_ context.Context, snap *cudalsp.Snapshot, params cudalsp.ExportBundleParams) (*cudalsp.ExportBundleResult, error) {
		if snap == nil {
			return nil, fmt.Errorf("cudalsp bundle: nil snapshot")
		}

		var filterURIs map[string]bool
		if strings.TrimSpace(params.URI) != "" {
			if snap.Document(params.URI) == nil && snap.VirtualDocument(params.URI) == nil {
				return nil, fmt.Errorf("cudalsp bundle: document not found: %s", params.URI)
			}
			filterURIs = reachableURIs(snap, params.URI)
		}

		var hdr strings.Builder
		hdr.WriteString("# cudalsp workspace bundle\n")
		if params.RunID != "" {
			fmt.Fprintf(&hdr, "# run_id: %s\n", params.RunID)
		}
		if params.Scope != "" {
			fmt.Fprintf(&hdr, "# scope: %s\n", params.Scope)
		}
		fmt.Fprintf(&hdr, "# rev: %d\n", snap.Rev)

		var rp map[string][]byte
		if rawProfiles != nil {
			rp = rawProfiles()
		}

		baseDir := rootDir
		if baseDir == "" {
			var docPaths []string
			for _, uri := range snap.URIs() {
				if doc := snap.Document(uri); doc != nil && !doc.Virtual && doc.Path != "" {
					docPaths = append(docPaths, doc.Path)
				}
			}
			baseDir = commonParentDir(docPaths)
		}

		archive, err := buildSnapshotArchive(snap, bundleBuildOptions{
			Header:      hdr.String(),
			BaseDir:     baseDir,
			FilterURIs:  filterURIs,
			RawProfiles: rp,
		})
		if err != nil {
			return nil, err
		}

		formatted := txtar.Format(archive)
		outputRoot := bundleDir
		if outputRoot == "" && strings.TrimSpace(params.OutPath) != "" {
			outputRoot = rootDir
		}
		outPath, err := resolveBundleOutPath(outputRoot, snap.Rev, params)
		if err != nil {
			return nil, err
		}
		if outPath != "" {
			if err := writeBundleInRoot(outputRoot, outPath, formatted, bundleDir != ""); err != nil {
				return nil, err
			}
		}

		fileNames := make([]string, len(archive.Files))
		for i, f := range archive.Files {
			fileNames[i] = f.Name
		}
		return &cudalsp.ExportBundleResult{
			Path:    outPath,
			SHA256:  archive.Digest(),
			Files:   fileNames,
			Content: string(formatted),
		}, nil
	})
}

func buildSnapshotArchive(snap *cudalsp.Snapshot, opts bundleBuildOptions) (*txtar.Archive, error) {
	if snap == nil {
		return nil, fmt.Errorf("build bundle: nil snapshot")
	}

	comment := opts.Header
	if comment == "" {
		comment = fmt.Sprintf("# cudalsp bundle (rev %d)\n", snap.Rev)
	}
	archive := &txtar.Archive{
		Comment: ensureTrailingNewline([]byte(comment)),
	}

	usedNames := map[string]bool{
		"manifest.json":                    true,
		"diagnostics/lsp_diagnostics.json": true,
		"profile/cudaprof_advise.json":     true,
	}

	uris := snap.URIs()
	diagPayload := bundleDiagnosticsPayload{
		Rev:   snap.Rev,
		Files: make([]bundleDiagnosticFile, 0, len(uris)),
	}

	for _, uri := range uris {
		if opts.FilterURIs != nil && !opts.FilterURIs[uri] {
			continue
		}
		doc := snap.Document(uri)
		if doc == nil {
			continue
		}
		archivePath := assignArchivePath(doc, opts.BaseDir, usedNames)
		archive.Files = append(archive.Files, txtar.File{
			Name: archivePath,
			Data: ensureTrailingNewline([]byte(doc.Text)),
		})

		diags := snap.Diagnostics(uri)
		if diags == nil {
			diags = []cudalsp.Diagnostic{}
		}
		slices.SortStableFunc(diags, compareDiagnostics)
		for _, d := range diags {
			switch d.Severity {
			case cudalsp.SeverityError:
				diagPayload.Summary.Errors++
			case cudalsp.SeverityWarning:
				diagPayload.Summary.Warnings++
			case cudalsp.SeverityInformation:
				diagPayload.Summary.Info++
			case cudalsp.SeverityHint:
				diagPayload.Summary.Hints++
			}
			diagPayload.Summary.Total++
		}
		diagPayload.Files = append(diagPayload.Files, bundleDiagnosticFile{
			Path:        archivePath,
			URI:         uri,
			Language:    string(doc.Language),
			SHA256:      doc.SHA256,
			Diagnostics: diags,
		})
	}

	// Include any virtual documents not already stored in snap.Docs (for example,
	// profile summaries registered only in snap.Virtual).
	virtualURIs := make([]string, 0, len(snap.Virtual))
	for uri := range snap.Virtual {
		if snap.Document(uri) != nil {
			continue
		}
		if opts.FilterURIs != nil && !opts.FilterURIs[uri] {
			continue
		}
		virtualURIs = append(virtualURIs, uri)
	}
	sort.Strings(virtualURIs)
	for _, uri := range virtualURIs {
		vd := snap.Virtual[uri]
		if vd == nil || vd.Language == cudalsp.LangProfile {
			continue
		}
		name := cleanArchiveName("virtual/"+cudalsp.PathFromURI(uri), usedNames)
		archive.Files = append(archive.Files, txtar.File{
			Name: name,
			Data: ensureTrailingNewline([]byte(vd.Text)),
		})
	}

	diagJSON, err := json.MarshalIndent(diagPayload, "", "  ")
	if err != nil {
		return nil, fmt.Errorf("marshal diagnostics: %w", err)
	}
	archive.Files = append(archive.Files, txtar.File{
		Name: "diagnostics/lsp_diagnostics.json",
		Data: append(diagJSON, '\n'),
	})

	if len(snap.Profiles) > 0 {
		profiles := slices.Clone(snap.Profiles)
		slices.SortStableFunc(profiles, func(a, b *cudalsp.AttachedProfile) int {
			return strings.Compare(a.ID, b.ID)
		})
		for i, prof := range profiles {
			if prof == nil {
				continue
			}
			var data []byte
			if raw, ok := opts.RawProfiles[prof.ID]; ok && len(raw) > 0 {
				data = ensureTrailingNewline(raw)
			} else if prof.Report != nil {
				b, err := json.MarshalIndent(prof.Report, "", "  ")
				if err != nil {
					return nil, fmt.Errorf("marshal profile %s: %w", prof.ID, err)
				}
				data = append(b, '\n')
			}
			if len(data) == 0 {
				continue
			}
			name := "profile/cudaprof_advise.json"
			if i > 0 {
				name = cleanArchiveName(fmt.Sprintf("profile/%s_%s", prof.ID, sanitizeFilename(prof.Name)), usedNames)
			}
			archive.Files = append(archive.Files, txtar.File{
				Name: name,
				Data: data,
			})
		}
	}

	archive.Sort()
	manifestJSON, err := archive.BuildManifest()
	if err != nil {
		return nil, fmt.Errorf("build manifest: %w", err)
	}
	archive.Files = append(archive.Files, txtar.File{
		Name: "manifest.json",
		Data: manifestJSON,
	})
	archive.Sort()
	return archive, nil
}

func assignArchivePath(doc *cudalsp.Document, baseDir string, used map[string]bool) string {
	var candidate string
	if doc.Virtual || strings.HasPrefix(doc.URI, "cudalsp://") {
		candidate = "virtual/" + strings.TrimLeft(cudalsp.PathFromURI(doc.URI), "/")
	} else if baseDir != "" && doc.Path != "" {
		if rel, err := filepath.Rel(baseDir, doc.Path); err == nil {
			relSlash := filepath.ToSlash(rel)
			if relSlash != "." && relSlash != ".." && !strings.HasPrefix(relSlash, "../") {
				candidate = relSlash
			}
		}
	}
	if candidate == "" {
		base := filepath.Base(doc.Path)
		if base == "" || base == "." || base == "/" {
			base = sanitizeFilename(doc.URI)
		}
		candidate = base
	}
	return cleanArchiveName(candidate, used)
}

func cleanArchiveName(raw string, used map[string]bool) string {
	cleaned := path.Clean(strings.ReplaceAll(strings.TrimLeft(raw, "/"), "\\", "/"))
	if cleaned == "" || cleaned == "." || cleaned == ".." || strings.HasPrefix(cleaned, "../") {
		cleaned = "inputs/file"
	}
	if !used[cleaned] {
		used[cleaned] = true
		return cleaned
	}
	// Avoid collisions with reserved paths or duplicate basenames.
	candidate := "inputs/" + strings.TrimPrefix(cleaned, "inputs/")
	if !used[candidate] {
		used[candidate] = true
		return candidate
	}
	ext := path.Ext(candidate)
	stem := strings.TrimSuffix(candidate, ext)
	for i := 2; ; i++ {
		next := fmt.Sprintf("%s_%d%s", stem, i, ext)
		if !used[next] {
			used[next] = true
			return next
		}
	}
}

func resolveBundleOutPath(bundleDir string, rev uint64, params cudalsp.ExportBundleParams) (string, error) {
	outPath := strings.TrimSpace(params.OutPath)
	if outPath == "" {
		if bundleDir == "" {
			return "", nil
		}
		var name string
		switch {
		case strings.TrimSpace(params.RunID) != "":
			name = sanitizeFilename(params.RunID)
		case strings.TrimSpace(params.Scope) != "":
			name = fmt.Sprintf("%s-rev%d", sanitizeFilename(params.Scope), rev)
		default:
			name = fmt.Sprintf("bundle-rev%d", rev)
		}
		if !strings.HasSuffix(name, ".txtar") {
			name += ".txtar"
		}
		return filepath.Join(bundleDir, name), nil
	}

	if bundleDir == "" {
		return "", fmt.Errorf("out_path requires --root or --bundle-dir")
	}

	absBundleDir, err := filepath.Abs(bundleDir)
	if err != nil {
		return "", fmt.Errorf("resolve bundle-dir: %w", err)
	}
	var target string
	if filepath.IsAbs(outPath) {
		target = filepath.Clean(outPath)
	} else {
		target = filepath.Join(absBundleDir, outPath)
	}
	absTarget, err := filepath.Abs(target)
	if err != nil {
		return "", fmt.Errorf("resolve out_path %q: %w", outPath, err)
	}
	rel, err := filepath.Rel(absBundleDir, absTarget)
	if err != nil || rel == ".." || strings.HasPrefix(rel, ".."+string(filepath.Separator)) {
		return "", fmt.Errorf("export path %q escapes --bundle-dir %q", outPath, bundleDir)
	}
	return absTarget, nil
}

func reachableURIs(snap *cudalsp.Snapshot, startURI string) map[string]bool {
	visited := map[string]bool{startURI: true}
	queue := []string{startURI}
	for len(queue) > 0 {
		cur := queue[0]
		queue = queue[1:]
		curDoc := snap.Document(cur)
		if curDoc == nil {
			continue
		}
		for _, link := range snap.Links {
			var nextURI, nextDigest string
			if link.FromURI == cur && link.FromDigest == curDoc.SHA256 {
				nextURI, nextDigest = link.ToURI, link.ToDigest
			} else if link.ToURI == cur && link.ToDigest == curDoc.SHA256 {
				nextURI, nextDigest = link.FromURI, link.FromDigest
			} else {
				continue
			}
			nextDoc := snap.Document(nextURI)
			if nextDoc == nil || nextDoc.SHA256 != nextDigest || visited[nextURI] {
				continue
			}
			visited[nextURI] = true
			queue = append(queue, nextURI)
		}
	}
	return visited
}

func commonParentDir(paths []string) string {
	if len(paths) == 0 {
		return ""
	}
	dirs := make([]string, 0, len(paths))
	for _, p := range paths {
		if p == "" {
			continue
		}
		dirs = append(dirs, filepath.Dir(filepath.Clean(p)))
	}
	if len(dirs) == 0 {
		return ""
	}
	common := dirs[0]
	for _, d := range dirs[1:] {
		for common != d {
			rel, err := filepath.Rel(common, d)
			if err == nil && rel != ".." && !strings.HasPrefix(rel, ".."+string(filepath.Separator)) {
				break
			}
			parent := filepath.Dir(common)
			if parent == common {
				return ""
			}
			common = parent
		}
	}
	return common
}

func sanitizeFilename(s string) string {
	s = strings.TrimSpace(s)
	if s == "" {
		return "bundle"
	}
	var b strings.Builder
	for _, r := range s {
		if (r >= 'a' && r <= 'z') || (r >= 'A' && r <= 'Z') || (r >= '0' && r <= '9') || r == '-' || r == '_' || r == '.' {
			b.WriteRune(r)
		} else {
			b.WriteByte('_')
		}
	}
	out := strings.Trim(b.String(), "._")
	if out == "" {
		return "bundle"
	}
	return out
}

func ensureTrailingNewline(data []byte) []byte {
	if len(data) == 0 || data[len(data)-1] == '\n' {
		cp := make([]byte, len(data))
		copy(cp, data)
		return cp
	}
	out := make([]byte, len(data)+1)
	copy(out, data)
	out[len(data)] = '\n'
	return out
}

func writeBundleInRoot(dir, dst string, data []byte, createRoot bool) error {
	if createRoot {
		if err := os.MkdirAll(dir, 0o755); err != nil {
			return err
		}
	}
	rel, err := filepath.Rel(dir, dst)
	if err != nil {
		return err
	}
	root, err := os.OpenRoot(dir)
	if err != nil {
		return err
	}
	defer root.Close()
	parent := filepath.Dir(rel)
	if err := root.MkdirAll(parent, 0o755); err != nil {
		return err
	}
	var suffix [16]byte
	if _, err := rand.Read(suffix[:]); err != nil {
		return err
	}
	tmp := filepath.Join(parent, ".cudalsp-bundle-"+hex.EncodeToString(suffix[:]))
	f, err := root.OpenFile(tmp, os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0o644)
	if err != nil {
		return err
	}
	defer root.Remove(tmp)
	_, writeErr := f.Write(data)
	closeErr := f.Close()
	if writeErr != nil {
		return writeErr
	}
	if closeErr != nil {
		return closeErr
	}
	return root.Rename(tmp, rel)
}

func writeFileAtomic(dst string, data []byte, perm os.FileMode) error {
	dir := filepath.Dir(dst)
	if dir != "" && dir != "." {
		if err := os.MkdirAll(dir, 0o755); err != nil {
			return fmt.Errorf("mkdir %q: %w", dir, err)
		}
	}
	tmp, err := os.CreateTemp(dir, ".cudalsp-bundle-*.tmp")
	if err != nil {
		return fmt.Errorf("create temp file in %q: %w", dir, err)
	}
	tmpName := tmp.Name()
	cleanup := true
	defer func() {
		if cleanup {
			_ = os.Remove(tmpName)
		}
	}()
	if _, err := tmp.Write(data); err != nil {
		_ = tmp.Close()
		return fmt.Errorf("write %q: %w", dst, err)
	}
	if err := tmp.Chmod(perm); err != nil {
		_ = tmp.Close()
		return fmt.Errorf("chmod %q: %w", dst, err)
	}
	if err := tmp.Close(); err != nil {
		return fmt.Errorf("close %q: %w", dst, err)
	}
	if err := os.Rename(tmpName, dst); err != nil {
		return fmt.Errorf("rename to %q: %w", dst, err)
	}
	cleanup = false
	return nil
}
