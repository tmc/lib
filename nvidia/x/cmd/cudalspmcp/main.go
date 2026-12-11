package main

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io/fs"
	"os"
	"os/signal"
	"path"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"syscall"
	"time"

	"github.com/modelcontextprotocol/go-sdk/mcp"
	"github.com/tmc/lib/nvidia/x/compile/cudakorrect"
	"github.com/tmc/lib/nvidia/x/compile/cudalsp"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/host/txtar"
	"github.com/tmc/lib/nvidia/x/isa/sass"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/advise"
	"github.com/tmc/lib/treesitter/astedit"
)

// harnessConfig holds CLI/programmatic configuration for a cudalspmcp server.
type harnessConfig struct {
	BaselinePTX        string
	YieldParam         *int
	SharedBytes        int
	BlockX             int
	SeedPath           string
	RootDir            string
	WritablePaths      []string
	LockedEntries      []string
	FixturePath        string
	HoldoutFixturePath string
	ProfilePath        string
	OutDir             string
	FeedbackDir        string
	RunID              string
	Editor             *astedit.Editor // optional override for testing
	Now                func() time.Time
	DeviceReceipt      deviceReceiptConfig
}

// harness owns the in-memory txtar VFS, AST editor, cudalsp Engine, and
// cudakorrect Session. Composite mutations serialize on mu.
type harness struct {
	staticConfig      cudakorrect.StaticConfig
	mu                sync.Mutex
	vfs               *txtar.VFS
	ast               *astHelper
	engine            *cudalsp.Engine
	remote            *cudalsp.Client
	remoteDocs        map[string]string
	session           *cudakorrect.Session
	fixture           *cudakorrect.HostEmuSpec
	fixtureCfg        *FixtureConfig
	holdout           *cudakorrect.HostEmuSpec
	holdoutSHA        string
	holdoutHazards    bool
	holdoutResult     *holdoutResult
	checkedRev        uint64
	lockedEntries     []string
	lockedByFile      map[string][]string
	outDir            string
	feedbackDir       string
	feedbackLog       []byte
	feedbackCount     int
	runID             string
	kernelPath        string
	kernelName        string
	baselineSource    string
	profileAttached   bool
	now               func() time.Time
	deviceReceipt     deviceReceiptConfig
	lastDeviceReceipt deviceReceiptEvidence
	notebook          *notebookStore
	advise            *adviseStore
}

func newHarness(cfg harnessConfig) (*harness, error) {
	if cfg.SeedPath != "" && cfg.RootDir != "" {
		return nil, errors.New("cudalspmcp: -seed and -root are mutually exclusive")
	}

	var seed *txtar.Archive
	switch {
	case cfg.SeedPath != "":
		raw, err := os.ReadFile(cfg.SeedPath)
		if err != nil {
			return nil, fmt.Errorf("cudalspmcp: read seed %q: %w", cfg.SeedPath, err)
		}
		seed = txtar.Parse(raw)
	case cfg.RootDir != "":
		var err error
		seed, err = snapshotRootDir(cfg.RootDir)
		if err != nil {
			return nil, fmt.Errorf("cudalspmcp: snapshot root %q: %w", cfg.RootDir, err)
		}
	default:
		seed = &txtar.Archive{}
	}

	var fixtureCfg *FixtureConfig
	var hostEmuSpec *cudakorrect.HostEmuSpec
	if cfg.FixturePath != "" {
		fc, spec, err := loadFixtureFile(cfg.FixturePath)
		if err != nil {
			return nil, fmt.Errorf("cudalspmcp: load fixture %q: %w", cfg.FixturePath, err)
		}
		fixtureCfg = fc
		hostEmuSpec = spec
	}

	var holdout *cudakorrect.HostEmuSpec
	var holdoutSHA string
	var holdoutHazards bool
	if cfg.HoldoutFixturePath != "" {
		if fixtureCfg == nil {
			return nil, errors.New("holdout requires a public fixture")
		}
		raw, err := os.ReadFile(cfg.HoldoutFixturePath)
		if err != nil {
			return nil, fmt.Errorf("read holdout fixture: %w", err)
		}
		fc, spec, err := parseFixtureJSON(raw)
		if err != nil {
			return nil, fmt.Errorf("decode holdout fixture: %w", err)
		}
		if fc.Entry == "" || fc.Entry != fixtureCfg.Entry || fc.KernelPath != fixtureCfg.KernelPath ||
			fc.Launch != "" || fixtureCfg.Launch != "" {
			return nil, errors.New("holdout requires matching structured kernel launches")
		}
		holdout, holdoutSHA, holdoutHazards = spec, sha256Hex(raw), fc.CheckSharedHazards
		if fixtureCfg.CheckSharedHazards != holdoutHazards {
			return nil, errors.New("public and holdout hazard policies differ")
		}
		for _, f := range seed.Files {
			if strings.EqualFold(path.Base(f.Name), path.Base(cfg.HoldoutFixturePath)) || bytes.Contains(f.Data, bytes.TrimSpace(raw)) {
				return nil, errors.New("holdout fixture appears in the seed")
			}
		}
	}

	ed := cfg.Editor
	if ed == nil {
		ed = astedit.New(nil)
	}
	helper := newASTHelper(ed)

	// Build VFS policy table: writable paths explicit, derived paths for harness
	// artifacts, and everything else defaults to ModeReadOnly.
	policies := map[string]txtar.Policy{
		"diagnostics/":          {Mode: txtar.ModeDerived, SyntaxGate: txtar.GateOff},
		"correctness/":          {Mode: txtar.ModeDerived, SyntaxGate: txtar.GateOff},
		"compiled/":             {Mode: txtar.ModeDerived, SyntaxGate: txtar.GateOff},
		"profile/":              {Mode: txtar.ModeDerived, SyntaxGate: txtar.GateOff},
		"receipt/":              {Mode: txtar.ModeDerived, SyntaxGate: txtar.GateOff},
		"feedback/":             {Mode: txtar.ModeDerived, SyntaxGate: txtar.GateOff},
		"session/":              {Mode: txtar.ModeDerived, SyntaxGate: txtar.GateOff},
		"kernel/*.baseline.cu":  {Mode: txtar.ModeDerived, SyntaxGate: txtar.GateOff},
		"kernel/*.candidate.cu": {Mode: txtar.ModeDerived, SyntaxGate: txtar.GateOff},
		"kernel/*.diff":         {Mode: txtar.ModeDerived, SyntaxGate: txtar.GateOff},
	}
	writableSet := make(map[string]bool)
	for _, wp := range cfg.WritablePaths {
		wp = strings.TrimSpace(wp)
		if wp == "" {
			continue
		}
		clean := path.Clean(strings.TrimPrefix(filepath.ToSlash(wp), "./"))
		policies[clean] = txtar.Policy{
			Mode:       txtar.ModeWritable,
			SyntaxGate: txtar.GateStrict,
		}
		writableSet[clean] = true
	}

	locked := cleanCSVList(cfg.LockedEntries)

	h := &harness{
		ast:            helper,
		fixture:        hostEmuSpec,
		fixtureCfg:     fixtureCfg,
		holdout:        holdout,
		holdoutSHA:     holdoutSHA,
		holdoutHazards: holdoutHazards,
		lockedEntries:  locked,
		lockedByFile:   make(map[string][]string),
		outDir:         cfg.OutDir,
		feedbackDir:    cfg.FeedbackDir,
		runID:          cfg.RunID,
		now:            cfg.Now,
		deviceReceipt:  cfg.DeviceReceipt,
		notebook:       newNotebookStore(),
		advise:         newAdviseStore(),
	}
	if h.now == nil {
		h.now = func() time.Time { return time.Now().UTC() }
	}

	// Determine which seed CUDA files own which locked entries so edits to
	// unrelated headers do not falsely fail while every file defining a locked
	// entry enforces CheckCUDASignatureLock unconditionally.
	if len(locked) > 0 && seed != nil {
		matchedEntry := make(map[string]bool, len(locked))
		for _, f := range seed.Files {
			clean := path.Clean(filepath.ToSlash(f.Name))
			if !isCUDALikePath(clean) {
				continue
			}
			for _, entry := range locked {
				if ed.CheckCUDASignatureLock(f.Data, f.Data, []string{entry}) == nil {
					h.lockedByFile[clean] = append(h.lockedByFile[clean], entry)
					matchedEntry[entry] = true
				}
			}
		}
		// Any locked entry not discovered in seed fails closed on all CUDA files.
		var unmatched []string
		for _, entry := range locked {
			if !matchedEntry[entry] {
				unmatched = append(unmatched, entry)
			}
		}
		if len(unmatched) > 0 {
			for _, f := range seed.Files {
				clean := path.Clean(filepath.ToSlash(f.Name))
				if isCUDALikePath(clean) {
					h.lockedByFile[clean] = append(h.lockedByFile[clean], unmatched...)
				}
			}
		}
	}

	syntaxChecker := func(p string, oldSrc, newSrc []byte) (txtar.CheckReport, error) {
		return helper.CheckSyntax(p, "", oldSrc, newSrc)
	}
	sigGuard := func(p string, oldSrc, newSrc []byte) (txtar.CheckReport, error) {
		if cfg.BaselinePTX != "" && isHeaderOrCUDA(p) && !slices.Equal(directives(oldSrc), directives(newSrc)) {
			return txtar.CheckReport{Errors: []txtar.CheckFinding{{
				Severity: txtar.SeverityError,
				Code:     "cuda.preprocessor_lock",
				Message:  "preprocessor directives are locked by the frozen PTX ABI",
			}}}, nil
		}
		entries := h.lockedEntriesForPath(p)
		if len(entries) == 0 {
			return txtar.CheckReport{}, nil
		}
		if err := ed.CheckCUDASignatureLock(oldSrc, newSrc, entries); err != nil {
			return txtar.CheckReport{
				Errors: []txtar.CheckFinding{{
					Severity: txtar.SeverityError,
					Code:     "cuda.signature_lock",
					Message:  err.Error(),
				}},
			}, nil
		}
		return txtar.CheckReport{}, nil
	}

	vfs, err := txtar.NewVFS(seed, policies,
		txtar.WithSyntaxChecker(syntaxChecker),
		txtar.WithGuard(sigGuard),
	)
	if err != nil {
		return nil, fmt.Errorf("cudalspmcp: init vfs: %w", err)
	}
	h.vfs = vfs

	h.selectPrimaryKernel(writableSet)
	opts := cudalsp.EngineOptions{CUDAFrontend: newTSCUDAFrontend(ed), YieldParam: cfg.YieldParam}
	if cfg.BaselinePTX != "" {
		data, err := os.ReadFile(cfg.BaselinePTX)
		if err != nil {
			return nil, fmt.Errorf("read baseline PTX: %w", err)
		}
		sig, err := cuda.SignatureFromPTX(string(data), h.kernelName)
		if err != nil {
			return nil, fmt.Errorf("read baseline ABI: %w", err)
		}
		opts.BaselineSignatures = map[string]cuda.Signature{h.kernelName: sig}
		h.staticConfig.BaselineSignature = &sig
		h.staticConfig.RequireABI = true
	}
	if cfg.SharedBytes > 0 {
		limit := sass.SharedLimit{Bytes: int64(cfg.SharedBytes), BlockX: cfg.BlockX, MaxBlockX: 1024}
		opts.SharedLimit = &limit
		h.staticConfig.SharedLimit = limit
	}
	if cfg.BlockX > 0 {
		opts.BlockDims = [3]int{cfg.BlockX, 1, 1}
		h.staticConfig.BlockShape = opts.BlockDims
	}
	h.engine = cudalsp.NewEngine(opts)
	h.syncAllDocsLocked()

	if h.runID == "" {
		h.runID = "run-" + sha256Hex([]byte(h.kernelName + "\n" + h.baselineSource))[:12]
	}

	// Attach optional -profile JSON with provenance validation.
	if cfg.ProfilePath != "" {
		if err := h.attachProfileFile(cfg.ProfilePath); err != nil {
			return nil, fmt.Errorf("cudalspmcp: attach profile %q: %w", cfg.ProfilePath, err)
		}
	}

	// Initialize correctness session when a kernel path exists.
	if err := h.initSession(); err != nil {
		return nil, err
	}

	if h.outDir != "" {
		if err := os.MkdirAll(h.outDir, 0o755); err != nil {
			return nil, fmt.Errorf("cudalspmcp: create out-dir %q: %w", h.outDir, err)
		}
	}

	if h.feedbackDir != "" {
		if err := h.initFeedbackDir(); err != nil {
			return nil, err
		}
	}

	return h, nil
}

func (h *harness) lockedEntriesForPath(p string) []string {
	if len(h.lockedEntries) == 0 || !isCUDALikePath(p) {
		return nil
	}
	if entries, ok := h.lockedByFile[p]; ok {
		return entries
	}
	return nil
}

func (h *harness) selectPrimaryKernel(writableSet map[string]bool) {
	files := h.vfs.List()
	if h.fixtureCfg != nil && h.fixtureCfg.KernelPath != "" {
		h.kernelPath = path.Clean(filepath.ToSlash(h.fixtureCfg.KernelPath))
	}
	if h.kernelPath == "" {
		// Prefer first writable CUDA file.
		for _, f := range files {
			if writableSet[f.Path] && isCUDALikePath(f.Path) {
				h.kernelPath = f.Path
				break
			}
		}
	}
	if h.kernelPath == "" {
		// Fallback to any CUDA file, then any writable file.
		for _, f := range files {
			if isCUDALikePath(f.Path) {
				h.kernelPath = f.Path
				break
			}
		}
	}
	if h.kernelPath == "" {
		for _, f := range files {
			if f.Mode == txtar.ModeWritable {
				h.kernelPath = f.Path
				break
			}
		}
	}

	if h.kernelPath != "" {
		if rr, err := h.vfs.Read(h.kernelPath, 0, 0); err == nil {
			h.baselineSource = rr.Text
		}
	}

	if h.fixtureCfg != nil && h.fixtureCfg.Entry != "" {
		h.kernelName = sanitizeKernelName(h.fixtureCfg.Entry)
	}
	if h.kernelName == "" && len(h.lockedEntries) > 0 {
		h.kernelName = sanitizeKernelName(h.lockedEntries[0])
	}
	if h.kernelName == "" && h.kernelPath != "" {
		base := path.Base(h.kernelPath)
		h.kernelName = sanitizeKernelName(strings.TrimSuffix(base, path.Ext(base)))
	}
	if h.kernelName == "" {
		h.kernelName = "kernel"
	}
}

func (h *harness) initSession() error {
	var baseFiles []cudakorrect.BundleFile
	for _, info := range h.vfs.List() {
		if info.Mode == txtar.ModeDerived {
			continue
		}
		rr, err := h.vfs.Read(info.Path, 0, 0)
		if err != nil {
			continue
		}
		baseFiles = append(baseFiles, cudakorrect.BundleFile{
			Name: info.Path,
			Data: []byte(rr.Text),
		})
	}

	static := h.staticConfig
	static.Entry = h.kernelName
	static.ExtraChecks = []cudakorrect.StaticCheck{h.lspStaticCheck}
	runner := &cudakorrect.Runner{Static: static, HostEmu: h.fixture}
	if h.fixtureCfg != nil && h.fixtureCfg.CheckSharedHazards {
		runner.Oracle = func(ctx context.Context, candidate cudakorrect.Candidate) (cudakorrect.Verdict, error) {
			err := checkSharedHazards(ctx, *h.fixture, candidate.Source)
			return cudakorrect.Verdict{Pass: err == nil, Stage: cudakorrect.StageHostEmu}, err
		}
	}

	sess, err := cudakorrect.NewSession(cudakorrect.SessionConfig{
		RunID:          h.runID,
		KernelName:     h.kernelName,
		BaselineSource: h.baselineSource,
		BaselineFiles:  baseFiles,
		Runner:         runner,
		Now:            h.now,
	})
	if err != nil {
		return fmt.Errorf("cudalspmcp: init correctness session: %w", err)
	}
	h.session = sess
	return nil
}

func (h *harness) lspStaticCheck(_ context.Context, cand cudakorrect.Candidate) ([]cudakorrect.StaticFinding, error) {
	snap := h.engine.Snapshot()
	var findings []cudakorrect.StaticFinding
	for _, uri := range snap.URIs() {
		vp := uriToVFSPath(uri)
		for _, d := range snap.Diagnostics(uri) {
			var sev cudakorrect.FindingSeverity
			switch d.Severity {
			case cudalsp.SeverityError:
				sev = cudakorrect.SeverityError
			case cudalsp.SeverityWarning:
				sev = cudakorrect.SeverityWarning
			default:
				sev = cudakorrect.SeverityHint
			}
			findings = append(findings, cudakorrect.StaticFinding{
				Checker:  d.Source,
				Severity: sev,
				Code:     d.Code,
				Message:  d.Message,
				Location: fmt.Sprintf("%s:%d:%d", vp, d.Range.Start.Line+1, d.Range.Start.Character+1),
				Proved:   d.Severity == cudalsp.SeverityError,
			})
		}
	}
	// Also ensure signature lock holds against baseline for candidate source.
	if h.kernelPath != "" && len(h.lockedEntriesForPath(h.kernelPath)) > 0 {
		if err := h.ast.editor.CheckCUDASignatureLock([]byte(h.baselineSource), []byte(cand.Source), h.lockedEntriesForPath(h.kernelPath)); err != nil {
			findings = append(findings, cudakorrect.StaticFinding{
				Checker:  "astedit.signature_lock",
				Severity: cudakorrect.SeverityError,
				Code:     "abi_mismatch",
				Message:  err.Error(),
				Location: h.kernelPath,
				Proved:   true,
			})
		}
	}
	return findings, nil
}

type profileEnvelope struct {
	Name           string          `json:"name,omitempty"`
	ArtifactDigest string          `json:"artifact_digest,omitempty"`
	TargetPath     string          `json:"target_path,omitempty"`
	TargetURI      string          `json:"target_uri,omitempty"`
	Provenance     string          `json:"provenance,omitempty"`
	Report         json.RawMessage `json:"report,omitempty"`
}

func (h *harness) attachProfileFile(profilePath string) error {
	raw, err := os.ReadFile(profilePath)
	if err != nil {
		return err
	}
	reportBytes := raw
	name := filepath.Base(profilePath)
	var prov cudalsp.ProfileProvenance

	var env profileEnvelope
	if json.Unmarshal(raw, &env) == nil && len(env.Report) > 0 {
		reportBytes = env.Report
		if env.Name != "" {
			name = env.Name
		}
		prov.ArtifactDigest = env.ArtifactDigest
		prov.TargetURI = env.TargetURI
		if prov.TargetURI == "" && env.TargetPath != "" {
			prov.TargetURI = vfsURI(path.Clean(filepath.ToSlash(env.TargetPath)))
		}
		prov.Provenance = env.Provenance
	} else {
		// Extract explicit ArtifactDigest from report items if present; never fabricate.
		var rep advise.Report
		if err := json.Unmarshal(raw, &rep); err == nil {
			for _, item := range rep.Items {
				if item.ClassifiedShare != nil {
					if d := item.ClassifiedShare.Record().Source.Identity.ArtifactDigest; d != "" {
						prov.ArtifactDigest = d
						break
					}
				}
			}
		}
	}
	if prov.Provenance == "" {
		prov.Provenance = "file:" + filepath.Base(profilePath)
	}

	if _, _, err := h.engine.AttachProfile(name, reportBytes, prov); err != nil {
		return err
	}
	h.profileAttached = true
	_ = h.vfs.SetDerived("profile/cudaprof_advise.json", reportBytes)
	return nil
}

func (h *harness) syncAllDocsLocked() {
	rev := int(h.vfs.Rev()) + 1
	files := h.vfs.List()
	present := make(map[string]bool, len(files))
	for _, info := range files {
		if info.Mode == txtar.ModeDerived && !isDerivedLSPArtifact(info.Path) {
			continue
		}
		rr, err := h.vfs.Read(info.Path, 0, 0)
		if err != nil {
			continue
		}
		uri := vfsURI(info.Path)
		present[uri] = true
		h.engine.OpenDocument(uri, info.Lang, rev, rr.Text)
	}
	for _, uri := range h.engine.Snapshot().URIs() {
		if strings.HasPrefix(uri, "cudalsp://") {
			continue
		}
		if !present[uri] {
			h.engine.CloseDocument(uri)
		}
	}
}

func isDerivedLSPArtifact(p string) bool {
	switch strings.ToLower(path.Ext(p)) {
	case ".ptx", ".sass", ".tileir", ".mlir":
		return true
	default:
		return false
	}
}

func (h *harness) syncDocLocked(p string) {
	rr, err := h.vfs.Read(p, 0, 0)
	if err != nil {
		return
	}
	h.engine.OpenDocument(vfsURI(p), rr.Lang, int(rr.Rev)+1, rr.Text)
}

func snapshotRootDir(root string) (*txtar.Archive, error) {
	info, err := os.Stat(root)
	if err != nil {
		return nil, err
	}
	if !info.IsDir() {
		return nil, fmt.Errorf("%q is not a directory", root)
	}
	absRoot, err := filepath.Abs(root)
	if err != nil {
		return nil, err
	}
	arc := &txtar.Archive{
		Comment: []byte(fmt.Sprintf("# Seeded read-only from %s\n", filepath.Base(absRoot))),
	}
	err = filepath.WalkDir(absRoot, func(p string, d fs.DirEntry, walkErr error) error {
		if walkErr != nil {
			return walkErr
		}
		name := d.Name()
		if d.IsDir() {
			if name == ".git" || name == "node_modules" {
				return filepath.SkipDir
			}
			return nil
		}
		if !d.Type().IsRegular() {
			return nil
		}
		rel, err := filepath.Rel(absRoot, p)
		if err != nil {
			return err
		}
		data, err := os.ReadFile(p)
		if err != nil {
			return err
		}
		arc.Files = append(arc.Files, txtar.File{
			Name: filepath.ToSlash(rel),
			Data: data,
		})
		return nil
	})
	if err != nil {
		return nil, err
	}
	arc.Sort()
	return arc, nil
}

func newServer(h *harness) *mcp.Server {
	var opts *mcp.ServerOptions
	if h.feedbackDir != "" {
		opts = &mcp.ServerOptions{
			Instructions: "Use send_feedback to report tool bugs, confusing errors, missing capabilities, or workflow friction. Include tool_name, experiment_label, and receipt_id when applicable, and omit secrets and raw model weights.",
		}
	}
	s := mcp.NewServer(&mcp.Implementation{Name: "cudalspmcp", Version: "0.1.0"}, opts)
	h.registerVFSTools(s)
	h.registerLSPTools(s)
	h.registerCorrectnessTools(s)
	h.registerSessionTools(s)
	h.registerAdviseTools(s)
	if h.feedbackDir != "" {
		h.registerFeedbackTools(s)
	}
	return s
}

func toolJSON(value any, failed bool, err error) (*mcp.CallToolResult, any, error) {
	if err != nil {
		payload := map[string]any{"error": err.Error()}
		if value != nil {
			payload["detail"] = value
		}
		value = payload
		failed = true
	}
	b, merr := json.Marshal(value)
	if merr != nil {
		return nil, nil, merr
	}
	return &mcp.CallToolResult{
		Content: []mcp.Content{&mcp.TextContent{Text: string(b)}},
		IsError: failed,
	}, nil, nil
}

func vfsURI(p string) string {
	if strings.HasPrefix(p, "cudalsp://") || strings.HasPrefix(p, "file://") {
		return p
	}
	clean := path.Clean(strings.TrimPrefix(filepath.ToSlash(p), "/"))
	return "file:///" + clean
}

func uriToVFSPath(uri string) string {
	if strings.HasPrefix(uri, "file:///") {
		return strings.TrimPrefix(uri, "file:///")
	}
	return uri
}

func isCUDALikePath(p string) bool {
	switch strings.ToLower(path.Ext(p)) {
	case ".cu", ".cuh":
		return true
	default:
		return false
	}
}

func sanitizeKernelName(name string) string {
	name = strings.TrimSpace(name)
	name = strings.ReplaceAll(name, "/", "_")
	name = strings.ReplaceAll(name, "\\", "_")
	name = strings.ReplaceAll(name, "..", "_")
	return name
}

func cleanCSVList(in []string) []string {
	var out []string
	seen := make(map[string]bool)
	for _, raw := range in {
		for _, part := range strings.Split(raw, ",") {
			s := strings.TrimSpace(part)
			if s == "" || seen[s] {
				continue
			}
			seen[s] = true
			out = append(out, s)
		}
	}
	slices.Sort(out)
	return out
}

func isHeaderOrCUDA(p string) bool {
	switch strings.ToLower(path.Ext(p)) {
	case ".cu", ".cuh", ".h", ".hh", ".hpp", ".hxx", ".inc":
		return true
	}
	return false
}

// directives includes continuation lines and both preprocessor spellings.
func directives(src []byte) []string {
	var out []string
	var continuation bool
	for line := range strings.SplitSeq(string(src), "\n") {
		trimmed := strings.TrimSpace(line)
		if continuation || strings.HasPrefix(trimmed, "#") || strings.HasPrefix(trimmed, "%:") {
			out = append(out, line)
			continuation = strings.HasSuffix(trimmed, "\\")
		}
	}
	return out
}

func sha256Hex(b []byte) string {
	sum := sha256.Sum256(b)
	return hex.EncodeToString(sum[:])
}

func main() {
	if len(os.Args) >= 3 && os.Args[1] == "session" && os.Args[2] == "replay" {
		if err := runSessionReplay(os.Args[3:], os.Stdout, os.Stderr); err != nil {
			fmt.Fprintln(os.Stderr, "cudalspmcp session replay:", err)
			os.Exit(1)
		}
		return
	}

	var (
		seedPath    = flag.String("seed", "", "path to seed .txtar virtual workspace archive")
		rootDir     = flag.String("root", "", "directory to snapshot read-only into VFS (alternative to -seed)")
		writable    = flag.String("writable", "", "comma-separated virtual paths agents are allowed to edit")
		lockEntries = flag.String("lock-entries", "", "comma-separated CUDA __global__ entry names with locked signatures")
		baselinePTX = flag.String("baseline-ptx", "", "frozen PTX signature for static ABI checking")
		yieldParam  = flag.Int("yield-param", -1, "PTX yield flag parameter index")
		sharedBytes = flag.Int("shared-bytes", 0, "static shared memory byte limit")
		blockX      = flag.Int("block-x", 0, "CTA width for static SASS checks")
		fixturePath = flag.String("fixture", "", "optional JSON fixture spec for HostEmu correctness checks")
		holdoutPath = flag.String("holdout-fixture", "", "private JSON fixture checked after public correctness passes")
		lspAddr     = flag.String("lsp-addr", "", "dedicated cudalsp daemon socket (loopback TCP or Unix)")
		profilePath = flag.String("profile", "", "optional cudaprof/advise JSON report attached with provenance")
		outDir      = flag.String("out-dir", "", "server-owned output directory for iter-NNN.txtar and latest.txtar")
		receiptNVCC = flag.String("receipt-nvcc", "", "offline nvcc command for device receipt emission")
		receiptArch = flag.String("receipt-arch", "sm_90", "offline device receipt cubin target")
		feedbackDir = flag.String("feedback-dir", "", "private (0700) directory for agent feedback; empty disables send_feedback")
	)
	flag.Parse()

	cfg := harnessConfig{
		SeedPath:           *seedPath,
		RootDir:            *rootDir,
		WritablePaths:      cleanCSVList([]string{*writable}),
		LockedEntries:      cleanCSVList([]string{*lockEntries}),
		FixturePath:        *fixturePath,
		HoldoutFixturePath: *holdoutPath,
		ProfilePath:        *profilePath,
		OutDir:             *outDir,
		FeedbackDir:        *feedbackDir,
		DeviceReceipt:      deviceReceiptConfig{nvcc: *receiptNVCC, arch: *receiptArch},
	}

	cfg.BaselinePTX = *baselinePTX
	cfg.SharedBytes = *sharedBytes
	cfg.BlockX = *blockX
	if *yieldParam >= 0 {
		cfg.YieldParam = yieldParam
	}

	if err := runServer(cfg, *lspAddr); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}

func runServer(cfg harnessConfig, lspAddr string) error {
	h, err := newHarness(cfg)
	if err != nil {
		return err
	}

	ctx, cancel := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer cancel()

	if lspAddr != "" {
		connectCtx, stop := context.WithTimeout(ctx, 15*time.Second)
		err := h.connectLSP(connectCtx, lspAddr)
		stop()
		if err != nil {
			return fmt.Errorf("cudalspmcp: connect LSP: %w", err)
		}
		defer h.closeRemote()
	}

	if err := newServer(h).Run(ctx, &mcp.StdioTransport{}); err != nil && !errors.Is(err, context.Canceled) {
		return fmt.Errorf("cudalspmcp: %w", err)
	}
	return nil
}
