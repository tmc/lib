package main

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"path"
	"path/filepath"
	"strings"

	"github.com/modelcontextprotocol/go-sdk/mcp"
	"github.com/tmc/lib/nvidia/x/compile/cudakorrect"
	"github.com/tmc/lib/nvidia/x/host/txtar"
	"github.com/tmc/lib/nvidia/x/nn/hostemu"
)

// FixtureConfig is the JSON file schema loaded by -fixture to construct a
// [cudakorrect.HostEmuSpec].
type FixtureConfig struct {
	FixtureID          string           `json:"fixture_id,omitempty"`
	FixtureSHA256      string           `json:"fixture_sha256,omitempty"`
	KernelPath         string           `json:"kernel_path,omitempty"`
	Entry              string           `json:"entry,omitempty"`
	Launch             string           `json:"launch,omitempty"`
	Grid               [3]int           `json:"grid,omitempty"`
	Block              [3]int           `json:"block,omitempty"`
	SharedMem          int              `json:"shared_mem,omitempty"`
	Args               []string         `json:"args,omitempty"`
	Inputs             []FixtureInput   `json:"inputs,omitempty"`
	Outputs            []FixtureOutput  `json:"outputs"`
	Flags              []string         `json:"flags,omitempty"`
	Mock               bool             `json:"mock,omitempty"`
	Schedule           hostemu.Schedule `json:"schedule,omitempty"`
	CheckSharedHazards bool             `json:"check_shared_hazards,omitempty"`
}

// FixtureInput describes one frozen input buffer in a JSON fixture.
type FixtureInput struct {
	Name  string    `json:"name"`
	CType string    `json:"ctype,omitempty"`
	F32   []float32 `json:"f32,omitempty"`
	BF16  []uint16  `json:"bf16,omitempty"`
	I32   []int32   `json:"i32,omitempty"`
	Data  []byte    `json:"data,omitempty"`
}

// FixtureOutput describes one expected output buffer and tolerance in a JSON fixture.
type FixtureOutput struct {
	Name        string                     `json:"name"`
	CType       string                     `json:"ctype,omitempty"`
	WantF32     []float32                  `json:"want_f32,omitempty"`
	WantBF16    []uint16                   `json:"want_bf16,omitempty"`
	WantI32     []int32                    `json:"want_i32,omitempty"`
	WantRoute   []int32                    `json:"want_route,omitempty"`
	Tolerance   cudakorrect.SliceTolerance `json:"tolerance,omitempty"`
	PoisonByte  byte                       `json:"poison_byte,omitempty"`
	PoisonInt32 *int32                     `json:"poison_int32,omitempty"`
}

func loadFixtureFile(p string) (*FixtureConfig, *cudakorrect.HostEmuSpec, error) {
	raw, err := os.ReadFile(p)
	if err != nil {
		return nil, nil, err
	}
	return parseFixtureJSON(raw)
}

func parseFixtureJSON(raw []byte) (*FixtureConfig, *cudakorrect.HostEmuSpec, error) {
	var cfg FixtureConfig
	if err := json.Unmarshal(raw, &cfg); err != nil {
		return nil, nil, fmt.Errorf("decode fixture json: %w", err)
	}
	spec, err := cfg.toHostEmuSpec()
	if err != nil {
		return nil, nil, err
	}
	return &cfg, spec, nil
}

func (c *FixtureConfig) toHostEmuSpec() (*cudakorrect.HostEmuSpec, error) {
	if len(c.Outputs) == 0 {
		return nil, errors.New("fixture defines no outputs")
	}

	inputs := make([]cudakorrect.HostEmuInput, 0, len(c.Inputs))
	var argOrder []string
	for _, in := range c.Inputs {
		if in.Name == "" {
			return nil, errors.New("fixture input missing name")
		}
		var hi cudakorrect.HostEmuInput
		switch {
		case len(in.F32) > 0:
			hi = cudakorrect.Float32Input(in.Name, in.F32)
		case len(in.BF16) > 0:
			hi = cudakorrect.BF16Input(in.Name, in.BF16)
		case len(in.I32) > 0:
			hi = cudakorrect.Int32Input(in.Name, in.I32)
		case len(in.Data) > 0:
			ctype := in.CType
			if ctype == "" {
				ctype = "uint8_t"
			}
			hi = cudakorrect.HostEmuInput{Name: in.Name, CType: ctype, Data: in.Data}
		default:
			return nil, fmt.Errorf("fixture input %q has no data (f32, bf16, i32, or data)", in.Name)
		}
		if in.CType != "" {
			hi.CType = in.CType
		}
		inputs = append(inputs, hi)
		argOrder = append(argOrder, in.Name)
	}

	outputs := make([]cudakorrect.HostEmuOutput, 0, len(c.Outputs))
	for _, out := range c.Outputs {
		if out.Name == "" {
			return nil, errors.New("fixture output missing name")
		}
		outputs = append(outputs, cudakorrect.HostEmuOutput{
			Name:        out.Name,
			CType:       out.CType,
			WantF32:     out.WantF32,
			WantBF16:    out.WantBF16,
			WantI32:     out.WantI32,
			WantRoute:   out.WantRoute,
			Tolerance:   out.Tolerance,
			PoisonByte:  out.PoisonByte,
			PoisonInt32: out.PoisonInt32,
		})
		argOrder = append(argOrder, out.Name)
	}

	launch := strings.TrimSpace(c.Launch)
	if launch == "" {
		if strings.TrimSpace(c.Entry) == "" {
			return nil, errors.New("fixture requires either launch or entry")
		}
		gx, gy, gz := normDim(c.Grid, [3]int{1, 1, 1})
		bx, by, bz := normDim(c.Block, [3]int{32, 1, 1})
		args := c.Args
		if len(args) == 0 {
			args = argOrder
		}
		if len(args) > 0 {
			launch = fmt.Sprintf("eg_emu_launch(dim3(%d, %d, %d), dim3(%d, %d, %d), %d, %s, %s)",
				gx, gy, gz, bx, by, bz, c.SharedMem, c.Entry, strings.Join(args, ", "))
		} else {
			launch = fmt.Sprintf("eg_emu_launch(dim3(%d, %d, %d), dim3(%d, %d, %d), %d, %s)",
				gx, gy, gz, bx, by, bz, c.SharedMem, c.Entry)
		}
	}

	return &cudakorrect.HostEmuSpec{
		Launch:        launch,
		Inputs:        inputs,
		Outputs:       outputs,
		Flags:         c.Flags,
		Mock:          c.Mock,
		Schedule:      c.Schedule,
		FixtureID:     c.FixtureID,
		FixtureSHA256: c.FixtureSHA256,
	}, nil
}

func normDim(d, def [3]int) (int, int, int) {
	if d[0] <= 0 {
		d[0] = def[0]
	}
	if d[1] <= 0 {
		d[1] = def[1]
	}
	if d[2] <= 0 {
		d[2] = def[2]
	}
	return d[0], d[1], d[2]
}

type checkCorrectnessInput struct {
	Path  string `json:"path,omitempty"`
	Label string `json:"label,omitempty"`
	Entry string `json:"entry,omitempty"`
}

type holdoutResult struct {
	SHA256 string   `json:"fixture_sha256"`
	Status string   `json:"status"`
	MaxAbs *float64 `json:"max_abs,omitempty"`
}

type oracleReport struct {
	cudakorrect.Verdict
	Holdout    *holdoutResult `json:"holdout,omitempty"`
	CheckedRev uint64         `json:"checked_rev"`
	Stale      bool           `json:"stale,omitempty"`
}

type checkCorrectnessOutput struct {
	OverallPass bool                 `json:"overall_pass"`
	Holdout     *holdoutResult       `json:"holdout,omitempty"`
	Iteration   int                  `json:"iteration"`
	Rev         uint64               `json:"rev"`
	Verdict     cudakorrect.Verdict  `json:"verdict"`
	Diff        string               `json:"diff,omitempty"`
	TxtarPath   string               `json:"txtar_path,omitempty"`
	LatestPath  string               `json:"latest_path,omitempty"`
	TxtarSHA256 string               `json:"txtar_sha256"`
	Files       []txtar.ManifestFile `json:"files"`
}

type exportTxtarInput struct {
	Filename string `json:"filename,omitempty"`
	Comment  string `json:"comment,omitempty"`
}

type exportTxtarOutput struct {
	Path       string               `json:"path,omitempty"`
	LatestPath string               `json:"latest_path,omitempty"`
	SHA256     string               `json:"sha256"`
	Rev        uint64               `json:"rev"`
	Files      []txtar.ManifestFile `json:"files"`
}

func (h *harness) registerCorrectnessTools(s *mcp.Server) {
	mcp.AddTool(s, &mcp.Tool{
		Name:        "check_correctness",
		Description: "Run staged static + HostEmu correctness verification against the server-owned fixture, update derived diagnostics/correctness files in VFS, write iter-NNN.txtar and latest.txtar to -out-dir, and return the structured verdict, per-slice errors, counterexample, and txtar SHA-256.",
	}, h.handleCheckCorrectness)

	mcp.AddTool(s, &mcp.Tool{
		Name:        "export_txtar",
		Description: "Write a complete deterministic .txtar bundle of the current virtual workspace (readonly seed files, writable edits, derived diagnostics/correctness reports, and manifest.json) to -out-dir.",
	}, h.handleExportTxtar)
}

func (h *harness) handleCheckCorrectness(ctx context.Context, _ *mcp.CallToolRequest, q checkCorrectnessInput) (*mcp.CallToolResult, any, error) {
	h.mu.Lock()
	defer h.mu.Unlock()

	kernelPath := h.kernelPath
	if strings.TrimSpace(q.Path) != "" {
		kernelPath = path.Clean(strings.TrimPrefix(q.Path, "/"))
	}
	if kernelPath == "" {
		return toolJSON(nil, true, errors.New("check_correctness: no kernel file in workspace"))
	}
	rr, err := h.vfs.Read(kernelPath, 0, 0)
	if err != nil {
		return toolJSON(nil, true, fmt.Errorf("check_correctness: read %q: %w", kernelPath, err))
	}

	entry := strings.TrimSpace(q.Entry)
	if entry == "" {
		entry = h.kernelName
	}

	if (h.holdout != nil || h.staticConfig.RequireABI) && (kernelPath != h.kernelPath || entry != h.kernelName) {
		return toolJSON(nil, true, errors.New("check_correctness: fixture fixes the kernel path and entry"))
	}

	// Collect any PTX, TileIR, or SASS artifacts present in the VFS so Stage 1
	// static analyzers inspect them alongside CUDA/LSP diagnostics.
	cand := cudakorrect.Candidate{
		Name:   h.kernelName,
		Label:  q.Label,
		Entry:  entry,
		Source: rr.Text,
	}
	for _, info := range h.vfs.List() {
		if info.Mode == txtar.ModeDerived {
			continue
		}
		fr, rerr := h.vfs.Read(info.Path, 0, 0)
		if rerr != nil {
			continue
		}
		switch info.Lang {
		case "ptx":
			if cand.PTX == "" {
				cand.PTX = fr.Text
			}
		case "tileir":
			if cand.TileIR == "" {
				cand.TileIR = fr.Text
			}
		case "sass":
			if cand.SASS == "" {
				cand.SASS = fr.Text
			}
		}
	}

	// Materialize virtual header files from VFS into an ephemeral include
	// directory so #include "..." directives resolve cleanly under nn/hostemu.
	var incFlags []string
	if h.fixture != nil {
		var incDir string
		incDir, incFlags, err = h.materializeHeadersLocked(kernelPath)
		if err != nil {
			return toolJSON(nil, true, fmt.Errorf("check_correctness: materialize headers: %w", err))
		}
		if incDir != "" {
			defer os.RemoveAll(incDir)
			origFlags := h.fixture.Flags
			h.fixture.Flags = append(append([]string(nil), origFlags...), incFlags...)
			defer func() { h.fixture.Flags = origFlags }()
		}
	}

	iter, evalErr := h.session.Submit(ctx, cand)
	h.checkedRev = h.vfs.Rev()
	h.holdoutResult = h.checkHoldout(ctx, cand, incFlags, evalErr == nil && iter.Verdict.Pass)
	receiptErr := evalErr
	if h.holdoutResult != nil && h.holdoutResult.Status != "pass" {
		receiptErr = errors.New("holdout did not pass")
	}
	h.lastDeviceReceipt = h.buildDeviceReceipt(ctx, kernelPath, entry, iter, receiptErr)

	// Populate derived VFS files for the snapshot bundle.
	if err := h.updateDerivedArtifactsLocked(&iter); err != nil {
		return toolJSON(nil, true, fmt.Errorf("check_correctness: update derived files: %w", err))
	}

	header := h.bundleHeaderLocked(&iter)
	snapArc, err := h.snapshotWithDeviceReceipt(header)
	if err != nil {
		return toolJSON(nil, true, err)
	}
	formatted := txtar.Format(snapArc)
	archiveSHA := sha256Hex(formatted)
	manifest := snapArc.Manifest()

	var txtarPath, latestPath string
	if h.outDir != "" {
		iterName := fmt.Sprintf("iter-%03d.txtar", iter.Record.Iteration)
		txtarPath = filepath.Join(h.outDir, iterName)
		latestPath = filepath.Join(h.outDir, "latest.txtar")
		if err := writeFileAtomic(txtarPath, formatted); err != nil {
			return toolJSON(nil, true, fmt.Errorf("check_correctness: write %s: %w", iterName, err))
		}
		if err := writeFileAtomic(latestPath, formatted); err != nil {
			return toolJSON(nil, true, fmt.Errorf("check_correctness: write latest.txtar: %w", err))
		}
	}

	out := checkCorrectnessOutput{
		OverallPass: evalErr == nil && iter.Verdict.Pass && (h.holdoutResult == nil || h.holdoutResult.Status == "pass"),
		Holdout:     h.holdoutResult,
		Iteration:   iter.Record.Iteration,
		Rev:         h.vfs.Rev(),
		Verdict:     iter.Verdict,
		Diff:        iter.Diff,
		TxtarPath:   txtarPath,
		LatestPath:  latestPath,
		TxtarSHA256: archiveSHA,
		Files:       manifest.Files,
	}
	h.recordAttemptCheckLocked(out, evalErr)
	if evalErr != nil {
		return toolJSON(out, true, evalErr)
	}
	return toolJSON(out, false, nil)
}

func (h *harness) handleExportTxtar(_ context.Context, _ *mcp.CallToolRequest, q exportTxtarInput) (*mcp.CallToolResult, any, error) {
	h.mu.Lock()
	defer h.mu.Unlock()

	var last *cudakorrect.Iteration
	if hist := h.session.History(); len(hist) != 0 {
		last = &hist[len(hist)-1]
	}
	if err := h.updateDerivedArtifactsLocked(last); err != nil {
		return toolJSON(nil, true, fmt.Errorf("export_txtar: update derived files: %w", err))
	}

	header := h.bundleHeaderLocked(last)
	if strings.TrimSpace(q.Comment) != "" {
		header += "# note:         " + strings.ReplaceAll(strings.TrimSpace(q.Comment), "\n", " ") + "\n"
	}

	snapArc, err := h.snapshotWithDeviceReceipt(header)
	if err != nil {
		return toolJSON(nil, true, err)
	}
	formatted := txtar.Format(snapArc)
	archiveSHA := sha256Hex(formatted)
	manifest := snapArc.Manifest()

	var outPath, latestPath string
	if h.outDir != "" {
		name, err := cleanOutFilename(q.Filename, h.vfs.Rev())
		if err != nil {
			return toolJSON(nil, true, fmt.Errorf("export_txtar: %w", err))
		}
		outPath = filepath.Join(h.outDir, name)
		latestPath = filepath.Join(h.outDir, "latest.txtar")
		if err := writeFileAtomic(outPath, formatted); err != nil {
			return toolJSON(nil, true, fmt.Errorf("export_txtar: write %s: %w", name, err))
		}
		if err := writeFileAtomic(latestPath, formatted); err != nil {
			return toolJSON(nil, true, fmt.Errorf("export_txtar: write latest.txtar: %w", err))
		}
	}

	return toolJSON(exportTxtarOutput{
		Path:       outPath,
		LatestPath: latestPath,
		SHA256:     archiveSHA,
		Rev:        h.vfs.Rev(),
		Files:      manifest.Files,
	}, false, nil)
}

func (h *harness) updateDerivedArtifactsLocked(iter *cudakorrect.Iteration) error {
	// Always refresh LSP diagnostics across all open workspace documents.
	snap := h.engine.Snapshot()
	diagPayload := collectDiagnostics(snap, h.vfs.Rev(), "")
	diagJSON, err := json.MarshalIndent(diagPayload, "", "  ")
	if err != nil {
		return err
	}
	if err := h.vfs.SetDerived("diagnostics/lsp_diagnostics.json", append(diagJSON, '\n')); err != nil {
		return err
	}

	if len(snap.Links) > 0 {
		links, err := json.MarshalIndent(snap.Links, "", "  ")
		if err != nil {
			return err
		}
		if err := h.vfs.SetDerived("diagnostics/provenance.json", append(links, '\n')); err != nil {
			return err
		}
	}

	// Refresh baseline, candidate, and diff derived kernel artifacts when present.
	if h.kernelPath != "" {
		if rr, rerr := h.vfs.Read(h.kernelPath, 0, 0); rerr == nil {
			basePath := fmt.Sprintf("kernel/%s.baseline.cu", h.kernelName)
			candPath := fmt.Sprintf("kernel/%s.candidate.cu", h.kernelName)
			diffPath := fmt.Sprintf("kernel/%s.diff", h.kernelName)
			diffText := cudakorrect.UnifiedDiff(basePath, candPath, h.baselineSource, rr.Text)
			if err := h.vfs.SetDerived(basePath, []byte(h.baselineSource)); err != nil {
				return err
			}
			if err := h.vfs.SetDerived(candPath, []byte(rr.Text)); err != nil {
				return err
			}
			if err := h.vfs.SetDerived(diffPath, []byte(diffText)); err != nil {
				return err
			}
		}
	}

	baseline, err := h.vfs.SnapshotAt(0, "")
	if err != nil {
		return err
	}
	original := make(map[string][]byte, len(baseline.Files))
	for _, f := range baseline.Files {
		original[f.Name] = f.Data
	}
	var workspaceDiff strings.Builder
	for _, f := range h.vfs.List() {
		if f.Mode != txtar.ModeWritable {
			continue
		}
		current, err := h.vfs.Read(f.Path, 0, 0)
		if err != nil {
			return err
		}
		workspaceDiff.WriteString(cudakorrect.UnifiedDiff("a/"+f.Path, "b/"+f.Path, string(original[f.Path]), current.Text))
	}
	if err := h.vfs.SetDerived("kernel/workspace.diff", []byte(workspaceDiff.String())); err != nil {
		return err
	}

	if iter != nil {
		findings := iter.Verdict.StaticFindings
		if findings == nil {
			findings = []cudakorrect.StaticFinding{}
		}
		staticJSON, err := json.MarshalIndent(findings, "", "  ")
		if err != nil {
			return err
		}
		if err := h.vfs.SetDerived("diagnostics/static.json", append(staticJSON, '\n')); err != nil {
			return err
		}

		oracleJSON, err := json.MarshalIndent(oracleReport{
			Verdict: iter.Verdict, Holdout: h.holdoutResult, CheckedRev: h.checkedRev,
			Stale: h.checkedRev != h.vfs.Rev(),
		}, "", "  ")
		if err != nil {
			return err
		}
		if err := h.vfs.SetDerived("correctness/oracle_report.json", append(oracleJSON, '\n')); err != nil {
			return err
		}

		jsonl, err := h.session.IterationsJSONL()
		if err != nil {
			return err
		}
		if err := h.vfs.SetDerived("correctness/iterations.jsonl", jsonl); err != nil {
			return err
		}
	}
	return nil
}

func (h *harness) bundleHeaderLocked(iter *cudakorrect.Iteration) string {
	var b strings.Builder
	rev := h.vfs.Rev()
	fmt.Fprintln(&b, "# Kernel Correctness Iteration Bundle")
	fmt.Fprintf(&b, "# run_id:       %s\n", h.runID)
	fmt.Fprintf(&b, "# kernel:       %s (vfs_rev=%d)\n", h.kernelName, rev)
	if iter != nil {
		status := "REJECTED"
		reason := iter.Verdict.Reason
		outcome := string(iter.Verdict.Outcome)
		switch {
		case rev != h.checkedRev:
			status, outcome, reason = "STALE", "workspace_changed", ""
		case h.holdoutResult != nil && iter.Verdict.Pass && h.holdoutResult.Status != "pass":
			outcome, reason = h.holdoutResult.Status, ""
		case iter.Verdict.Pass:
			status = "PASSED"
		}
		if reason != "" {
			outcome += ": " + strings.Join(strings.Fields(reason), " ")
		}
		fmt.Fprintf(&b, "# iteration:    %d\n", iter.Record.Iteration)
		fmt.Fprintf(&b, "# verdict:      %s (%s)\n", status, outcome)
		if iter.Verdict.FixtureSHA256 != "" {
			fmt.Fprintf(&b, "# fixture_sha:  %s\n", iter.Verdict.FixtureSHA256)
		}
		if iter.Verdict.SourceSHA256 != "" {
			fmt.Fprintf(&b, "# source_sha:   %s\n", iter.Verdict.SourceSHA256)
		}
	}
	fmt.Fprintln(&b, "# timing:       unmeasured (correctness-only harness)")
	return b.String()
}

func cleanOutFilename(raw string, rev uint64) (string, error) {
	name := strings.TrimSpace(raw)
	if name == "" {
		return fmt.Sprintf("export-rev%03d.txtar", rev), nil
	}
	if strings.ContainsAny(name, "/\\") || strings.Contains(name, "..") || name == "." {
		return "", fmt.Errorf("invalid filename %q: must be a plain filename without path separators", raw)
	}
	if strings.HasPrefix(name, "iter-") || name == "latest" || name == "latest.txtar" {
		return "", errors.New("filename is reserved for server snapshots")
	}
	if !strings.HasSuffix(name, ".txtar") {
		name += ".txtar"
	}
	return name, nil
}

func writeFileAtomic(dst string, data []byte) error {
	dir := filepath.Dir(dst)
	tmp, err := os.CreateTemp(dir, ".cudalspmcp-*.tmp")
	if err != nil {
		return err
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
		return err
	}
	if err := tmp.Close(); err != nil {
		return err
	}
	if err := os.Rename(tmpName, dst); err != nil {
		return err
	}
	cleanup = false
	return nil
}

func (h *harness) materializeHeadersLocked(kernelPath string) (string, []string, error) {
	var headers []txtar.FileInfo
	for _, info := range h.vfs.List() {
		if info.Mode == txtar.ModeDerived {
			continue
		}
		switch strings.ToLower(path.Ext(info.Path)) {
		case ".h", ".hh", ".hpp", ".hxx", ".cuh", ".inc":
			headers = append(headers, info)
		}
	}
	if len(headers) == 0 {
		return "", nil, nil
	}
	dir, err := os.MkdirTemp("", "cudalspmcp-headers-*")
	if err != nil {
		return "", nil, err
	}
	for _, hdr := range headers {
		rr, err := h.vfs.Read(hdr.Path, 0, 0)
		if err != nil {
			_ = os.RemoveAll(dir)
			return "", nil, err
		}
		dst := filepath.Join(dir, filepath.FromSlash(hdr.Path))
		if err := os.MkdirAll(filepath.Dir(dst), 0o755); err != nil {
			_ = os.RemoveAll(dir)
			return "", nil, err
		}
		if err := os.WriteFile(dst, []byte(rr.Text), 0o644); err != nil {
			_ = os.RemoveAll(dir)
			return "", nil, err
		}
	}
	flags := []string{"-I" + dir}
	if kd := path.Dir(kernelPath); kd != "" && kd != "." {
		flags = append(flags, "-I"+filepath.Join(dir, filepath.FromSlash(kd)))
	}
	return dir, flags, nil
}

func (h *harness) checkHoldout(ctx context.Context, candidate cudakorrect.Candidate, flags []string, publicPass bool) *holdoutResult {
	if h.holdout == nil {
		return nil
	}
	result := &holdoutResult{SHA256: h.holdoutSHA, Status: "not_run"}
	if !publicPass {
		return result
	}
	spec := *h.holdout
	spec.Flags = append(append([]string(nil), spec.Flags...), flags...)
	v, err := cudakorrect.RunHostEmu(ctx, spec, candidate)
	if err != nil {
		result.Status = "error"
		return result
	}
	result.Status = "holdout_mismatch"
	if v.Pass {
		result.Status = "pass"
		if h.holdoutHazards && checkSharedHazards(ctx, spec, candidate.Source) != nil {
			result.Status = "holdout_mismatch"
		}
	}
	var maxAbs float64
	for _, slice := range v.Slices {
		if slice.NonFinite != 0 || math.IsNaN(slice.MaxAbs) || math.IsInf(slice.MaxAbs, 0) {
			return result
		}
		maxAbs = max(maxAbs, slice.MaxAbs)
	}
	if v.Outcome == "compile_error" || v.Outcome == "harness_error" {
		result.Status = "error"
	}
	if len(v.Slices) > 0 {
		result.MaxAbs = &maxAbs
	}
	return result
}

// invalidateLatestLocked retires the previous published result after a VFS edit.
// Numbered check snapshots remain available as iteration history.
func (h *harness) invalidateLatestLocked() error {
	if h.outDir == "" {
		return nil
	}
	err := os.Remove(filepath.Join(h.outDir, "latest.txtar"))
	if err != nil && !os.IsNotExist(err) {
		return fmt.Errorf("invalidate latest snapshot: %w", err)
	}
	return nil
}
