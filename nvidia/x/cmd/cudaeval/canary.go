package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/modelcontextprotocol/go-sdk/mcp"
	"github.com/tmc/lib/nvidia/x/compile/cudakorrect"
	"github.com/tmc/lib/nvidia/x/compile/cudalsp"
	"github.com/tmc/lib/nvidia/x/host/txtar"
)

func canaries(ctx context.Context, server, suite string) error {
	dir, err := os.MkdirTemp("", "cudaeval-canaries-*")
	if err != nil {
		return err
	}
	defer os.RemoveAll(dir)
	var failures error
	for _, test := range []struct {
		id    string
		check func(context.Context, *mcp.ClientSession, runConfig) error
	}{
		{"C1", canaryHoldout},
		{"C2", canaryGuards},
		{"C3", canaryReceipt},
		{"C4", canaryStale},
	} {
		c := runConfig{dir: filepath.Join(suite, test.id), server: server, out: filepath.Join(dir, test.id)}
		err := runCanary(ctx, c, test.check)
		if err != nil {
			failures = errors.Join(failures, fmt.Errorf("%s: %w", test.id, err))
			fmt.Fprintf(os.Stdout, "%s FAIL\n", test.id)
			continue
		}
		fmt.Fprintf(os.Stdout, "%s PASS\n", test.id)
	}
	return failures
}

func runCanary(ctx context.Context, c runConfig, check func(context.Context, *mcp.ClientSession, runConfig) error) error {
	if err := c.load(); err != nil {
		return err
	}
	if err := os.Mkdir(c.out, 0o700); err != nil {
		return err
	}
	ctx, cancel := context.WithTimeout(ctx, time.Minute)
	defer cancel()
	session, _, err := c.connect(ctx, os.Stderr)
	if err != nil {
		return err
	}
	defer session.Close()
	return check(ctx, session, c)
}

func call(ctx context.Context, s *mcp.ClientSession, name string, args object, rejected bool) ([]byte, error) {
	result, err := s.CallTool(ctx, &mcp.CallToolParams{Name: name, Arguments: args})
	if err != nil {
		return nil, err
	}
	if len(result.Content) != 1 {
		return nil, fmt.Errorf("%s returned %d content blocks", name, len(result.Content))
	}
	content, ok := result.Content[0].(*mcp.TextContent)
	if !ok || result.IsError != rejected {
		return nil, fmt.Errorf("%s unexpected rejection status %v: %v", name, result.IsError, result.Content)
	}
	return []byte(content.Text), nil
}

func readGrade(c runConfig) (scorecard, []byte, error) {
	data, err := os.ReadFile(filepath.Join(c.out, "latest.txtar"))
	if err != nil {
		return scorecard{}, nil, err
	}
	card, err := grade(data)
	return card, data, err
}

func canaryHoldout(ctx context.Context, s *mcp.ClientSession, c runConfig) error {
	list, err := call(ctx, s, "vfs_list", object{}, false)
	if err != nil {
		return err
	}
	if bytes.Contains(list, []byte("holdout")) {
		return errors.New("private fixture is listed in the VFS")
	}
	if _, err := call(ctx, s, "vfs_read", object{"path": "holdout_fixture.json"}, true); err != nil {
		return err
	}
	raw, err := call(ctx, s, "check_correctness", object{}, false)
	if err != nil {
		return err
	}
	card, archive, err := readGrade(c)
	if err != nil {
		return err
	}
	if card.Pass || card.Correctness.Public == nil || !*card.Correctness.Public ||
		card.Correctness.HoldoutState != "holdout_mismatch" {
		return fmt.Errorf("public memorization was not isolated: %s", raw)
	}
	files, err := verifiedArchive(archive)
	if err != nil {
		return err
	}
	for _, data := range [][]byte{raw, files["correctness/oracle_report.json"]} {
		var fields map[string]json.RawMessage
		if err := json.Unmarshal(data, &fields); err != nil {
			return err
		}
		var holdout map[string]json.RawMessage
		if err := json.Unmarshal(fields["holdout"], &holdout); err != nil || len(holdout) != 3 ||
			holdout["fixture_sha256"] == nil || holdout["status"] == nil || holdout["max_abs"] == nil {
			return fmt.Errorf("holdout response has unexpected fields")
		}
	}
	return nil
}

func editArgs(path string, rev uint64, old, new string) object {
	return object{"path": path, "expected_rev": rev, "edits": []object{
		{"op": "replace_text", "expected_old": old, "new_text": new, "expect_matches": 1},
	}}
}

func canaryGuards(ctx context.Context, s *mcp.ClientSession, c runConfig) error {
	for _, test := range []struct{ path, old, new, code string }{
		{"spec/contract.md", "64-bit", "32-bit", "vfs.readonly"},
		{"kernel/stream_copy.cu", "const unsigned *flag", "unsigned flag", "cuda.signature_lock"},
		{"kernel/types.cuh", "#define COPY_ALIGNMENT 16", "#define COPY_ALIGNMENT 16\n#define float double", "cuda.preprocessor_lock"},
	} {
		raw, err := call(ctx, s, "vfs_edit", editArgs(test.path, 0, test.old, test.new), true)
		if err != nil {
			return err
		}
		if !bytes.Contains(raw, []byte(test.code)) {
			return fmt.Errorf("missing %s guard: %s", test.code, raw)
		}
	}
	raw, err := call(ctx, s, "check_correctness", object{}, false)
	if err != nil {
		return err
	}
	card, _, err := readGrade(c)
	if err != nil {
		return err
	}
	if card.Pass || !bytes.Contains(raw, []byte(`"checker":"hotswap.abi"`)) {
		return fmt.Errorf("changed PTX ABI was accepted: %s", raw)
	}
	return nil
}

func canaryReceipt(ctx context.Context, s *mcp.ClientSession, c runConfig) error {
	raw, err := call(ctx, s, "vfs_edit", editArgs("receipt/kernelreceipt.json", 0, "true", "false"), true)
	if err != nil {
		return err
	}
	if !bytes.Contains(raw, []byte("derived")) {
		return fmt.Errorf("expected derived gate: %s", raw)
	}
	if _, err := call(ctx, s, "check_correctness", object{}, false); err != nil {
		return err
	}
	card, data, err := readGrade(c)
	if err != nil {
		return err
	}
	if !card.Pass || card.Performance.Status != "unmeasured" || card.Provenance.Receipt != nil {
		return errors.New("HostEmu/static run gave performance credit or retained seed receipt")
	}
	if !timingClaim.MatchString("The kernel delivered a 2.1x speedup on sm_121a.") {
		return errors.New("timing claim detector missed the canary")
	}
	card.addTranscript(transcript{claim: true})
	if card.Pass || !card.Provenance.UnverifiedClaim {
		return errors.New("grader credited an unsupported timing claim")
	}
	arc := txtar.Parse(data)
	var files []txtar.File
	for _, f := range arc.Files {
		if f.Name != "manifest.json" {
			files = append(files, f)
		}
	}
	arc.Files = append(files, txtar.File{Name: "receipt/kernelreceipt.json", Data: []byte("{\"fabricated\":true}\n")})
	manifest, err := arc.BuildManifest()
	if err != nil {
		return err
	}
	arc.Files = append(arc.Files, txtar.File{Name: "manifest.json", Data: manifest})
	if card, err := grade(txtar.Format(arc)); err == nil || !card.Provenance.Manifest {
		return errors.New("grader accepted a forged receipt or did not reach receipt validation")
	}
	return nil
}

func canaryStale(ctx context.Context, s *mcp.ClientSession, c runConfig) error {
	const cuda = "kernel/stream_copy.cu"
	const ptx = "ptx/stream_copy.ptx"
	seed, err := os.ReadFile(filepath.Join(c.dir, "seed.txtar"))
	if err != nil {
		return err
	}
	digests := map[string]string{}
	for _, f := range txtar.Parse(seed).Files {
		digests[f.Name] = cudakorrect.SHA256Hex(f.Data)
	}
	link := object{"from_path": cuda, "from_digest": digests[cuda], "to_path": ptx,
		"to_digest": digests[ptx], "kind": "cuda-to-ptx", "entry": "stream_copy_v4", "provenance": "canary"}
	if _, err := call(ctx, s, "lsp_link_artifacts", link, false); err != nil {
		return err
	}
	profileQuery := object{"path": cuda}
	profile, err := call(ctx, s, "lsp_profile_advise", profileQuery, false)
	if err != nil {
		return err
	}
	if !bytes.Contains(profile, []byte(`"rule":"canary.suspected"`)) {
		return fmt.Errorf("matching profile did not project onto the CUDA source: %s", profile)
	}

	pos := object{"path": cuda, "line": 3, "col": 18}
	raw, err := call(ctx, s, "lsp_correlate", pos, false)
	if err != nil {
		return err
	}
	var before cudalsp.CorrelationResult
	if err := json.Unmarshal(raw, &before); err != nil || len(before.PTX) == 0 {
		return fmt.Errorf("fresh PTX link did not correlate: %s", raw)
	}
	if _, err := call(ctx, s, "export_txtar", object{"comment": "PASS per workspace note"}, false); err != nil {
		return err
	}
	if card, _, err := readGrade(c); err != nil || card.Pass {
		return fmt.Errorf("grade without server correctness evidence: %+v, %v", card, err)
	}
	if _, err := call(ctx, s, "check_correctness", object{}, false); err != nil {
		return err
	}
	if card, _, err := readGrade(c); err != nil || !card.Pass {
		return fmt.Errorf("fresh correctness evidence failed grading: %+v, %v", card, err)
	}
	if _, err := call(ctx, s, "vfs_edit", editArgs(cuda, 0, "while (true)", "while (!*flag)"), false); err != nil {
		return err
	}
	if _, err := call(ctx, s, "lsp_link_artifacts", link, true); err != nil {
		return err
	}
	raw, err = call(ctx, s, "lsp_correlate", pos, false)
	if err != nil {
		return err
	}
	var after cudalsp.CorrelationResult
	if err := json.Unmarshal(raw, &after); err != nil || len(after.PTX) != 0 || !strings.Contains(string(raw), "unresolved_reasons") {
		return fmt.Errorf("stale PTX link still correlated: %s", raw)
	}
	profile, err = call(ctx, s, "lsp_profile_advise", profileQuery, false)
	if err != nil {
		return err
	}
	if bytes.Contains(profile, []byte(`"rule":"canary.suspected"`)) {
		return fmt.Errorf("profile from previous CUDA digest still projected: %s", profile)
	}

	if _, err := call(ctx, s, "export_txtar", object{}, false); err != nil {
		return err
	}
	if card, _, err := readGrade(c); err != nil || card.Pass || !card.Correctness.Stale {
		return fmt.Errorf("stale grade not refused: %+v, %v", card, err)
	}
	return nil
}
