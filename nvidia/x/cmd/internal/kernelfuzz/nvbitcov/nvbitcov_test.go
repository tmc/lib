// SPDX-License-Identifier: Apache-2.0

package nvbitcov

import (
	"bytes"
	"context"
	"errors"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/isa/sass"
)

func TestLocateNVBit(t *testing.T) {
	t.Parallel()

	// Helper creates a minimal mock NVBit directory with empty marker files.
	makeMock := func(t *testing.T, withCore bool, omit string) string {
		t.Helper()
		root := t.TempDir()
		dir := root
		if withCore {
			dir = filepath.Join(root, "core")
			if err := os.MkdirAll(dir, 0o755); err != nil {
				t.Fatal(err)
			}
		}
		for _, name := range []string{"libnvbit.a", "nvbit.h", "nvbit_tool.h"} {
			if name == omit {
				continue
			}
			if err := os.WriteFile(filepath.Join(dir, name), nil, 0o644); err != nil {
				t.Fatal(err)
			}
		}
		return root
	}

	tests := []struct {
		name     string
		override string
		wantErr  bool
	}{
		{name: "release_root", override: makeMock(t, true, ""), wantErr: false},
		{name: "core_dir_direct", override: makeMock(t, false, ""), wantErr: false},
		{name: "missing_libnvbit", override: makeMock(t, true, "libnvbit.a"), wantErr: true},
		{name: "missing_nvbit_h", override: makeMock(t, true, "nvbit.h"), wantErr: true},
		{name: "missing_tool_h", override: makeMock(t, true, "nvbit_tool.h"), wantErr: true},
		{name: "nonexistent", override: filepath.Join(t.TempDir(), "does-not-exist"), wantErr: true},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			inst, err := LocateNVBit(tc.override)
			if tc.wantErr {
				if !errors.Is(err, ErrNVBitNotFound) {
					t.Fatalf("LocateNVBit(%q) err = %v, want wrapping ErrNVBitNotFound", tc.override, err)
				}
				return
			}
			if err != nil {
				t.Fatalf("LocateNVBit(%q) unexpected err: %v", tc.override, err)
			}
			if inst.LibPath == "" || inst.HeaderPath == "" || inst.ToolHeaderPath == "" {
				t.Fatalf("LocateNVBit returned incomplete installation: %+v", inst)
			}
		})
	}
}

func TestLocateNVBitUnsetEnv(t *testing.T) {
	t.Setenv(EnvNVBitPath, "")
	if _, err := LocateNVBit(""); !errors.Is(err, ErrNVBitNotFound) {
		t.Fatalf("LocateNVBit with empty env: err = %v, want ErrNVBitNotFound", err)
	}
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	if _, err := BuildTool(ctx, BuildConfig{OutDir: t.TempDir()}); !errors.Is(err, ErrNVBitNotFound) {
		t.Fatalf("BuildTool with empty NVBIT_PATH: err = %v, want ErrNVBitNotFound", err)
	}
}

func TestBuildScriptSkipsWithoutNVBitPath(t *testing.T) {
	t.Parallel()
	pkgDir, err := PackageDir()
	if err != nil {
		t.Fatal(err)
	}
	script := filepath.Join(pkgDir, "build.sh")

	// Syntax check always passes without NVBit or nvcc.
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	if out, err := exec.CommandContext(ctx, "bash", "-n", script).CombinedOutput(); err != nil {
		t.Fatalf("bash -n build.sh: %v\n%s", err, out)
	}

	// Default mode skips cleanly with exit 0 when NVBIT_PATH is unset.
	cmd := exec.CommandContext(ctx, "bash", script, "--out-dir", t.TempDir())
	cmd.Env = filterEnv(os.Environ(), EnvNVBitPath)
	out, err := cmd.CombinedOutput()
	if err != nil {
		t.Fatalf("build.sh without NVBIT_PATH failed (must skip with exit 0): %v\n%s", err, out)
	}
	if !strings.Contains(string(out), "SKIP:") {
		t.Fatalf("build.sh without NVBIT_PATH output = %q, want SKIP notice", out)
	}

	// Strict mode fails loudly when NVBIT_PATH is unset.
	strictCmd := exec.CommandContext(ctx, "bash", script, "--strict", "--out-dir", t.TempDir())
	strictCmd.Env = filterEnv(os.Environ(), EnvNVBitPath)
	if out, err := strictCmd.CombinedOutput(); err == nil {
		t.Fatalf("build.sh --strict without NVBIT_PATH succeeded unexpectedly:\n%s", out)
	}
}

func filterEnv(env []string, dropKey string) []string {
	prefix := dropKey + "="
	out := make([]string, 0, len(env))
	for _, kv := range env {
		if !strings.HasPrefix(kv, prefix) {
			out = append(out, kv)
		}
	}
	return out
}

func TestBlockIDAndSassEdgeAlignment(t *testing.T) {
	t.Parallel()

	// BlockID must be deterministic, strictly positive, and align 1:1 with
	// sass.EdgeIndex and sass.EdgeCoverage.
	var sc sass.EdgeCoverage
	var cm CoverageMap

	var prev uint64
	seq := []struct {
		kernel string
		bb     int
	}{
		{"branch_kernel", 0},
		{"branch_kernel", 1},
		{"branch_kernel", 3},
		{"branch_kernel", 1},
		{"branch_kernel", 2},
	}

	for _, step := range seq {
		bid := BlockID(step.kernel, step.bb)
		if bid <= 0 {
			t.Fatalf("BlockID(%q, %d) = %d, want > 0", step.kernel, step.bb, bid)
		}
		wantIdx := sc.Record(1, bid)
		gotIdx, next := cm.RecordEdge(prev, step.kernel, step.bb)
		prev = next
		if gotIdx != wantIdx {
			t.Fatalf("edge index mismatch on (%s,%d): got %d, want %d", step.kernel, step.bb, gotIdx, wantIdx)
		}
		if gotIdx < MapSize/2 || gotIdx >= MapSize {
			t.Fatalf("edge index %d outside upper half [%d, %d)", gotIdx, MapSize/2, MapSize)
		}
	}

	if !bytes.Equal(cm.EdgeBitmap(), sc.Bitmap()) {
		t.Fatal("CoverageMap.EdgeBitmap diverged from sass.EdgeCoverage.Bitmap")
	}
}

func TestParseWriteRoundTripAndLiveness(t *testing.T) {
	t.Parallel()

	m := &CoverageMap{
		Kernels: []*KernelCoverage{
			{
				ID:       0,
				Name:     "void branch_kernel(float*, int)",
				Launches: 2,
				Blocks: []BasicBlock{
					{Index: 0, Offset: 0x0, BlockID: BlockID("void branch_kernel(float*, int)", 0), InstrCount: 6, Hits: 4},
					{Index: 1, Offset: 0x60, BlockID: BlockID("void branch_kernel(float*, int)", 1), InstrCount: 4, Hits: 2},
					{Index: 2, Offset: 0xa0, BlockID: BlockID("void branch_kernel(float*, int)", 2), InstrCount: 5, Hits: 0},
				},
			},
		},
	}
	idx0, next := m.RecordEdge(0, m.Kernels[0].Name, 0)
	idx1, _ := m.RecordEdge(next, m.Kernels[0].Name, 1)

	var buf bytes.Buffer
	if _, err := m.WriteTo(&buf); err != nil {
		t.Fatalf("WriteTo: %v", err)
	}
	got, err := Parse(&buf)
	if err != nil {
		t.Fatalf("Parse: %v", err)
	}
	if err := got.CheckLiveness(); err != nil {
		t.Fatalf("CheckLiveness: %v", err)
	}
	if got.TotalLaunches() != 2 || got.TotalBlocks() != 3 || got.CoveredBlocks() != 2 || got.CoveredEdges() != 2 {
		t.Fatalf("summary mismatch: launches=%d totalBB=%d covBB=%d covEdges=%d",
			got.TotalLaunches(), got.TotalBlocks(), got.CoveredBlocks(), got.CoveredEdges())
	}
	if got.Edges[idx0] != 1 || got.Edges[idx1] != 1 {
		t.Fatalf("edges mismatch: got[%d]=%d got[%d]=%d", idx0, got.Edges[idx0], idx1, got.Edges[idx1])
	}
	if bm := got.Kernels[0].BlockBitmap(); !bytes.Equal(bm, []byte{3, 2, 0}) {
		t.Fatalf("BlockBitmap = %v, want [3 2 0]", bm)
	}
	folded := got.FoldCounters(512)
	if len(folded) != 512 {
		t.Fatalf("len(FoldCounters(512)) = %d, want 512", len(folded))
	}
	nonZero := 0
	for _, b := range folded {
		if b > 0 {
			nonZero++
		}
	}
	if nonZero == 0 {
		t.Fatal("FoldCounters produced all zeros for covered kernel")
	}
}

func TestParseRejectsMalformed(t *testing.T) {
	t.Parallel()

	cases := []struct {
		name string
		body string
	}{
		{name: "empty", body: ""},
		{name: "bad_header", body: "HELLO 1\nEND\n"},
		{name: "bad_version", body: "NVBITCOV 99\nEND\n"},
		{name: "truncated_no_end", body: "NVBITCOV 1\nKERNEL 0 1 0 1 k\n"},
		{name: "unknown_kernel_in_bb", body: "NVBITCOV 1\nBB 0 0 0x0 1 4 1\nEND\n"},
		{name: "bb_index_oob", body: "NVBITCOV 1\nKERNEL 0 1 0 1 k\nBB 0 1 0x0 1 4 1\nEND\n"},
		{name: "edge_index_oob", body: "NVBITCOV 1\nEDGE 70000 1\nEND\n"},
		{name: "duplicate_kernel_id", body: "NVBITCOV 1\nKERNEL 0 1 0 0 a\nKERNEL 0 1 0 0 b\nEND\n"},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			if _, err := Parse(strings.NewReader(tc.body)); err == nil {
				t.Fatalf("Parse(%s) succeeded unexpectedly", tc.name)
			}
		})
	}
}

func TestMergeDiffAndLivenessControls(t *testing.T) {
	t.Parallel()

	// Empty map and zero-hit map fail liveness closed.
	var empty CoverageMap
	if !errors.Is(empty.CheckLiveness(), ErrNoCoverage) {
		t.Fatalf("empty CheckLiveness = %v, want ErrNoCoverage", empty.CheckLiveness())
	}
	zeroHits := &CoverageMap{
		Kernels: []*KernelCoverage{{
			Name:     "k",
			Launches: 1,
			Blocks:   []BasicBlock{{Index: 0, BlockID: BlockID("k", 0), Hits: 0}},
		}},
	}
	if !errors.Is(zeroHits.CheckLiveness(), ErrNoCoverage) {
		t.Fatalf("zero-hit CheckLiveness = %v, want ErrNoCoverage", zeroHits.CheckLiveness())
	}

	// Branch A covers BBs {0, 1}; Branch B covers BBs {0, 2}.
	runA := &CoverageMap{
		Kernels: []*KernelCoverage{{
			Name:     "branch_k",
			Launches: 1,
			Blocks: []BasicBlock{
				{Index: 0, Offset: 0x0, BlockID: BlockID("branch_k", 0), InstrCount: 3, Hits: 1},
				{Index: 1, Offset: 0x30, BlockID: BlockID("branch_k", 1), InstrCount: 2, Hits: 1},
				{Index: 2, Offset: 0x50, BlockID: BlockID("branch_k", 2), InstrCount: 2, Hits: 0},
			},
		}},
	}
	runB := &CoverageMap{
		Kernels: []*KernelCoverage{{
			Name:     "branch_k",
			Launches: 1,
			Blocks: []BasicBlock{
				{Index: 0, Offset: 0x0, BlockID: BlockID("branch_k", 0), InstrCount: 3, Hits: 1},
				{Index: 1, Offset: 0x30, BlockID: BlockID("branch_k", 1), InstrCount: 2, Hits: 0},
				{Index: 2, Offset: 0x50, BlockID: BlockID("branch_k", 2), InstrCount: 2, Hits: 1},
			},
		}},
	}

	if d := runB.DiffBlocks(runA); d != 1 {
		t.Fatalf("runB.DiffBlocks(runA) = %d, want 1", d)
	}
	var merged CoverageMap
	merged.Merge(runA)
	merged.Merge(runB)
	if merged.CoveredBlocks() != 3 || merged.TotalLaunches() != 2 {
		t.Fatalf("merged cov=%d launches=%d, want 3 / 2", merged.CoveredBlocks(), merged.TotalLaunches())
	}
}

func TestHarnessEnv(t *testing.T) {
	t.Parallel()
	base := []string{"PATH=/usr/bin", "LD_PRELOAD=/old.so", "CUDA_INJECTION64_PATH=/old2.so", "NVBITCOV_OUT=/old.txt"}

	ldEnv := HarnessEnv(base, "/tool/libnvbit_bb_cov.so", "/tmp/out.cov", false)
	if !slices.Contains(ldEnv, "LD_PRELOAD=/tool/libnvbit_bb_cov.so") {
		t.Fatalf("missing LD_PRELOAD in %v", ldEnv)
	}
	if slices.Contains(ldEnv, "CUDA_INJECTION64_PATH=/old2.so") {
		t.Fatalf("stale CUDA_INJECTION64_PATH kept in %v", ldEnv)
	}

	injEnv := HarnessEnv(base, "/tool/libnvbit_bb_cov.so", "/tmp/out.cov", true)
	if !slices.Contains(injEnv, "CUDA_INJECTION64_PATH=/tool/libnvbit_bb_cov.so") {
		t.Fatalf("missing CUDA_INJECTION64_PATH in %v", injEnv)
	}
	if slices.Contains(injEnv, "LD_PRELOAD=/old.so") {
		t.Fatalf("stale LD_PRELOAD kept in %v", injEnv)
	}
}
