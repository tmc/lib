// Copyright 2026 The Authors. All rights reserved.

package harness

import (
	"fmt"
	"strings"
)

// Tier2GateSpec describes the GB10 Tier 2 production-shape correctness and
// 2-RED-mutation gate (PROTOCOL.md §2.3–§2.4).
type Tier2GateSpec struct {
	// TestBinary is the precompiled Linux/arm64 qwen3.test binary on the GPU host.
	TestBinary string
	// FixtureDir is the directory containing init_weights.bin, batches.bin,
	// oracle_trace.jsonl, and final_weights.bin at B=16, T=32768, eps=1e-20.
	FixtureDir string
	// GPULockBin is the serialization wrapper (default ~/ml-explore/bin/gpu-lock).
	GPULockBin string
	// MemoryMax is the systemd scope memory limit (default 48G).
	MemoryMax string
	// TestRegex selects the native Tier 2 test (default ^TestBF16NativeLossMatch$).
	TestRegex string
}

// DefaultTier2Gate returns the standard GB10 Tier 2 production-shape gate config.
func DefaultTier2Gate(testBinary, fixtureDir string) Tier2GateSpec {
	return Tier2GateSpec{
		TestBinary: testBinary,
		FixtureDir: fixtureDir,
		GPULockBin: "~/ml-explore/bin/gpu-lock",
		MemoryMax:  "48G",
		TestRegex:  "^TestBF16NativeLossMatch$",
	}
}

// GateCommand is a single labeled command in the Tier 2 verification sequence.
type GateCommand struct {
	Name        string // "green_unmutated", "red_doc_boundary", "red_ns4"
	ExpectPass  bool   // true for unmutated GREEN, false for RED mutations
	CommandLine string
}

// BuildCommands returns the exact shell commands (wrapped in systemd-run
// MemoryMax + gpu-lock) for the Tier 2 GREEN run and both mandatory RED
// mutation checks (DisableDocBoundaryReset and NewtonSchulzSteps=4).
//
// Note: TestBF16NativeLossMatch executes the GREEN check plus both RED
// mutations internally when run with SWE_PRETRAIN_NATIVE=1 and
// SWE_PRETRAIN_BF16_FIXTURE_DIR set; BuildCommands also emits the host-side
// cross-compile and vet pre-flight command.
func (s Tier2GateSpec) BuildCommands() ([]GateCommand, error) {
	if strings.TrimSpace(s.TestBinary) == "" {
		return nil, fmt.Errorf("harness: TestBinary is required")
	}
	if strings.TrimSpace(s.FixtureDir) == "" {
		return nil, fmt.Errorf("harness: FixtureDir is required")
	}
	memMax := s.MemoryMax
	if memMax == "" {
		memMax = "48G"
	}
	lockBin := s.GPULockBin
	if lockBin == "" {
		lockBin = "~/ml-explore/bin/gpu-lock"
	}
	testRe := s.TestRegex
	if testRe == "" {
		testRe = "^TestBF16NativeLossMatch$"
	}

	hostGate := "CGO_ENABLED=0 go vet ./nvidia/x/swepretrain/... && " +
		"GOOS=linux GOARCH=arm64 CGO_ENABLED=0 go vet ./nvidia/x/swepretrain/... && " +
		"go test -race ./nvidia/x/swepretrain/..."

	nativeRun := fmt.Sprintf(
		"systemd-run --user --scope -p MemoryMax=%s %s -- "+
			"env SWE_PRETRAIN_NATIVE=1 SWE_PRETRAIN_BF16_FIXTURE_DIR=%s "+
			"%s -test.v -test.run '%s' -test.timeout 15m",
		memMax, lockBin, s.FixtureDir, s.TestBinary, testRe,
	)

	return []GateCommand{
		{
			Name:        "host_vet_and_race_tests",
			ExpectPass:  true,
			CommandLine: hostGate,
		},
		{
			Name:        "tier2_green_and_2red_mutations",
			ExpectPass:  true,
			CommandLine: nativeRun,
		},
	}, nil
}
