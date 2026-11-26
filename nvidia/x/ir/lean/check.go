package lean

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"time"

	"github.com/tmc/lib/nvidia/x/ir/contract"
	"github.com/tmc/lib/nvidia/x/isa/tileir"
)

// ErrAxiomAudit reports that a Lean proof did not pass the axiom audit.
var ErrAxiomAudit = errors.New("lean: axiom audit")

// VerifyOptions configures how [Verify] checks a Tile IR module and stamps a
// [contract.ProofCertificate].
type VerifyOptions struct {
	// RequireLean fails verification if the lean binary is unavailable.
	RequireLean bool

	// DisableLean skips invoking the lean binary even when installed, returning
	// a structural pre-check certificate (Prover: "structural").
	DisableLean bool

	// LeanPath overrides PATH lookup for the lean binary.
	LeanPath string

	// BindContract emits v2 certificate metadata even for a v1 contract.
	BindContract bool

	// Cubin optionally binds a compiled cubin digest into the certificate.
	Cubin []byte

	// PTX is the emitted entry whose instruction sites the obligations name.
	PTX []byte
}

// CheckClauses runs the fail-closed structural obligation checker for every
// clause declared in c against mod.
func CheckClauses(mod *tileir.Module, c contract.LaunchContract) error {
	m, err := lowerModule(mod, c)
	if err != nil {
		return err
	}
	for _, cl := range c.Clauses {
		if err := checkClause(m, c, cl); err != nil {
			return err
		}
	}
	return nil
}

func checkClause(m *loweredModel, c contract.LaunchContract, cl contract.Clause) error {
	switch cl {
	case contract.ClauseNoOOB:
		if !m.AllViewsSafe {
			return fmt.Errorf("%s: partition_view lacks explicit padding for non-divisible or dynamic tile bounds", cl)
		}
		for _, op := range m.Ops {
			if (op.Kind == "loadViewTko" || op.Kind == "storeViewTko") && !op.HasPadding {
				return fmt.Errorf("%s: %s (op %d) lacks bounded tile padding", cl, op.OpCode, op.ID)
			}
		}
		return nil

	case contract.ClauseTMA16BAligned:
		for _, td := range c.Tensors {
			if !td.TMA {
				continue
			}
			if err := contract.CheckTMA16BAlignment(td.Name, 0, td.Shape, td.Strides, td.TileShape, td.ElemBytes); err != nil {
				return err
			}
		}
		for _, vi := range m.OrderedViews {
			if !viewIsTMA16BAligned(vi) {
				return fmt.Errorf("%s: IR view %q has unaligned 16-byte TMA shape/strides/tile", cl, vi.Result)
			}
		}
		return nil

	case contract.ClauseWritesAllElems:
		hasStore := false
		for _, op := range m.Ops {
			if op.Kind == "storeViewTko" {
				hasStore = true
				break
			}
		}
		if !hasStore {
			return fmt.Errorf("%s: kernel %q contains no store_view_tko", cl, m.KernelName)
		}
		grid := effectiveDim(c.Grid)
		for _, td := range c.Tensors {
			if !td.Role.IsOutput() {
				continue
			}
			if err := contract.CheckGridCoverage(td.Name, td.Shape, td.TileShape, grid); err != nil {
				return err
			}
		}
		return nil

	case contract.ClauseDisjointWrites:
		hasStore := false
		for _, op := range m.Ops {
			if op.Kind == "storeViewTko" {
				hasStore = true
				break
			}
		}
		if !hasStore {
			return fmt.Errorf("%s: kernel %q contains no store_view_tko", cl, m.KernelName)
		}
		if !m.HasBlockID {
			return fmt.Errorf("%s: kernel %q does not index stores by get_tile_block_id", cl, m.KernelName)
		}
		if !m.AllStoresPart {
			return fmt.Errorf("%s: kernel %q stores outside a non-overlapping partition_view", cl, m.KernelName)
		}
		return nil

	case contract.ClauseUniformBarriers:
		for _, op := range m.Ops {
			if op.InIfBranch && (op.Kind == "gdcWaitTko" || op.Kind == "gdcLaunchDependentsTko" || op.Kind == "atomicRmwTko") {
				return fmt.Errorf("%s: %s (op %d) executes inside a divergent cuda_tile.if branch", cl, op.OpCode, op.ID)
			}
		}
		return nil

	case contract.ClauseTMEMLifecycle:
		return contract.CheckTMEMConfig(c.TMEMCols, c.CTA2Group, effectiveDim(c.Cluster))

	case contract.ClausePDLDepSafety:
		firstWait, firstLoad, lastStore, firstLaunch := -1, -1, -1, -1
		for _, op := range m.Ops {
			switch op.Kind {
			case "gdcWaitTko":
				if firstWait < 0 {
					firstWait = op.ID
				}
			case "loadViewTko":
				if firstLoad < 0 {
					firstLoad = op.ID
				}
			case "storeViewTko":
				lastStore = op.ID
			case "gdcLaunchDependentsTko":
				if firstLaunch < 0 {
					firstLaunch = op.ID
				}
			}
		}
		if firstWait < 0 && firstLaunch < 0 {
			return fmt.Errorf("%s: kernel %q has no gdc_wait_tko or gdc_launch_dependents_tko", cl, m.KernelName)
		}
		if firstLoad >= 0 && (firstWait < 0 || firstWait >= firstLoad) {
			return fmt.Errorf("%s: load_view_tko (op %d) executes without a preceding gdc_wait_tko", cl, firstLoad)
		}
		if firstLaunch >= 0 && lastStore >= 0 && lastStore >= firstLaunch {
			return fmt.Errorf("%s: store_view_tko (op %d) executes after gdc_launch_dependents_tko (op %d)", cl, lastStore, firstLaunch)
		}
		return nil

	default:
		return fmt.Errorf("lean: unknown clause %q", cl)
	}
}

// Verify runs the fail-closed 1-to-1 Tile IR -> Lean 4 exporter and structural
// checker, then invokes Lean 4 when available and enabled. It returns a
// digest-bound [contract.ProofCertificate] stamped with [contract.ProverLean4]
// only if Lean 4 succeeds with zero sorryAx; otherwise it stamps
// [contract.ProverStructural].
func Verify(ctx context.Context, mod *tileir.Module, c contract.LaunchContract, opts VerifyOptions) (*contract.ProofCertificate, error) {
	exported, err := exportTileIR(mod, c, opts.PTX)
	if err != nil {
		return nil, err
	}
	if err := CheckClauses(mod, c); err != nil {
		return nil, err
	}

	cert := &contract.ProofCertificate{
		KernelName: exported.KernelName,
		IRSHA256:   exported.IRSHA256,
		TargetArch: c.TargetArch,
		Clauses:    append([]contract.Clause(nil), c.Clauses...),
		VerifiedAt: time.Now().UTC(),
	}
	if opts.BindContract || len(c.Assumptions) > 0 || len(c.Obligations) > 0 {
		cert.ContractDigest, err = c.CanonicalDigest()
		if err != nil {
			return nil, err
		}
		cert.ModelVersion = obligationModel
		cert.TheoremNames = exported.Theorems
		cert.ObligationEvidence = append([]contract.ObligationEvidence(nil), exported.ObligationEvidence...)
		cert.AxiomAllowlist = "unchecked"
		for i := range cert.ObligationEvidence {
			cert.ObligationEvidence[i].Kind = "structural"
		}
		cert.ArtifactDigest = exported.IRSHA256
		if len(opts.PTX) > 0 {
			cert.ArtifactDigest = contract.SHA256Hex(opts.PTX)
		}
	}

	if len(opts.Cubin) > 0 {
		cert.CubinSHA256 = contract.SHA256Hex(opts.Cubin)
	}

	if opts.DisableLean {
		if opts.RequireLean {
			return nil, errors.New("lean: RequireLean and DisableLean cannot both be set")
		}
		cert.Prover = contract.ProverStructural
		cert.ToolchainVersion = "structural-v1"
		cert.ZeroSorryAx = false
		return cert, nil
	}

	leanBin, err := resolveLeanBinary(opts.LeanPath)
	if err != nil {
		if opts.RequireLean {
			return nil, fmt.Errorf("lean: lean binary required but not found: %w", err)
		}
		cert.Prover = contract.ProverStructural
		cert.ToolchainVersion = "structural-v1"
		cert.ZeroSorryAx = false
		return cert, nil
	}

	version, err := runLeanCheck(ctx, leanBin, exported.LeanSource, exported.Theorems)
	if err != nil {
		return nil, err
	}

	cert.Prover = contract.ProverLean4
	cert.ToolchainVersion = version
	cert.ZeroSorryAx = true
	if cert.AxiomAllowlist != "" {
		cert.AxiomAllowlist = "passed"
		cert.ObligationEvidence = exported.ObligationEvidence
	}
	return cert, nil
}

func resolveLeanBinary(override string) (string, error) {
	if override != "" {
		return exec.LookPath(override)
	}
	return exec.LookPath("lean")
}

func runLeanCheck(ctx context.Context, leanBin, source string, theorems []string) (string, error) {
	if strings.Contains(source, "sorry") {
		return "", fmt.Errorf("%w: exported source contains forbidden sorry", ErrAxiomAudit)
	}

	dir, err := os.MkdirTemp("", "lib-nvidia-lean-*")
	if err != nil {
		return "", fmt.Errorf("lean: create temp dir: %w", err)
	}
	defer os.RemoveAll(dir)

	file := filepath.Join(dir, "Verify.lean")
	if err := os.WriteFile(file, []byte(source), 0o600); err != nil {
		return "", fmt.Errorf("lean: write temp file: %w", err)
	}

	var stdout, stderr bytes.Buffer
	cmd := exec.CommandContext(ctx, leanBin, file)
	cmd.Stdout = &stdout
	cmd.Stderr = &stderr
	if err := cmd.Run(); err != nil {
		return "", fmt.Errorf("lean: verification failed: %w\nstdout: %s\nstderr: %s",
			err, strings.TrimSpace(stdout.String()), strings.TrimSpace(stderr.String()))
	}

	combined := stdout.String() + "\n" + stderr.String()
	if strings.Contains(combined, "sorryAx") {
		return "", fmt.Errorf("%w: proof depends on forbidden sorryAx axiom:\n%s", ErrAxiomAudit, strings.TrimSpace(combined))
	}
	if strings.Contains(combined, "Lean.trustCompiler") {
		return "", fmt.Errorf("%w: proof depends on untrusted compiler axiom:\n%s", ErrAxiomAudit, strings.TrimSpace(combined))
	}

	const namespace = "'LibNvidiaVerify."
	audited := make(map[string]bool)
	for _, line := range strings.Split(combined, "\n") {
		if !strings.HasPrefix(line, namespace) {
			continue
		}
		name, status, ok := strings.Cut(strings.TrimPrefix(line, namespace), "' ")
		if !ok {
			continue
		}
		if status != "does not depend on any axioms" {
			names, ok := strings.CutPrefix(status, "depends on axioms: [")
			if !ok || !strings.HasSuffix(names, "]") {
				return "", fmt.Errorf("%w: malformed axiom audit for %q", ErrAxiomAudit, name)
			}
			for _, axiom := range strings.Split(strings.TrimSuffix(names, "]"), ",") {
				switch strings.TrimSpace(axiom) {
				case "propext", "Classical.choice", "Quot.sound":
				default:
					return "", fmt.Errorf("%w: axiom outside allowlist: %s", ErrAxiomAudit, axiom)
				}
			}
		}
		audited[name] = true
	}
	for _, theorem := range theorems {
		if !audited[theorem] {
			return "", fmt.Errorf("%w: missing axiom audit for %q", ErrAxiomAudit, theorem)
		}
	}

	version := leanVersion(ctx, leanBin)
	return version, nil
}

func leanVersion(ctx context.Context, leanBin string) string {
	out, err := exec.CommandContext(ctx, leanBin, "--version").Output()
	if err != nil {
		return "lean4"
	}
	line, _, _ := strings.Cut(strings.TrimSpace(string(out)), "\n")
	if line == "" {
		return "lean4"
	}
	return line
}
