package emuconf

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"strings"
)

// TableVersion identifies the schema and semantics of the conformance table
// cited by receipts and kernelfuzz findings.
const TableVersion = "emuconf/v1"

// Epistemic labels required by GOAL.md and common.md.
const (
	LabelMeasured = "MEASURED"
	LabelTested   = "TESTED"
	LabelModeled  = "MODELED"
	LabelUntested = "UNTESTED"
)

// Detection-power statuses. Note: PROVEN/PROVED is reserved for Lean proofs
// in this project and is rejected by Table.Validate.
const (
	DetectionPowerCaught = "CAUGHT"
	DetectionPowerNone   = "NONE"
	DetectionPowerNA     = "N/A"
)

// Runtime identifiers explicitly naming which emulator runtime a row covers.
const (
	RuntimeHostemuThreads = "cudahostemu-threads"
	RuntimeHostemuFibers  = "cudahostemu-fibers"
	RuntimeHostemuHazard  = "cudahostemu-hazard"
	RuntimeDetsched       = "detsched"
)

// Row verdicts across the three conformance families.
const (
	VerdictBitExact              = "BIT_EXACT"
	VerdictBitExactFiniteNaNDiff = "BIT_EXACT_FINITE_NAN_DIFF"
	VerdictULPDiff               = "ULP_DIFF"
	VerdictSemanticMismatch      = "SEMANTIC_MISMATCH"
	VerdictKnownGapUndeclared    = "KNOWN_GAP_UNDECLARED"
	VerdictKnownGapUnsound       = "KNOWN_GAP_UNSOUND"
	VerdictKnownGapImprecise     = "KNOWN_GAP_IMPRECISE"
	VerdictContainedExact        = "CONTAINED_EXACT"
	VerdictContainedImprecise    = "CONTAINED_IMPRECISE"
	VerdictToleratedDiff         = "TOLERATED_DIFF"
	VerdictMismatch              = "MISMATCH"
	VerdictDeferredTCGen05       = "DEFERRED_TCGEN05"
)

// GPUProvenance captures the five-part native qualification identity.
type GPUProvenance struct {
	GPUName     string `json:"gpu_name"`
	SM          string `json:"sm"`
	Driver      string `json:"driver"`
	NVCCVersion string `json:"nvcc_version"`
	NVCCPath    string `json:"nvcc_path"`
	ForeignApps string `json:"foreign_compute_apps"`
	LockHeldBy  string `json:"gpu_lock_held,omitempty"`
}

// HostProvenance captures the host compiler and OS running the emulator.
type HostProvenance struct {
	OS       string `json:"os"`
	Arch     string `json:"arch"`
	Compiler string `json:"compiler"`
	Flags    string `json:"flags"`
}

// Provenance pins the exact sources, headers, and toolchains for a Table.
type Provenance struct {
	LibCommit   string            `json:"lib_commit"`
	GeneratedAt string            `json:"generated_at"`
	Headers     map[string]string `json:"headers_sha256"`
	CorpusSHA   map[string]string `json:"corpus_sha256,omitempty"`
	GPU         *GPUProvenance    `json:"gpu,omitempty"`
	Host        HostProvenance    `json:"host"`
}

// OperandClassStats summarizes bit-exactness and ULP error for one IEEE class.
type OperandClassStats struct {
	Class        string `json:"class"`
	Total        int    `json:"total"`
	BitExact     int    `json:"bit_exact"`
	Mismatch     int    `json:"mismatch"`
	MaxULP       uint64 `json:"max_ulp,omitempty"`
	WorstExample string `json:"worst_example,omitempty"`
}

// ContainmentReport captures both directions of memory-model outcome containment.
type ContainmentReport struct {
	PTXFormalAllowed []string         `json:"ptx_formal_allowed"`
	PTXAxiomRef      string           `json:"ptx_axiom_ref"`
	GPUTrials        int64            `json:"gpu_trials"`
	GPUHistogram     map[string]int64 `json:"gpu_histogram"`
	EmuTrials        int64            `json:"emu_trials"`
	EmuSearchMode    string           `json:"emu_search_mode,omitempty"`
	EmuHistogram     map[string]int64 `json:"emu_histogram"`
	UnsoundOutcomes  []string         `json:"unsound_gpu_not_in_emu,omitempty"`
	ImpreciseOutcome []string         `json:"imprecise_emu_not_in_gpu,omitempty"`
	VCRaceFlagged    *bool            `json:"vc_race_flagged,omitempty"`
	VCScopeHazards   int              `json:"vc_scope_hazards,omitempty"`
}

// DetectionPower records whether a planted emulator bug for a row was caught.
// A row counts as conformance evidence only when Status is DetectionPowerCaught
// ("CAUGHT"). Rows with Status "NONE" are explicitly reported as "not yet
// counted" in table summaries.
type DetectionPower struct {
	PlantID       string `json:"plant_id"`
	PlantCompiled bool   `json:"plant_compiled"`
	PlantCaught   bool   `json:"plant_caught"`
	PlantResult   string `json:"plant_result,omitempty"` // MEASURED when plant executed and was observed
	Status        string `json:"status"`                 // "CAUGHT", "NONE", or "N/A"
	KillDetail    string `json:"kill_detail,omitempty"`
}

// Row is a single conformance claim for one (operation/test, runtime, flags).
type Row struct {
	RowID           string              `json:"row_id"`
	Family          string              `json:"family"` // "1-inst", "2-litmus", "3-kernel"
	Operation       string              `json:"operation"`
	Runtime         string              `json:"runtime"`
	HeaderSHA256    string              `json:"header_sha256,omitempty"`
	GPUCompileFlags string              `json:"gpu_compile_flags,omitempty"`
	Label           string              `json:"label"`
	Verdict         string              `json:"verdict"`
	SampleCount     int64               `json:"sample_count,omitempty"`
	MaxULP          uint64              `json:"max_ulp,omitempty"`
	ToleranceReason string              `json:"tolerance_reason,omitempty"`
	OperandClasses  []OperandClassStats `json:"operand_classes,omitempty"`
	Containment     *ContainmentReport  `json:"containment,omitempty"`
	DetectionPower  DetectionPower      `json:"detection_power"`
	Notes           string              `json:"notes,omitempty"`
}

// Table is a versioned, self-contained emulator conformance table.
type Table struct {
	Version    string     `json:"table_version"`
	Provenance Provenance `json:"provenance"`
	Rows       []Row      `json:"rows"`
}

// CanonicalJSON returns deterministic indented JSON for t.
func (t *Table) CanonicalJSON() ([]byte, error) {
	return json.MarshalIndent(t, "", "  ")
}

// SHA256 returns the hex SHA-256 digest of t's canonical JSON.
func (t *Table) SHA256() (string, error) {
	b, err := t.CanonicalJSON()
	if err != nil {
		return "", err
	}
	sum := sha256.Sum256(b)
	return hex.EncodeToString(sum[:]), nil
}

// Validate checks structural and epistemic invariants on t.
func (t *Table) Validate() error {
	if t.Version != TableVersion {
		return fmt.Errorf("table_version = %q, want %q", t.Version, TableVersion)
	}
	if len(t.Rows) == 0 {
		return fmt.Errorf("table has no rows")
	}
	seen := make(map[string]bool, len(t.Rows))
	for i, r := range t.Rows {
		if r.RowID == "" {
			return fmt.Errorf("row %d: empty row_id", i)
		}
		if r.Runtime == "" {
			return fmt.Errorf("row %s: empty runtime", r.RowID)
		}
		key := r.RowID + "|" + r.Runtime + "|" + r.GPUCompileFlags
		if seen[key] {
			return fmt.Errorf("duplicate row key %q", key)
		}
		seen[key] = true
		switch r.Label {
		case LabelMeasured, LabelTested, LabelModeled, LabelUntested:
		default:
			return fmt.Errorf("row %s: invalid label %q", r.RowID, r.Label)
		}
		if r.Label == LabelMeasured && t.Provenance.GPU == nil {
			return fmt.Errorf("row %s: label MEASURED without GPU provenance", r.RowID)
		}
		switch r.DetectionPower.Status {
		case DetectionPowerCaught:
			if !r.DetectionPower.PlantCompiled || !r.DetectionPower.PlantCaught || r.DetectionPower.PlantID == "" {
				return fmt.Errorf("row %s: detection_power CAUGHT requires plant_id, plant_compiled, and plant_caught", r.RowID)
			}
		case DetectionPowerNone, DetectionPowerNA:
		default:
			return fmt.Errorf("row %s: invalid detection_power status %q (want CAUGHT, NONE, or N/A)", r.RowID, r.DetectionPower.Status)
		}
	}
	return nil
}

// TableCounts summarizes how many rows qualify as conformance evidence
// (CAUGHT) versus not yet counted (NONE) or non-plantable gaps/references (N/A).
type TableCounts struct {
	Total         int
	Caught        int
	NotYetCounted int
	NA            int
}

// Counts returns overall row accounting for t.
func (t *Table) Counts() TableCounts {
	var c TableCounts
	c.Total = len(t.Rows)
	for _, r := range t.Rows {
		switch r.DetectionPower.Status {
		case DetectionPowerCaught:
			c.Caught++
		case DetectionPowerNA:
			c.NA++
		default:
			c.NotYetCounted++
		}
	}
	return c
}

// MergeTables combines one or more per-family Tables into a single unified
// emuconf/v1 Table, merging provenance headers and corpus digests.
func MergeTables(generatedAt string, tables ...*Table) (*Table, error) {
	merged := &Table{
		Version: TableVersion,
		Provenance: Provenance{
			GeneratedAt: generatedAt,
			Headers:     make(map[string]string),
			CorpusSHA:   make(map[string]string),
		},
	}
	seen := make(map[string]bool)
	for _, tbl := range tables {
		if tbl == nil {
			continue
		}
		if merged.Provenance.LibCommit == "" {
			merged.Provenance.LibCommit = tbl.Provenance.LibCommit
		}
		if merged.Provenance.GPU == nil && tbl.Provenance.GPU != nil {
			g := *tbl.Provenance.GPU
			merged.Provenance.GPU = &g
		}
		if merged.Provenance.Host.OS == "" {
			merged.Provenance.Host = tbl.Provenance.Host
		}
		for k, v := range tbl.Provenance.Headers {
			if v != "" {
				merged.Provenance.Headers[k] = v
			}
		}
		for k, v := range tbl.Provenance.CorpusSHA {
			if v != "" {
				merged.Provenance.CorpusSHA[k] = v
			}
		}
		for _, r := range tbl.Rows {
			key := r.RowID + "|" + r.Runtime + "|" + r.GPUCompileFlags
			if seen[key] {
				continue
			}
			seen[key] = true
			merged.Rows = append(merged.Rows, r)
		}
	}
	if err := merged.Validate(); err != nil {
		return nil, err
	}
	return merged, nil
}

// RenderMarkdown formats t as a GitHub-flavored Markdown report.
func (t *Table) RenderMarkdown() string {
	var b strings.Builder
	digest, _ := t.SHA256()
	counts := t.Counts()
	fmt.Fprintf(&b, "# Emulator Conformance Table (`%s`)\n\n", t.Version)
	fmt.Fprintf(&b, "- **Table Digest (SHA-256):** `%s`\n", digest)
	fmt.Fprintf(&b, "- **Lib Commit:** `%s`\n", t.Provenance.LibCommit)
	fmt.Fprintf(&b, "- **Generated At:** `%s`\n", t.Provenance.GeneratedAt)
	fmt.Fprintf(&b, "- **Host:** `%s/%s`, compiler `%s`, flags `%s`\n",
		t.Provenance.Host.OS, t.Provenance.Host.Arch, t.Provenance.Host.Compiler, t.Provenance.Host.Flags)
	if g := t.Provenance.GPU; g != nil {
		fmt.Fprintf(&b, "- **GPU:** `%s` (`%s`), driver `%s`, nvcc `%s`, foreign compute apps: `%s`\n",
			g.GPUName, g.SM, g.Driver, g.NVCCVersion, g.ForeignApps)
	}
	if len(t.Provenance.Headers) > 0 {
		b.WriteString("- **Headers (SHA-256):**")
		for _, name := range []string{"cudahostemu.h", "umma.h", "hazard.h", "detsched.h"} {
			if h, ok := t.Provenance.Headers[name]; ok {
				fmt.Fprintf(&b, " `%s=%s`", name, shortHash(h))
			}
		}
		b.WriteString("\n")
	}
	fmt.Fprintf(&b, "- **Row Accounting:** %d total — **%d counted (`CAUGHT`)**, **%d not yet counted (`NONE`, not conformance evidence)**, %d non-plantable gaps/references (`N/A`)\n",
		counts.Total, counts.Caught, counts.NotYetCounted, counts.NA)

	// Per-(family, runtime) summary so not-yet-counted rows are never mistaken for conformance evidence.
	type frKey struct{ fam, rt string }
	var frOrder []frKey
	frMap := make(map[frKey]*TableCounts)
	for _, r := range t.Rows {
		k := frKey{r.Family, r.Runtime}
		c, ok := frMap[k]
		if !ok {
			c = &TableCounts{}
			frMap[k] = c
			frOrder = append(frOrder, k)
		}
		c.Total++
		switch r.DetectionPower.Status {
		case DetectionPowerCaught:
			c.Caught++
		case DetectionPowerNA:
			c.NA++
		default:
			c.NotYetCounted++
		}
	}
	b.WriteString("\n## Conformance Evidence Summary\n\n")
	b.WriteString("| Family | Runtime | Total | Counted (`CAUGHT`) | Not Yet Counted (`NONE`) | Gaps/Refs (`N/A`) |\n")
	b.WriteString("|---|---|---:|---:|---:|---:|\n")
	for _, k := range frOrder {
		c := frMap[k]
		fmt.Fprintf(&b, "| %s | `%s` | %d | %d | %d | %d |\n", k.fam, k.rt, c.Total, c.Caught, c.NotYetCounted, c.NA)
	}

	b.WriteString("\n## Rows\n\n")
	b.WriteString("| Row | Family | Operation / Test | Runtime | GPU Flags | Label | Verdict | Detection Power | Notes |\n")
	b.WriteString("|---|---|---|---|---|---|---|---|---|\n")
	for _, r := range t.Rows {
		var dp string
		switch r.DetectionPower.Status {
		case DetectionPowerCaught:
			pr := r.DetectionPower.PlantResult
			if pr == "" {
				pr = LabelMeasured
			}
			dp = fmt.Sprintf("CAUGHT (`%s`, %s)", r.DetectionPower.PlantID, pr)
		case DetectionPowerNA:
			dp = "N/A"
		default:
			if r.DetectionPower.PlantID != "" {
				dp = fmt.Sprintf("NONE (`%s`, not yet counted)", r.DetectionPower.PlantID)
			} else {
				dp = "NONE (not yet counted)"
			}
		}
		flags := r.GPUCompileFlags
		if flags == "" {
			flags = "-"
		}
		notes := strings.ReplaceAll(r.Notes, "|", "/")
		notes = strings.ReplaceAll(notes, "\n", " ")
		fmt.Fprintf(&b, "| `%s` | %s | %s | `%s` | `%s` | **%s** | `%s` | %s | %s |\n",
			r.RowID, r.Family, r.Operation, r.Runtime, flags, r.Label, r.Verdict, dp, notes)
	}
	return b.String()
}

func shortHash(h string) string {
	if len(h) > 12 {
		return h[:12]
	}
	return h
}
