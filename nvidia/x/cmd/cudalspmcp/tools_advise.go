package main

import (
	"cmp"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"path/filepath"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"time"

	"github.com/modelcontextprotocol/go-sdk/mcp"
	"github.com/tmc/lib/nvidia/x/compile/cudalsp"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/advise"
)

var (
	reSpillBytes = regexp.MustCompile(`(?i)(\d+)\s*bytes?\s*(?:of\s+)?(?:local\s+)?spill`)
	reStallToken = regexp.MustCompile(`(?i)\b(long_scoreboard|short_scoreboard|barrier|mio_throttle|math_pipe_throttle|lg_throttle|tex_throttle|wait|not_selected|imc_miss|drain|dispatch_stall|membar)\b`)
)

// adviseStore holds the local closed-loop advise ledger: surfaced findings,
// verified outcome stats, and audited local feedback. Guarded by harness.mu.
type adviseStore struct {
	stats    map[adviseStatsKey]*adviseRuleStats
	findings map[string]adviseFindingMeta
	feedback []adviseFeedbackRecord
	fbSeq    int
}

type adviseStatsKey struct {
	ruleID string
	device string
}

type adviseFindingMeta struct {
	FindingID string
	RuleID    string
	Device    string
	Kernel    string
}

type adviseRuleStats struct {
	RuleID      string    `json:"rule_id"`
	Device      string    `json:"device"`
	Surfaced    int       `json:"surfaced"`
	Acted       int       `json:"acted"`
	Helped      int       `json:"helped"`
	NoEffect    int       `json:"no_effect"`
	Hurt        int       `json:"hurt"`
	Invalid     int       `json:"invalid"`
	Corrections int       `json:"corrections"`
	gains       []float64 // verified gains only
}

func newAdviseStore() *adviseStore {
	return &adviseStore{
		stats:    make(map[adviseStatsKey]*adviseRuleStats),
		findings: make(map[string]adviseFindingMeta),
	}
}

func (as *adviseStore) entry(ruleID, device string) *adviseRuleStats {
	if device == "" {
		device = "unknown"
	}
	k := adviseStatsKey{ruleID: ruleID, device: device}
	st, ok := as.stats[k]
	if !ok {
		st = &adviseRuleStats{RuleID: ruleID, Device: device}
		as.stats[k] = st
	}
	return st
}

// recordVerifiedOutcome records closed-loop advise outcomes strictly from
// verified check_correctness verdicts (anti-gaming: never self-reported).
func (as *adviseStore) recordVerifiedOutcome(findingIDs []string, overallPass bool, beforeErrs, beforeWarns, afterErrs, afterWarns int) {
	for _, fid := range findingIDs {
		meta, ok := as.findings[fid]
		if !ok {
			continue
		}
		st := as.entry(meta.RuleID, meta.Device)
		st.Acted++
		if !overallPass {
			if beforeErrs == 0 && afterErrs > 0 {
				st.Hurt++
			} else {
				st.Invalid++
			}
			continue
		}
		beforeTotal := beforeErrs + beforeWarns
		afterTotal := afterErrs + afterWarns
		if afterTotal < beforeTotal && beforeTotal > 0 {
			st.Helped++
			gain := float64(beforeTotal-afterTotal) / float64(beforeTotal)
			st.gains = append(st.gains, gain)
		} else if afterTotal > beforeTotal {
			st.Hurt++
		} else {
			st.NoEffect++
		}
	}
}

type adviseFindingsInput struct {
	Capture    string `json:"capture,omitempty" jsonschema:"Optional capture identifier or profile ID"`
	Generation string `json:"generation,omitempty" jsonschema:"Optional generation_id filter"`
	Path       string `json:"path,omitempty" jsonschema:"Optional virtual workspace path filter"`
	Kernel     string `json:"kernel,omitempty" jsonschema:"Optional kernel name filter"`
}

type adviseRoofline struct {
	AchievedPct *float64 `json:"achieved_pct,omitempty"`
	RooflinePct *float64 `json:"roofline_pct,omitempty"`
	Unit        string   `json:"unit,omitempty"`
	Status      string   `json:"status"`
}

type adviseSpills struct {
	Detected   bool   `json:"detected"`
	SpillBytes int    `json:"spill_bytes,omitempty"`
	Detail     string `json:"detail,omitempty"`
}

type adviseSourceLocation struct {
	Path       string `json:"path,omitempty"`
	Line       int    `json:"line,omitempty"`
	Kernel     string `json:"kernel,omitempty"`
	PC         uint64 `json:"pc,omitempty"`
	Provenance string `json:"provenance,omitempty"`
}

type adviseRankingStats struct {
	N            int     `json:"n"`
	Helped       int     `json:"helped"`
	LCB          float64 `json:"lcb"`
	ExpectedGain float64 `json:"expected_gain"`
}

type adviseFinding struct {
	RuleID             string               `json:"rule_id"`
	FindingID          string               `json:"finding_id"`
	Device             string               `json:"device"`
	BoundClass         string               `json:"bound_class"`
	Severity           advise.Severity      `json:"severity"`
	EvidenceLevel      advise.EvidenceLevel `json:"evidence_level"`
	EvidenceClass      string               `json:"evidence_class"`
	AchievedVsRoofline adviseRoofline       `json:"achieved_vs_roofline"`
	Spills             *adviseSpills        `json:"spills,omitempty"`
	TopStallReasons    []string             `json:"top_stall_reasons,omitempty"`
	SourceLocation     adviseSourceLocation `json:"source_location"`
	Finding            string               `json:"finding"`
	Recommendation     string               `json:"recommendation,omitempty"`
	Stats              adviseRankingStats   `json:"stats"`
	share              float64
}

type adviseFindingsOutput struct {
	Capture    string          `json:"capture,omitempty"`
	Generation string          `json:"generation,omitempty"`
	Findings   []adviseFinding `json:"findings"`
	Unmeasured []string        `json:"unmeasured,omitempty"`
}

type adviseStatsInput struct {
	RuleID string `json:"rule_id,omitempty" jsonschema:"Optional rule_id filter (empty returns all rules)"`
	Device string `json:"device,omitempty" jsonschema:"Optional device/arch filter (empty returns all devices)"`
}

type adviseStatsRow struct {
	RuleID       string  `json:"rule_id"`
	Device       string  `json:"device"`
	Surfaced     int     `json:"surfaced"`
	Acted        int     `json:"acted"`
	Helped       int     `json:"helped"`
	NoEffect     int     `json:"no_effect"`
	Hurt         int     `json:"hurt"`
	Invalid      int     `json:"invalid"`
	Corrections  int     `json:"corrections"`
	MedianGain   float64 `json:"median_gain"`
	N            int     `json:"n"`
	LCB          float64 `json:"lcb"`
	ExpectedGain float64 `json:"expected_gain"`
}

type adviseStatsOutput struct {
	Stats []adviseStatsRow `json:"stats"`
}

type adviseFeedbackInput struct {
	FindingID string `json:"finding_id" jsonschema:"Finding ID from advise_findings (required)"`
	Kind      string `json:"kind" jsonschema:"Feedback kind: correction, suggestion, or confusing"`
	Note      string `json:"note" jsonschema:"Concise explanation of the feedback (required)"`
	Evidence  string `json:"evidence,omitempty" jsonschema:"Supporting evidence (required when kind == 'correction')"`
}

type adviseFeedbackRecord struct {
	ID           string `json:"id"`
	TimestampUTC string `json:"timestamp_utc"`
	FindingID    string `json:"finding_id"`
	RuleID       string `json:"rule_id,omitempty"`
	Device       string `json:"device,omitempty"`
	Kind         string `json:"kind"`
	Note         string `json:"note"`
	Evidence     string `json:"evidence,omitempty"`
	AuditedOnly  bool   `json:"audited_only"`
}

type adviseFeedbackOutput struct {
	ID          string `json:"id"`
	FindingID   string `json:"finding_id"`
	RuleID      string `json:"rule_id,omitempty"`
	Kind        string `json:"kind"`
	AuditedOnly bool   `json:"audited_only"`
	Count       int    `json:"count"`
}

func (h *harness) registerAdviseTools(s *mcp.Server) {
	mcp.AddTool(s, &mcp.Tool{
		Name:        "advise_findings",
		Description: "Observe-tier tool that returns structured, ranked advise findings mapped to .cu source lines via cudalsp correlation with closed-loop ranking stats (n, helped, lcb, expected_gain).",
	}, h.handleAdviseFindings)

	mcp.AddTool(s, &mcp.Tool{
		Name:        "advise_stats",
		Description: "Observe-tier tool that returns aggregate closed-loop advise statistics (surfaced, acted, helped, no_effect, hurt, invalid, corrections, median_gain, n) by rule_id and device.",
	}, h.handleAdviseStats)

	mcp.AddTool(s, &mcp.Tool{
		Name:        "advise_feedback",
		Description: "Kernel-tier tool that records audited local feedback (correction|suggestion|confusing) on a finding_id without auto-editing rules. Rejects kind=='correction' when evidence is empty.",
	}, h.handleAdviseFeedback)
}

func (h *harness) handleAdviseFindings(ctx context.Context, _ *mcp.CallToolRequest, in adviseFindingsInput) (*mcp.CallToolResult, any, error) {
	if err := ctx.Err(); err != nil {
		return toolJSON(nil, true, err)
	}

	h.mu.Lock()
	defer h.mu.Unlock()

	snap := h.engine.Snapshot()
	profiles := snap.Profiles
	if h.remote != nil {
		if err := h.syncRemote(); err != nil {
			return toolJSON(nil, true, err)
		}
		var err error
		profiles, err = h.remote.Profiles(ctx)
		if err != nil {
			return toolJSON(nil, true, err)
		}
	}

	out := adviseFindingsOutput{
		Capture:    strings.TrimSpace(in.Capture),
		Generation: strings.TrimSpace(in.Generation),
		Findings:   []adviseFinding{},
	}
	if len(profiles) == 0 {
		out.Unmeasured = []string{"profile timing", "hardware counters (no cudaprof/advise capture attached)"}
		return toolJSON(out, false, nil)
	}

	var filterDoc *cudalsp.Document
	if strings.TrimSpace(in.Path) != "" {
		filterDoc = snap.Document(vfsURI(in.Path))
		if filterDoc == nil {
			return toolJSON(nil, true, fmt.Errorf("advise_findings: document %q not found in workspace", in.Path))
		}
	}

	device := h.deviceReceipt.arch
	if device == "" {
		device = "unknown"
	}

	for _, p := range profiles {
		if p == nil || p.Report == nil {
			continue
		}
		if out.Capture != "" && p.ID != out.Capture && p.Name != out.Capture && p.SHA256 != out.Capture {
			continue
		}
		for _, item := range p.Report.Items {
			if in.Kernel != "" && item.Location.Kernel != in.Kernel {
				continue
			}
			if filterDoc != nil && !profileItemMatchesDoc(p, item, filterDoc) {
				continue
			}
			f := h.buildAdviseFindingLocked(snap, p, item, device)
			out.Findings = append(out.Findings, f)
		}
	}

	slices.SortStableFunc(out.Findings, func(a, b adviseFinding) int {
		if c := cmp.Compare(b.Stats.ExpectedGain, a.Stats.ExpectedGain); c != 0 {
			return c
		}
		if c := cmp.Compare(b.Stats.LCB, a.Stats.LCB); c != 0 {
			return c
		}
		if c := cmp.Compare(severityRank(a.Severity), severityRank(b.Severity)); c != 0 {
			return c
		}
		if c := cmp.Compare(b.share, a.share); c != 0 {
			return c
		}
		return cmp.Compare(a.FindingID, b.FindingID)
	})

	return toolJSON(out, false, nil)
}

func (h *harness) buildAdviseFindingLocked(snap *cudalsp.Snapshot, p *cudalsp.AttachedProfile, item advise.Item, device string) adviseFinding {
	fidInput := fmt.Sprintf("%s|%s|%s|%d|%d|%s", item.Rule, item.Location.Kernel, item.Location.File, item.Location.Line, item.Location.PC, p.SHA256)
	findingID := "finding-" + sha256Hex([]byte(fidInput))[:12]

	st := h.advise.entry(item.Rule, device)
	st.Surfaced++
	h.advise.findings[findingID] = adviseFindingMeta{
		FindingID: findingID,
		RuleID:    item.Rule,
		Device:    device,
		Kernel:    item.Location.Kernel,
	}

	srcLoc := correlateFindingToCUDA(snap, p, item)

	roof := adviseRoofline{Status: "unmeasured"}
	var share float64
	if item.ClassifiedShare != nil {
		rec := item.ClassifiedShare.Record()
		if rec.Number != nil {
			v := *rec.Number
			share = v
			roof = adviseRoofline{
				AchievedPct: &v,
				Unit:        rec.Unit,
				Status:      string(rec.Class),
			}
		}
	}

	n, lcb, expGain := computeRankingStats(st)

	return adviseFinding{
		RuleID:             item.Rule,
		FindingID:          findingID,
		Device:             device,
		BoundClass:         classifyBoundClass(item),
		Severity:           item.Severity,
		EvidenceLevel:      item.EvidenceLevel,
		EvidenceClass:      adviseEvidenceClass(item),
		AchievedVsRoofline: roof,
		Spills:             extractSpills(item),
		TopStallReasons:    extractStallReasons(item),
		SourceLocation:     srcLoc,
		Finding:            item.Finding,
		Recommendation:     item.ActionableRecommendation,
		Stats: adviseRankingStats{
			N:            n,
			Helped:       st.Helped,
			LCB:          lcb,
			ExpectedGain: expGain,
		},
		share: share,
	}
}

// correlateFindingToCUDA maps a profile finding to its .cu source line using
// cudalsp's provenance-verified .cu <-> PTX <-> SASS correlation.
func correlateFindingToCUDA(snap *cudalsp.Snapshot, p *cudalsp.AttachedProfile, item advise.Item) adviseSourceLocation {
	loc := adviseSourceLocation{
		Path:   item.Location.File,
		Line:   item.Location.Line,
		Kernel: item.Location.Kernel,
		PC:     item.Location.PC,
	}

	// First try correlating from the profile's provenance TargetURI (often SASS or PTX)
	// through cudalsp.Snapshot.Correlate to reach the provenance-linked .cu source line.
	var startURIs []string
	if p != nil && p.Provenance.TargetURI != "" {
		startURIs = append(startURIs, p.Provenance.TargetURI)
	}
	if p != nil && p.Provenance.ArtifactDigest != "" {
		for _, uri := range snap.URIs() {
			doc := snap.Document(uri)
			if doc != nil && strings.EqualFold(doc.SHA256, p.Provenance.ArtifactDigest) && !slices.Contains(startURIs, uri) {
				startURIs = append(startURIs, uri)
			}
		}
	}

	for _, uri := range startURIs {
		doc := snap.Document(uri)
		if doc == nil {
			continue
		}
		if doc.Language == cudalsp.LangCUDA {
			loc.Path = uriToVFSPath(doc.URI)
			if loc.Line <= 0 && item.Location.Line > 0 {
				loc.Line = item.Location.Line
			}
			loc.Provenance = p.Provenance.Provenance
			return loc
		}

		// Find a coordinate inside the SASS/PTX document matching PC or line, then correlate to CUDA.
		line := max(0, item.Location.Line-1)
		if item.Location.PC > 0 {
			if foundLine, ok := findPCLine(doc.Text, item.Location.PC); ok {
				line = foundLine
			}
		}
		corr := snap.Correlate(doc.URI, cudalsp.Position{Line: line, Character: 0})
		if len(corr.CUDA) > 0 {
			site := corr.CUDA[0]
			loc.Path = uriToVFSPath(site.URI)
			if site.Range.Start.Line > 0 || loc.Line <= 0 {
				loc.Line = site.Range.Start.Line + 1
			}
			loc.Provenance = site.Provenance
			return loc
		}
	}

	return loc
}

func findPCLine(text string, pc uint64) (int, bool) {
	hexLower := fmt.Sprintf("%x", pc)
	hexPad := fmt.Sprintf("%04x", pc)
	for i, line := range strings.Split(text, "\n") {
		low := strings.ToLower(line)
		if strings.Contains(low, "/*"+hexPad+"*/") || strings.Contains(low, "/*0x"+hexLower+"*/") || strings.Contains(low, "0x"+hexLower) {
			return i, true
		}
	}
	return 0, false
}

func classifyBoundClass(item advise.Item) string {
	switch item.Category {
	case advise.CategoryMemory:
		return "memory"
	case advise.CategoryCompute:
		return "compute"
	case advise.CategoryRegisterPressure:
		return "register_pressure"
	case advise.CategoryDispatch, advise.CategoryArchitectureDispatch:
		return "dispatch"
	case advise.CategoryMemoryCompute:
		return "memory_compute"
	case advise.CategoryArchitecture, advise.CategoryArchitectureCompute:
		return "architecture"
	}
	low := strings.ToLower(item.Rule + " " + item.Finding)
	switch {
	case strings.Contains(low, "spill") || strings.Contains(low, "register"):
		return "register_pressure"
	case strings.Contains(low, "bandwidth") || strings.Contains(low, "coalesc") || strings.Contains(low, "memory") || strings.Contains(low, "l2") || strings.Contains(low, "dram"):
		return "memory"
	case strings.Contains(low, "latency") || strings.Contains(low, "stall") || strings.Contains(low, "occupancy"):
		return "latency"
	case strings.Contains(low, "compute") || strings.Contains(low, "tensor") || strings.Contains(low, "fma") || strings.Contains(low, "sfu"):
		return "compute"
	default:
		return "unknown"
	}
}

func extractSpills(item advise.Item) *adviseSpills {
	combined := item.Rule + " " + item.Finding + " " + item.ActionableRecommendation
	low := strings.ToLower(combined)
	if !strings.Contains(low, "spill") && item.Category != advise.CategoryRegisterPressure {
		return nil
	}
	sp := &adviseSpills{
		Detected: strings.Contains(low, "spill"),
		Detail:   item.Finding,
	}
	if m := reSpillBytes.FindStringSubmatch(combined); len(m) == 2 {
		if n, err := strconv.Atoi(m[1]); err == nil {
			sp.SpillBytes = n
			sp.Detected = true
		}
	}
	return sp
}

func extractStallReasons(item advise.Item) []string {
	seen := make(map[string]bool)
	var out []string
	collect := func(s string) {
		for _, m := range reStallToken.FindAllString(s, -1) {
			tok := strings.ToLower(m)
			if !seen[tok] {
				seen[tok] = true
				out = append(out, tok)
			}
		}
	}
	collect(item.Rule)
	collect(item.Finding)
	for _, pat := range item.Patterns {
		collect(pat.Rule)
		collect(pat.Finding)
	}
	slices.Sort(out)
	return out
}

func severityRank(s advise.Severity) int {
	switch s {
	case advise.SeverityReadFirst:
		return 0
	case advise.SeverityCost:
		return 1
	default:
		return 2
	}
}

func (h *harness) handleAdviseStats(ctx context.Context, _ *mcp.CallToolRequest, in adviseStatsInput) (*mcp.CallToolResult, any, error) {
	if err := ctx.Err(); err != nil {
		return toolJSON(nil, true, err)
	}
	ruleFilter := strings.TrimSpace(in.RuleID)
	devFilter := strings.TrimSpace(in.Device)

	h.mu.Lock()
	defer h.mu.Unlock()

	rows := make([]adviseStatsRow, 0, len(h.advise.stats))
	for _, st := range h.advise.stats {
		if ruleFilter != "" && st.RuleID != ruleFilter {
			continue
		}
		if devFilter != "" && st.Device != devFilter {
			continue
		}
		n, lcb, expGain := computeRankingStats(st)
		rows = append(rows, adviseStatsRow{
			RuleID:       st.RuleID,
			Device:       st.Device,
			Surfaced:     st.Surfaced,
			Acted:        st.Acted,
			Helped:       st.Helped,
			NoEffect:     st.NoEffect,
			Hurt:         st.Hurt,
			Invalid:      st.Invalid,
			Corrections:  st.Corrections,
			MedianGain:   medianFloat64(st.gains),
			N:            n,
			LCB:          lcb,
			ExpectedGain: expGain,
		})
	}
	slices.SortFunc(rows, func(a, b adviseStatsRow) int {
		if c := cmp.Compare(a.RuleID, b.RuleID); c != 0 {
			return c
		}
		return cmp.Compare(a.Device, b.Device)
	})

	return toolJSON(adviseStatsOutput{Stats: rows}, false, nil)
}

func (h *harness) handleAdviseFeedback(ctx context.Context, _ *mcp.CallToolRequest, in adviseFeedbackInput) (*mcp.CallToolResult, any, error) {
	if err := ctx.Err(); err != nil {
		return toolJSON(nil, true, err)
	}
	findingID := strings.TrimSpace(in.FindingID)
	kind := strings.TrimSpace(in.Kind)
	note := strings.TrimSpace(in.Note)
	evidence := strings.TrimSpace(in.Evidence)

	if findingID == "" {
		return toolJSON(nil, true, errors.New("advise_feedback: finding_id is required"))
	}
	switch kind {
	case "correction", "suggestion", "confusing":
	default:
		return toolJSON(nil, true, fmt.Errorf("advise_feedback: invalid kind %q (want correction, suggestion, or confusing)", kind))
	}
	if note == "" {
		return toolJSON(nil, true, errors.New("advise_feedback: note is required"))
	}
	if kind == "correction" && evidence == "" {
		return toolJSON(nil, true, errors.New("advise_feedback: evidence is required when kind is 'correction'"))
	}

	h.mu.Lock()
	defer h.mu.Unlock()

	h.advise.fbSeq++
	now := h.now().UTC()
	id := fmt.Sprintf("afb-%s-%04d", now.Format("20060102T150405Z"), h.advise.fbSeq)

	meta := h.advise.findings[findingID]
	rec := adviseFeedbackRecord{
		ID:           id,
		TimestampUTC: now.Format(time.RFC3339Nano),
		FindingID:    findingID,
		RuleID:       meta.RuleID,
		Device:       meta.Device,
		Kind:         kind,
		Note:         note,
		Evidence:     evidence,
		AuditedOnly:  true,
	}
	h.advise.feedback = append(h.advise.feedback, rec)

	if kind == "correction" && meta.RuleID != "" {
		st := h.advise.entry(meta.RuleID, meta.Device)
		st.Corrections++
	}

	// Local-only audit log: append to active session feedback.jsonl and private feedbackDir if configured.
	if line, err := json.Marshal(rec); err == nil {
		line = append(line, '\n')
		h.attachSessionFeedbackLocked(line)
		if h.feedbackDir != "" {
			_ = appendPrivateFile(filepath.Join(h.feedbackDir, "advise_feedback.jsonl"), line)
		}
	}

	return toolJSON(adviseFeedbackOutput{
		ID:          rec.ID,
		FindingID:   rec.FindingID,
		RuleID:      rec.RuleID,
		Kind:        rec.Kind,
		AuditedOnly: true,
		Count:       len(h.advise.feedback),
	}, false, nil)
}

func computeRankingStats(st *adviseRuleStats) (n int, lcb float64, expectedGain float64) {
	if st == nil {
		return 0, 0, 0
	}
	n = st.Helped + st.NoEffect + st.Hurt + st.Invalid
	if n == 0 {
		return 0, 0, 0
	}
	lcb = wilsonLCB(st.Helped, n, 1.96)
	med := medianFloat64(st.gains)
	expectedGain = lcb * med
	return n, lcb, expectedGain
}

// wilsonLCB computes the lower bound of the Wilson score confidence interval.
func wilsonLCB(successes, total int, z float64) float64 {
	if total <= 0 || successes <= 0 {
		return 0
	}
	p := float64(successes) / float64(total)
	nf := float64(total)
	z2 := z * z
	denom := 1 + z2/nf
	center := p + z2/(2*nf)
	margin := z * math.Sqrt((p*(1-p)+z2/(4*nf))/nf)
	lcb := (center - margin) / denom
	if lcb < 0 {
		return 0
	}
	return math.Round(lcb*10000) / 10000
}

func medianFloat64(vals []float64) float64 {
	if len(vals) == 0 {
		return 0
	}
	cp := slices.Clone(vals)
	slices.Sort(cp)
	mid := len(cp) / 2
	if len(cp)%2 == 1 {
		return math.Round(cp[mid]*10000) / 10000
	}
	return math.Round(((cp[mid-1]+cp[mid])/2)*10000) / 10000
}
