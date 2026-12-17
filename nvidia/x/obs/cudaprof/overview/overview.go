package overview

import (
	"bufio"
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"math"
	"regexp"
	"slices"
	"sort"
	"strconv"
	"strings"

	"github.com/google/pprof/profile"
	"github.com/ianlancetaylor/demangle"
)

// UnmatchedOp is the reserved op class returned when no OpRule matches a kernel key.
const UnmatchedOp = "(unmatched)"

// OpRule is a parsed regex-to-op mapping line from an ops rules table.
type OpRule struct {
	Line    int
	Pattern string
	Op      string
	re      *regexp.Regexp
}

// Match reports whether r matches kernel.
func (r OpRule) Match(kernel string) bool {
	return r.re != nil && r.re.MatchString(kernel)
}

// ParseOpsRules parses first-match-wins regex-to-op mapping rules from opsText.
//
// Blank lines, `#` comments, and combine declarations (`op = term ...`) are
// ignored. Each rule line consists of a Go regular expression (optionally
// quoted with "..." or `...`) followed by whitespace and an op name. The op
// name "(unmatched)" is reserved and rejected.
func ParseOpsRules(opsText string) ([]OpRule, error) {
	var rules []OpRule
	sc := bufio.NewScanner(strings.NewReader(opsText))
	for lineNo := 1; sc.Scan(); lineNo++ {
		line := strings.TrimSpace(sc.Text())
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		if fields := strings.Fields(line); len(fields) >= 2 && fields[1] == "=" && line[0] != '"' && line[0] != '`' {
			continue
		}
		pattern, op, err := splitOpRule(line)
		if err != nil {
			return nil, fmt.Errorf("overview: ops rules line %d: %w", lineNo, err)
		}
		if op == UnmatchedOp {
			return nil, fmt.Errorf("overview: ops rules line %d: op name %s is reserved", lineNo, UnmatchedOp)
		}
		re, err := regexp.Compile(pattern)
		if err != nil {
			return nil, fmt.Errorf("overview: ops rules line %d: invalid regex %q: %w", lineNo, pattern, err)
		}
		rules = append(rules, OpRule{
			Line:    lineNo,
			Pattern: pattern,
			Op:      op,
			re:      re,
		})
	}
	if err := sc.Err(); err != nil {
		return nil, fmt.Errorf("overview: scan ops rules: %w", err)
	}
	return rules, nil
}

func splitOpRule(line string) (pattern, op string, err error) {
	switch line[0] {
	case '"', '`':
		quote := line[0]
		end := -1
		for i := 1; i < len(line); i++ {
			if quote == '"' && line[i] == '\\' {
				i++
				continue
			}
			if line[i] == quote {
				end = i
				break
			}
		}
		if end < 0 {
			return "", "", errors.New("unterminated quoted pattern")
		}
		pattern, err = strconv.Unquote(line[:end+1])
		if err != nil {
			return "", "", fmt.Errorf("unquote pattern: %w", err)
		}
		rest := strings.Fields(strings.TrimSpace(line[end+1:]))
		if len(rest) != 1 {
			return "", "", fmt.Errorf("expected single op name after pattern, got %d fields", len(rest))
		}
		return pattern, rest[0], nil
	default:
		fields := strings.Fields(line)
		if len(fields) != 2 {
			return "", "", fmt.Errorf("expected <regex> <op>, got %d fields", len(fields))
		}
		return fields[0], fields[1], nil
	}
}

// ClassifyKernel returns the first matching op class for kernel in rules, or
// UnmatchedOp if no rule matches.
func ClassifyKernel(kernel string, rules []OpRule) string {
	for _, r := range rules {
		if r.Match(kernel) {
			return r.Op
		}
	}
	return UnmatchedOp
}

// KernelKey normalizes a raw or mangled CUDA kernel symbol into a demangled
// key without parameter lists or template arguments.
func KernelKey(name string) string {
	name = strings.TrimSpace(name)
	if name == "" {
		return ""
	}
	if d, err := demangle.ToString(name); err == nil && d != "" {
		return stripTemplateAndParams(d)
	}
	return stripTemplateAndParams(name)
}

func stripTemplateAndParams(d string) string {
	s := strings.ReplaceAll(d, "(anonymous namespace)", "{anonymous}")
	depth := 0
	cut := len(s)
	for j := 0; j < len(s); j++ {
		switch s[j] {
		case '<':
			depth++
		case '>':
			if depth > 0 {
				depth--
			}
		case '(':
			if depth == 0 {
				cut = j
				j = len(s)
			}
		}
	}
	s = s[:cut]
	var out strings.Builder
	out.Grow(len(s))
	depth = 0
	for i := 0; i < len(s); i++ {
		switch s[i] {
		case '<':
			depth++
		case '>':
			if depth > 0 {
				depth--
			}
		default:
			if depth == 0 {
				out.WriteByte(s[i])
			}
		}
	}
	res := strings.TrimSpace(out.String())
	res = strings.TrimPrefix(res, "void ")
	return strings.TrimSpace(res)
}

// OpBreakdown summarizes GPU time and launch counts for a single op class.
type OpBreakdown struct {
	Op              string  `json:"op"`
	UsPerStep       float64 `json:"us_per_step"`
	TotalUs         float64 `json:"total_us"`
	LaunchesPerStep float64 `json:"launches_per_step"`
	Launches        int64   `json:"launches"`
	MeanUs          float64 `json:"mean_us"`
	SharePct        float64 `json:"share_pct"`
}

// KernelRow summarizes a single normalized CUDA kernel in a profile.
type KernelRow struct {
	Kernel     string  `json:"kernel"`
	Op         string  `json:"op"`
	Launches   int64   `json:"launches"`
	TotalUs    float64 `json:"total_us"`
	UsPerStep  float64 `json:"us_per_step"`
	MeanUs     float64 `json:"mean_us"`
	SharePct   float64 `json:"share_pct"`
	LaunchMode string  `json:"launch_mode"` // "graphed", "eager", "mixed"
}

// ProfileSummary is a model-agnostic summary of a GPU kernel pprof profile.
type ProfileSummary struct {
	profile          *profile.Profile
	ID               string        `json:"id,omitempty"`
	Name             string        `json:"name,omitempty"`
	Source           string        `json:"source,omitempty"`
	SHA256           string        `json:"sha256,omitempty"`
	SourceName       string        `json:"source_name,omitempty"`
	StepUs           float64       `json:"step_us"`
	SummedKernelUs   float64       `json:"summed_kernel_us"`
	StepLaunches     float64       `json:"step_launches"`
	Replays          int           `json:"replays"`
	UniqueKernels    int           `json:"unique_kernels"`
	TotalLaunches    int64         `json:"total_launches"`
	EagerLaunches    int64         `json:"eager_launches"`
	GraphedLaunches  int64         `json:"graphed_launches"`
	StagingMemcpy    int64         `json:"staging_memcpy"`
	UnmatchedKernels []string      `json:"unmatched_kernels"`
	Ops              []OpBreakdown `json:"ops"`
	TopKernels       []KernelRow   `json:"top_kernels"`
}

// Clone returns a deep copy of ProfileSummary.
func (s ProfileSummary) Clone() ProfileSummary {
	cp := s
	cp.UnmatchedKernels = slices.Clone(s.UnmatchedKernels)
	if cp.UnmatchedKernels == nil {
		cp.UnmatchedKernels = []string{}
	}
	cp.Ops = slices.Clone(s.Ops)
	if cp.Ops == nil {
		cp.Ops = []OpBreakdown{}
	}
	cp.TopKernels = slices.Clone(s.TopKernels)
	if cp.TopKernels == nil {
		cp.TopKernels = []KernelRow{}
	}
	return cp
}

// OpDelta records the per-step delta for a single op class between Baseline and Target.
type OpDelta struct {
	Op               string  `json:"op"`
	BaselineUs       float64 `json:"baseline_us"`
	TargetUs         float64 `json:"target_us"`
	DeltaUs          float64 `json:"delta_us"`
	DeltaPct         float64 `json:"delta_pct"`
	BaselineSharePct float64 `json:"baseline_share_pct"`
	TargetSharePct   float64 `json:"target_share_pct"`
	BaselineLaunches float64 `json:"baseline_launches"`
	TargetLaunches   float64 `json:"target_launches"`
}

// ReloadPoint captures a single hot-reload generation observation in a
// reload-over-reload performance trend.
type ReloadPoint struct {
	Gen         int     `json:"gen"`
	Timestamp   string  `json:"ts,omitempty"`
	Outcome     string  `json:"outcome"` // "startup", "kept", "refused"
	MsPerStep   float64 `json:"ms_per_step"`
	StepsPerSec float64 `json:"steps_per_sec,omitempty"`
	Digest      string  `json:"digest,omitempty"`
	SpeedupX    float64 `json:"speedup_x,omitempty"`
	DeltaPrevMs float64 `json:"delta_prev_ms,omitempty"`
	ReloadTimeS float64 `json:"reload_time_s,omitempty"`
	Note        string  `json:"note,omitempty"`
}

// CompareReport holds the comparison between a baseline and target ProfileSummary.
type CompareReport struct {
	Title            string         `json:"title,omitempty"`
	Baseline         ProfileSummary `json:"baseline"`
	Target           ProfileSummary `json:"target"`
	SpeedupX         float64        `json:"speedup_x"`
	StepDeltaUs      float64        `json:"step_delta_us"`
	StepDeltaPct     float64        `json:"step_delta_pct"`
	LaunchReductionX float64        `json:"launch_reduction_x"`
	StagingSaved     int64          `json:"staging_saved"`
	PerOpDeltas      []OpDelta      `json:"per_op_deltas"`
	History          []ReloadPoint  `json:"history,omitempty"`
}

// SummarizeOptions customizes SummarizePprofWithOptions.
type SummarizeOptions struct {
	ID                   string
	Name                 string
	Source               string
	PrimaryGraphID       int
	IncludeAllInOps      bool
	AllowLabelOpFallback bool
}

// SummarizePprof parses a pprof protobuf payload and summarizes kernel op
// breakdowns, launch counts, graphed vs eager split, staging memcpy launches,
// and unmatched kernels using rules.
func SummarizePprof(pprofBytes []byte, rules []OpRule) (ProfileSummary, error) {
	return SummarizePprofWithOptions(pprofBytes, rules, SummarizeOptions{})
}

// SummarizePprofWithOptions parses pprofBytes with explicit metadata and graph selection options.
func SummarizePprofWithOptions(pprofBytes []byte, rules []OpRule, opts SummarizeOptions) (ProfileSummary, error) {
	p, err := profile.Parse(bytes.NewReader(pprofBytes))
	if err != nil {
		return ProfileSummary{}, fmt.Errorf("overview: profile.Parse: %w", err)
	}
	timeIdx, countIdx := findPprofSampleIndices(p)
	if timeIdx < 0 {
		return ProfileSummary{}, errors.New("overview: pprof missing duration sample type")
	}

	digest := sha256.Sum256(pprofBytes)
	replays := parseGraphReplays(p)

	type opAcc struct {
		ns       int64
		launches int64
	}
	type kernAcc struct {
		op        string
		ns        int64
		launches  int64
		graphed   int64
		eager     int64
		stepNs    int64
		stepCount int64
	}

	stepGraphID := ""
	stepDivisor := 1
	var graphWallNs int64

	if opts.PrimaryGraphID > 0 {
		if r, ok := replays[opts.PrimaryGraphID]; ok && r.replays > 0 {
			stepGraphID = strconv.Itoa(opts.PrimaryGraphID)
			stepDivisor = r.replays
			graphWallNs = r.totalDurationNanos
		}
	}
	if stepGraphID == "" && len(replays) > 0 {
		var best graphReplay
		for _, r := range replays {
			if r.replays <= 0 {
				continue
			}
			if best.replays == 0 || r.totalDurationNanos > best.totalDurationNanos ||
				(r.totalDurationNanos == best.totalDurationNanos && r.replays > best.replays) {
				best = r
			}
		}
		if best.replays > 0 {
			stepGraphID = strconv.Itoa(best.graphID)
			stepDivisor = best.replays
			graphWallNs = best.totalDurationNanos
		}
	}

	stepLabels := make(map[string]struct{})
	for _, s := range p.Sample {
		if st := s.Label["step"]; len(st) > 0 && st[0] != "" {
			stepLabels[st[0]] = struct{}{}
		}
	}
	if stepGraphID == "" && len(stepLabels) > 0 {
		stepDivisor = len(stepLabels)
	}

	opAll := make(map[string]*opAcc)
	opStep := make(map[string]*opAcc)
	kerns := make(map[string]*kernAcc)
	unmatchedSet := make(map[string]struct{})

	var (
		totalNs         int64
		totalLaunches   int64
		graphedLaunches int64
		eagerLaunches   int64
		graphedNs       int64
		eagerNs         int64
		stepSummedNs    int64
		stepLaunches    int64
		stagingMemcpy   int64
	)

	for _, s := range p.Sample {
		if timeIdx >= len(s.Value) {
			continue
		}
		dur := s.Value[timeIdx]
		var cnt int64 = 1
		if countIdx >= 0 && countIdx < len(s.Value) {
			cnt = s.Value[countIdx]
		}
		if cnt <= 0 && dur <= 0 {
			continue
		}
		if cnt <= 0 {
			cnt = 1
		}

		rawName := ""
		if len(s.Location) > 0 && len(s.Location[0].Line) > 0 && s.Location[0].Line[0].Function != nil {
			rawName = s.Location[0].Line[0].Function.Name
		} else if names := s.Label["name"]; len(names) > 0 {
			rawName = names[0]
		}
		key := KernelKey(rawName)
		if key == "" {
			key = "(unknown)"
		}

		op := ClassifyKernel(key, rules)
		if op == UnmatchedOp && opts.AllowLabelOpFallback {
			if ops := s.Label["op"]; len(ops) > 0 && ops[0] != "" {
				op = ops[0]
			}
		}
		if op == UnmatchedOp {
			unmatchedSet[key] = struct{}{}
		}

		mode := ""
		if modes := s.Label["launch_mode"]; len(modes) > 0 {
			mode = modes[0]
		}
		gid := ""
		if gids := s.Label["graph_id"]; len(gids) > 0 {
			gid = gids[0]
		}
		isGraphed := mode == "graphed" || (mode == "" && gid != "" && gid != "0")

		totalNs += dur
		totalLaunches += cnt
		if isGraphed {
			graphedLaunches += cnt
			graphedNs += dur
		} else {
			eagerLaunches += cnt
			eagerNs += dur
		}
		if isStagingMemcpyKernel(key, op) {
			stagingMemcpy += cnt
		}

		oa := opAll[op]
		if oa == nil {
			oa = &opAcc{}
			opAll[op] = oa
		}
		oa.ns += dur
		oa.launches += cnt

		inStep := opts.IncludeAllInOps || stepGraphID == "" || gid == stepGraphID
		if inStep {
			osAcc := opStep[op]
			if osAcc == nil {
				osAcc = &opAcc{}
				opStep[op] = osAcc
			}
			osAcc.ns += dur
			osAcc.launches += cnt
			stepSummedNs += dur
			stepLaunches += cnt
		}

		ka := kerns[key]
		if ka == nil {
			ka = &kernAcc{op: op}
			kerns[key] = ka
		}
		ka.ns += dur
		ka.launches += cnt
		if isGraphed {
			ka.graphed += cnt
		} else {
			ka.eager += cnt
		}
		if inStep {
			ka.stepNs += dur
			ka.stepCount += cnt
		}
	}

	if stepDivisor <= 0 {
		stepDivisor = 1
	}

	summedKernelUs := float64(stepSummedNs) / 1e3 / float64(stepDivisor)
	var stepUs float64
	switch {
	case opts.IncludeAllInOps:
		stepUs = float64(graphedNs+eagerNs) / 1e3 / float64(stepDivisor)
		if graphWallNs > 0 {
			stepUs = float64(graphWallNs+eagerNs) / 1e3 / float64(stepDivisor)
		}
	case graphWallNs > 0:
		stepUs = float64(graphWallNs) / 1e3 / float64(stepDivisor)
	case p.DurationNanos > 0:
		stepUs = float64(p.DurationNanos) / 1e3 / float64(stepDivisor)
	default:
		stepUs = summedKernelUs
	}
	if stepUs <= 0 {
		stepUs = summedKernelUs
	}

	opSource := opStep
	opTotalNs := stepSummedNs
	if len(opSource) == 0 {
		opSource = opAll
		opTotalNs = totalNs
	}
	ops := make([]OpBreakdown, 0, len(opSource))
	for op, acc := range opSource {
		usPerStep := float64(acc.ns) / 1e3 / float64(stepDivisor)
		totUs := float64(acc.ns) / 1e3
		meanUs := 0.0
		if acc.launches > 0 {
			meanUs = totUs / float64(acc.launches)
		}
		share := 0.0
		if opTotalNs > 0 {
			share = 100.0 * float64(acc.ns) / float64(opTotalNs)
		}
		ops = append(ops, OpBreakdown{
			Op:              op,
			UsPerStep:       round2(usPerStep),
			TotalUs:         round2(totUs),
			LaunchesPerStep: round2(float64(acc.launches) / float64(stepDivisor)),
			Launches:        acc.launches,
			MeanUs:          round2(meanUs),
			SharePct:        round2(share),
		})
	}
	sort.Slice(ops, func(i, j int) bool {
		if ops[i].UsPerStep != ops[j].UsPerStep {
			return ops[i].UsPerStep > ops[j].UsPerStep
		}
		return ops[i].Op < ops[j].Op
	})

	topK := make([]KernelRow, 0, len(kerns))
	for k, acc := range kerns {
		totUs := float64(acc.ns) / 1e3
		meanUs := 0.0
		if acc.launches > 0 {
			meanUs = totUs / float64(acc.launches)
		}
		share := 0.0
		if totalNs > 0 {
			share = 100.0 * float64(acc.ns) / float64(totalNs)
		}
		mode := "eager"
		if acc.graphed > 0 && acc.eager > 0 {
			mode = "mixed"
		} else if acc.graphed > 0 {
			mode = "graphed"
		}
		kStepUs := float64(acc.stepNs) / 1e3 / float64(stepDivisor)
		if acc.stepNs == 0 {
			kStepUs = totUs / float64(stepDivisor)
		}
		topK = append(topK, KernelRow{
			Kernel:     k,
			Op:         acc.op,
			Launches:   acc.launches,
			TotalUs:    round2(totUs),
			UsPerStep:  round2(kStepUs),
			MeanUs:     round2(meanUs),
			SharePct:   round2(share),
			LaunchMode: mode,
		})
	}
	sort.Slice(topK, func(i, j int) bool {
		if topK[i].TotalUs != topK[j].TotalUs {
			return topK[i].TotalUs > topK[j].TotalUs
		}
		if topK[i].Launches != topK[j].Launches {
			return topK[i].Launches > topK[j].Launches
		}
		return topK[i].Kernel < topK[j].Kernel
	})

	unmatched := make([]string, 0, len(unmatchedSet))
	for k := range unmatchedSet {
		unmatched = append(unmatched, k)
	}
	sort.Strings(unmatched)

	sourceName := ""
	for _, cm := range p.Comments {
		if strings.HasPrefix(cm, "source=") {
			sourceName = strings.TrimPrefix(cm, "source=")
			break
		}
		if strings.HasPrefix(cm, "golden:source=") {
			sourceName = strings.TrimPrefix(cm, "golden:source=")
			break
		}
	}

	source := opts.Source
	if source == "" {
		source = "pprof"
	}

	return ProfileSummary{
		profile:          p,
		ID:               opts.ID,
		Name:             opts.Name,
		Source:           source,
		SHA256:           hex.EncodeToString(digest[:]),
		SourceName:       sourceName,
		StepUs:           round2(stepUs),
		SummedKernelUs:   round2(summedKernelUs),
		StepLaunches:     round2(float64(stepLaunches) / float64(stepDivisor)),
		Replays:          stepDivisor,
		UniqueKernels:    len(kerns),
		TotalLaunches:    totalLaunches,
		EagerLaunches:    eagerLaunches,
		GraphedLaunches:  graphedLaunches,
		StagingMemcpy:    stagingMemcpy,
		UnmatchedKernels: unmatched,
		Ops:              ops,
		TopKernels:       topK,
	}, nil
}

// Compare computes a CompareReport contrasting baseline and target ProfileSummaries.
func Compare(baseline, target ProfileSummary) CompareReport {
	base := baseline.Clone()
	cur := target.Clone()

	stepDeltaUs := round2(cur.StepUs - base.StepUs)
	stepDeltaPct := 0.0
	if base.StepUs > 0 {
		stepDeltaPct = round2(100.0 * (cur.StepUs - base.StepUs) / base.StepUs)
	}
	speedup := 0.0
	if cur.StepUs > 0 && base.StepUs > 0 {
		speedup = round2(base.StepUs / cur.StepUs)
	}
	launchRed := 0.0
	if cur.StepLaunches > 0 && base.StepLaunches > 0 {
		launchRed = round2(base.StepLaunches / cur.StepLaunches)
	} else if cur.TotalLaunches > 0 && base.TotalLaunches > 0 {
		launchRed = round2(float64(base.TotalLaunches) / float64(cur.TotalLaunches))
	}

	baseOps := make(map[string]OpBreakdown, len(base.Ops))
	for _, o := range base.Ops {
		baseOps[o.Op] = o
	}
	curOps := make(map[string]OpBreakdown, len(cur.Ops))
	for _, o := range cur.Ops {
		curOps[o.Op] = o
	}
	opNames := make(map[string]struct{}, len(baseOps)+len(curOps))
	for k := range baseOps {
		opNames[k] = struct{}{}
	}
	for k := range curOps {
		opNames[k] = struct{}{}
	}

	deltas := make([]OpDelta, 0, len(opNames))
	for op := range opNames {
		b := baseOps[op]
		c := curOps[op]
		dUs := round2(c.UsPerStep - b.UsPerStep)
		dPct := 0.0
		if b.UsPerStep > 0 {
			dPct = round2(100.0 * (c.UsPerStep - b.UsPerStep) / b.UsPerStep)
		} else if c.UsPerStep > 0 {
			dPct = 100.0
		}
		deltas = append(deltas, OpDelta{
			Op:               op,
			BaselineUs:       b.UsPerStep,
			TargetUs:         c.UsPerStep,
			DeltaUs:          dUs,
			DeltaPct:         dPct,
			BaselineSharePct: b.SharePct,
			TargetSharePct:   c.SharePct,
			BaselineLaunches: b.LaunchesPerStep,
			TargetLaunches:   c.LaunchesPerStep,
		})
	}
	sort.Slice(deltas, func(i, j int) bool {
		ai := math.Abs(deltas[i].DeltaUs)
		aj := math.Abs(deltas[j].DeltaUs)
		if ai != aj {
			return ai > aj
		}
		return deltas[i].Op < deltas[j].Op
	})

	return CompareReport{
		Baseline:         base,
		Target:           cur,
		SpeedupX:         speedup,
		StepDeltaUs:      stepDeltaUs,
		StepDeltaPct:     stepDeltaPct,
		LaunchReductionX: launchRed,
		StagingSaved:     base.StagingMemcpy - cur.StagingMemcpy,
		PerOpDeltas:      deltas,
	}
}

func isStagingMemcpyKernel(key, op string) bool {
	return op == "staging_copy" || strings.Contains(key, "memcpy_kernel")
}

type graphReplay struct {
	graphID            int
	replays            int
	totalDurationNanos int64
}

func parseGraphReplays(p *profile.Profile) map[int]graphReplay {
	replays := make(map[int]graphReplay)
	prefixes := []string{"graph_replay=", "golden:graph_replay="}
	for _, cm := range p.Comments {
		val := ""
		for _, pref := range prefixes {
			if strings.HasPrefix(cm, pref) {
				val = cm[len(pref):]
				break
			}
		}
		if val == "" {
			continue
		}
		parts := strings.Split(val, ":")
		if len(parts) < 3 {
			continue
		}
		gid, err1 := strconv.Atoi(parts[0])
		rep, err2 := strconv.Atoi(parts[1])
		tot, err3 := strconv.ParseInt(parts[2], 10, 64)
		if err1 == nil && err2 == nil && err3 == nil {
			replays[gid] = graphReplay{graphID: gid, replays: rep, totalDurationNanos: tot}
		}
	}
	return replays
}

func findPprofSampleIndices(p *profile.Profile) (timeIdx, countIdx int) {
	timeIdx, countIdx = -1, -1
	for i, st := range p.SampleType {
		switch st.Type {
		case "kernel_time", "gpu_nanoseconds", "gpu_time":
			if timeIdx < 0 {
				timeIdx = i
			}
		case "activity", "launches", "samples", "count":
			if countIdx < 0 {
				countIdx = i
			}
		}
	}
	if timeIdx < 0 {
		for i, st := range p.SampleType {
			if st.Unit == "nanoseconds" {
				timeIdx = i
				break
			}
		}
	}
	if timeIdx < 0 && len(p.SampleType) > 0 {
		timeIdx = 0
	}
	if countIdx < 0 {
		for i, st := range p.SampleType {
			if st.Unit == "count" && i != timeIdx {
				countIdx = i
				break
			}
		}
	}
	return timeIdx, countIdx
}

func round2(v float64) float64 {
	if math.IsNaN(v) || math.IsInf(v, 0) {
		return 0
	}
	return math.Round(v*100) / 100
}
