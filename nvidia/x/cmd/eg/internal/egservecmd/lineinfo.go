package egservecmd

import (
	"fmt"
	"regexp"
	"strconv"
	"strings"

	"github.com/tmc/lib/nvidia/x/isa/sass"
)

const (
	// tuHeaderLines is the number of lines before Candidate #00's comment header
	// in BuildCompilableSimpleTrajectoryCUDA (4 header lines + 1 blank line = 5 lines,
	// so Candidate #00 starts its comment header at 1-based line 6).
	tuFirstCandidateCommentLine = 6
	tuLinesPerCandidate         = 32
	tuCUDALinesPerCandidate     = 30
)

var (
	ptxEntryOrFuncCandRe = regexp.MustCompile(`(?m)^\s*(?:\.visible\s+)?\.(?:entry|func)\s+(?:_Z\d+)?cand_(\d+)_`)
	ptxLocDirectiveRe    = regexp.MustCompile(`^\.loc\s+\d+\s+(\d+)\s+\d+`)
	ptxLeadingLabelRe    = regexp.MustCompile(`^\$[A-Za-z0-9_]+:\s*`)
	sassTextCandRe       = regexp.MustCompile(`cand_(\d+)_(?:fused_rmsnorm_swiglu_gemv|stage0_rmsnorm|stage1_swiglu_gemv)`)
	sassFileLineMarkerRe = regexp.MustCompile(`^//##\s*File\s+"[^"]*",\s*line\s+(\d+)`)
)

// CandidateTULineRange returns the 1-based inclusive [startLine, endLine] range
// of the 30 CUDA source lines for candidate candIdx inside the translation unit
// emitted by BuildCompilableSimpleTrajectoryCUDA.
func CandidateTULineRange(candIdx int) (startLine, endLine int) {
	if candIdx < 0 {
		return 0, 0
	}
	commentLine := tuFirstCandidateCommentLine + candIdx*tuLinesPerCandidate
	return commentLine + 1, commentLine + tuCUDALinesPerCandidate
}

// MapTUToCandidateLine maps a 1-based translation-unit line number from
// BuildCompilableSimpleTrajectoryCUDA to its 0-based candidate index
// (0..numCandidates-1) and 1-based local CUDA line number (1..30).
func MapTUToCandidateLine(tuLine int, numCandidates int) (candIdx int, localLine int, ok bool) {
	if numCandidates <= 0 || tuLine <= tuFirstCandidateCommentLine {
		return 0, 0, false
	}
	offset := tuLine - tuFirstCandidateCommentLine
	candIdx = offset / tuLinesPerCandidate
	localLine = offset % tuLinesPerCandidate
	if candIdx < 0 || candIdx >= numCandidates || localLine < 1 || localLine > tuCUDALinesPerCandidate {
		return 0, 0, false
	}
	return candIdx, localLine, true
}

func resolveCandidateAndLocalLine(curCandIdx int, rawLine int, numCandidates int) (candIdx int, localLine int, ok bool) {
	if cIdx, lLine, mapped := MapTUToCandidateLine(rawLine, numCandidates); mapped {
		if curCandIdx < 0 || cIdx == curCandIdx {
			return cIdx, lLine, true
		}
	}
	if curCandIdx >= 0 && rawLine >= 1 && rawLine <= tuCUDALinesPerCandidate {
		return curCandIdx, rawLine, true
	}
	if cIdx, lLine, mapped := MapTUToCandidateLine(rawLine, numCandidates); mapped {
		if curCandIdx >= 0 {
			return curCandIdx, lLine, true
		}
		return cIdx, lLine, true
	}
	return 0, 0, false
}

// ParsePTXWithLineInfo parses nvcc --ptx -lineinfo output into a two-level map:
// candIdx -> localLine (1..30) -> []string (PTX instructions).
// When .loc directives are absent in a candidate function, it falls back to
// opcode/construct heuristic line attribution.
func ParsePTXWithLineInfo(ptxText string, numCandidates int) map[int]map[int][]string {
	out := make(map[int]map[int][]string)
	if strings.TrimSpace(ptxText) == "" {
		return out
	}
	if numCandidates <= 0 {
		numCandidates = 24
	}

	ensureLineSlice := func(candIdx, localLine int, inst string) {
		if candIdx < 0 || candIdx >= numCandidates || localLine < 1 || localLine > tuCUDALinesPerCandidate {
			return
		}
		byLine, exists := out[candIdx]
		if !exists {
			byLine = make(map[int][]string)
			out[candIdx] = byLine
		}
		byLine[localLine] = append(byLine[localLine], inst)
	}

	curCandIdx := -1
	curLocalLine := 0
	var fb fallbackPTXState

	for _, rawLine := range strings.Split(ptxText, "\n") {
		line := strings.TrimSpace(rawLine)
		if line == "" {
			continue
		}

		if m := ptxEntryOrFuncCandRe.FindStringSubmatch(line); m != nil {
			if idx, err := strconv.Atoi(m[1]); err == nil {
				curCandIdx = idx
				curLocalLine = 0
				fb = fallbackPTXState{}
			}
			continue
		}

		if m := ptxLocDirectiveRe.FindStringSubmatch(line); m != nil {
			if tuLine, err := strconv.Atoi(m[1]); err == nil {
				if cIdx, lLine, ok := resolveCandidateAndLocalLine(curCandIdx, tuLine, numCandidates); ok {
					if curCandIdx < 0 {
						curCandIdx = cIdx
					}
					curLocalLine = lLine
				}
			}
			continue
		}

		if curCandIdx < 0 {
			continue
		}

		// Strip optional basic-block label prefix ($L__BB0_1:).
		if ptxLeadingLabelRe.MatchString(line) {
			line = strings.TrimSpace(ptxLeadingLabelRe.ReplaceAllString(line, ""))
		}
		if line == "" || line == "{" || line == "}" || line == ");" || line == ")" {
			continue
		}
		if strings.HasPrefix(line, "//") || strings.HasPrefix(line, "/*") || strings.HasPrefix(line, "*") {
			continue
		}
		if strings.HasPrefix(line, ".") {
			continue
		}

		// Remove trailing inline comment if present.
		if cIdx := strings.Index(line, "//"); cIdx > 0 {
			line = strings.TrimSpace(line[:cIdx])
		}

		targetLine := curLocalLine
		if targetLine < 1 || targetLine > tuCUDALinesPerCandidate {
			targetLine = inferPTXFallbackLine(line, &fb)
		}
		if targetLine >= 1 && targetLine <= tuCUDALinesPerCandidate {
			ensureLineSlice(curCandIdx, targetLine, line)
		}
	}

	return out
}

type fallbackPTXState struct {
	sawRsqrt    bool
	sawStShared bool
	sawLdShared bool
	inStage1    bool
	barCount    int
	ldGlobCount int
}

func inferPTXFallbackLine(inst string, fb *fallbackPTXState) int {
	clean := strings.TrimSpace(inst)
	if strings.HasPrefix(clean, "@") {
		if sp := strings.IndexAny(clean, " \t"); sp > 0 {
			clean = strings.TrimSpace(clean[sp+1:])
		}
	}

	switch {
	case strings.HasPrefix(clean, "createpolicy."):
		if fb.inStage1 || fb.sawStShared || fb.sawLdShared {
			return 22
		}
		return 6

	case strings.HasPrefix(clean, "ld.global"):
		fb.ldGlobCount++
		if fb.inStage1 || fb.sawStShared || fb.sawLdShared {
			return 22
		}
		if fb.ldGlobCount == 1 {
			return 6
		}
		if fb.sawRsqrt && !fb.sawStShared {
			return 12
		}
		return 22

	case strings.HasPrefix(clean, "cp.async"):
		fb.inStage1 = true
		return 22

	case strings.HasPrefix(clean, "shfl.sync"):
		return 9

	case strings.HasPrefix(clean, "bar.sync"):
		fb.barCount++
		if fb.inStage1 || fb.sawStShared || fb.sawRsqrt || fb.barCount > 1 {
			fb.inStage1 = true
			return 17
		}
		return 10

	case strings.HasPrefix(clean, "rsqrt."):
		fb.sawRsqrt = true
		return 11

	case strings.HasPrefix(clean, "st.shared"):
		fb.sawStShared = true
		return 13

	case strings.HasPrefix(clean, "ld.shared"):
		fb.sawLdShared = true
		fb.inStage1 = true
		return 21

	case strings.HasPrefix(clean, "st.local") || strings.HasPrefix(clean, "ld.local"):
		fb.inStage1 = true
		return 19

	case strings.HasPrefix(clean, "fma.") || strings.HasPrefix(clean, "ex2.") || strings.HasPrefix(clean, "rcp.") || strings.HasPrefix(clean, "div."):
		fb.inStage1 = true
		return 23

	case strings.HasPrefix(clean, "st.global"):
		fb.inStage1 = true
		return 25

	case strings.HasPrefix(clean, "lop3."):
		if fb.inStage1 || fb.sawStShared {
			return 21
		}
		return 13

	case strings.HasPrefix(clean, "mov.u32") && strings.Contains(clean, "%tid.x"):
		return 2

	case strings.HasPrefix(clean, "ret"):
		return 30

	default:
		if fb.inStage1 {
			return 23
		}
		return 7
	}
}

// ParseSASSWithLineInfo parses nvdisasm -c -g output into a two-level map:
// candIdx -> localLine (1..30) -> []AnnotatedSASSInst.
// It tracks .text.cand_XX_fused_rmsnorm_swiglu_gemv sections and active
// //## File "...", line <tuLine> markers, falling back to SASS opcode
// heuristics when line markers are absent.
func ParseSASSWithLineInfo(sassText string, numCandidates int) map[int]map[int][]AnnotatedSASSInst {
	out := make(map[int]map[int][]AnnotatedSASSInst)
	if strings.TrimSpace(sassText) == "" {
		return out
	}
	if numCandidates <= 0 {
		numCandidates = 24
	}

	curCandIdx := -1
	curLocalLine := 0
	var last *AnnotatedSASSInst // the instruction a following encoding word belongs to

	for _, rawLine := range strings.Split(sassText, "\n") {
		line := strings.TrimSpace(rawLine)
		if line == "" {
			continue
		}

		// Detect function/section header for cand_XX.
		if !strings.HasPrefix(line, "/*") && !strings.HasPrefix(line, "//##") {
			if m := sassTextCandRe.FindStringSubmatch(line); m != nil {
				if idx, err := strconv.Atoi(m[1]); err == nil {
					curCandIdx = idx
					curLocalLine = 0
				}
				continue
			}
		}

		// Detect nvdisasm -g source line marker: //## File ".../trajectory.cu", line 18
		if m := sassFileLineMarkerRe.FindStringSubmatch(line); m != nil {
			if tuLine, err := strconv.Atoi(m[1]); err == nil {
				if cIdx, lLine, ok := resolveCandidateAndLocalLine(curCandIdx, tuLine, numCandidates); ok {
					if curCandIdx < 0 {
						curCandIdx = cIdx
					}
					curLocalLine = lLine
				}
			}
			continue
		}

		if curCandIdx < 0 {
			continue
		}

		if hi, ok := sassHiWord(line); ok {
			if last != nil {
				last.enc.Hi = hi
			}
			last = nil
			continue
		}
		last = nil

		m := liveSASSHexLineRe.FindStringSubmatch(line)
		if m == nil {
			continue
		}

		pc, _ := strconv.ParseUint(m[1], 16, 64)
		mnemonic := strings.TrimSpace(m[2])
		operands := strings.TrimSpace(m[3])
		if strings.HasPrefix(mnemonic, "@") {
			parts := strings.Fields(mnemonic + " " + operands)
			if len(parts) >= 2 {
				mnemonic = parts[0] + " " + parts[1]
				operands = strings.Join(parts[2:], " ")
			}
		}
		if mnemonic == "NOP" {
			continue
		}

		// An instruction with no line information has no source line: it
		// is left out rather than placed by guess.
		targetLine := curLocalLine
		if targetLine < 1 || targetLine > tuCUDALinesPerCandidate {
			continue
		}

		inst := AnnotatedSASSInst{
			PC:         pc,
			Mnemonic:   mnemonic,
			Operands:   operands,
			SourceLine: targetLine,
			enc:        sass.Encoding{Lo: parseEncodingWord(m[4])},
		}

		byLine, exists := out[curCandIdx]
		if !exists {
			byLine = make(map[int][]AnnotatedSASSInst)
			out[curCandIdx] = byLine
		}
		byLine[targetLine] = append(byLine[targetLine], inst)
		last = &byLine[targetLine][len(byLine[targetLine])-1]
	}

	return out
}

// PopulatePerLineAnnotations sets it.LineAnnotations[line] for every
// 1-based CUDA source line: the stage the line belongs to, the static
// barrier proof, and the PTX and SASS the listings attribute to the line,
// with each SASS instruction's control fields decoded for it.Arch. It
// records no stall samples or costs: those need a measurement.
func PopulatePerLineAnnotations(
	it KernelStreamIteration,
	ptxByLine map[int][]string,
	sassByLine map[int][]AnnotatedSASSInst,
) KernelStreamIteration {
	ver := VerifySimpleKernelCandidate(it.CUDALines)
	proof := fmt.Sprintf("RAW=%t Uniform=%t AsyncWait=%t CrossWarpReduce=%t (static source check)",
		ver.RAWBarrierOK, ver.UniformBarrierOK, ver.AsyncWaitGroupOK, ver.CrossWarpReduceOK)
	numLines := max(len(it.CUDALines), tuCUDALinesPerCandidate)
	anns := make(map[int]InlineLineAnnotation, numLines)
	for line := 1; line <= numLines; line++ {
		ann := InlineLineAnnotation{
			Line:         line,
			BarrierProof: proof,
		}
		// kernelstream: Stage s0 on lines 1-14, Stage s1 from line 15.
		stage := 0
		if line >= 15 {
			stage = 1
		}
		ann.StageIndex = stage
		if stage < len(it.Stages) {
			ann.StageName = it.Stages[stage].StageName
			ann.Category = it.Stages[stage].Category
		}
		if ptxLines := ptxByLine[line]; len(ptxLines) > 0 {
			ann.PTXSnippet = strings.Join(ptxLines, "\n")
		}
		if insts := sassByLine[line]; len(insts) > 0 {
			ann.SASSInsts = withControls(insts, it.Arch)
			for i := range ann.SASSInsts {
				ann.SASSInsts[i].SourceLine = line
			}
		}
		anns[line] = ann
	}
	it.LineAnnotations = anns
	it.InlineAnnotatedText = renderInlineAnnotatedText(it, nil, nil)
	return it
}

// EnrichTrajectoryWithLineInfo parses PTX and SASS text (with or without
// -lineinfo / //## File markers) and populates complete 30-line per-line PTX
// and SASS correlations across all candidate iterations.
func EnrichTrajectoryWithLineInfo(iters []KernelStreamIteration, ptxText, sassText string) []KernelStreamIteration {
	if len(iters) == 0 {
		return nil
	}
	numCandidates := len(iters)
	for _, it := range iters {
		if it.Iteration+1 > numCandidates {
			numCandidates = it.Iteration + 1
		}
	}

	ptxMap := ParsePTXWithLineInfo(ptxText, numCandidates)
	sassMap := ParseSASSWithLineInfo(sassText, numCandidates)

	out := make([]KernelStreamIteration, len(iters))
	for i, it := range iters {
		candIdx := it.Iteration
		ptxByLine := ptxMap[candIdx]
		if len(ptxByLine) == 0 && candIdx != i {
			ptxByLine = ptxMap[i]
		}
		sassByLine := sassMap[candIdx]
		if len(sassByLine) == 0 && candIdx != i {
			sassByLine = sassMap[i]
		}
		out[i] = PopulatePerLineAnnotations(it, ptxByLine, sassByLine)
	}
	return out
}
