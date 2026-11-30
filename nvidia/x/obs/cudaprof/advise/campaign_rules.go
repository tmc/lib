package advise

import (
	"encoding/binary"
	"encoding/hex"
	"fmt"
	"regexp"
	"strconv"
	"strings"

	"github.com/google/pprof/profile"
	isa_ptx "github.com/tmc/lib/nvidia/x/isa/ptx"
	"github.com/tmc/lib/nvidia/x/isa/sass"
	"github.com/tmc/lib/nvidia/x/obs/internal/obsprofcore"
)

const (
	// minCPAsyncDecodeLoads is the minimum number of cp.async / LDGSTS loads
	// before flagging an sm_90+ decode attention kernel that emits zero TMA
	// bulk tensor loads (UTMALDG/UBLKCP).
	minCPAsyncDecodeLoads = 2

	// moeGather1CTAMaxBlocks is the maximum grid block count for a 1-CTA MoE
	// gather launch (single CTA bottlenecking gather bandwidth at T<=64).
	moeGather1CTAMaxBlocks = 1

	// moeGatherMaxTokens is the token count ceiling (T=64) witnessed in the
	// v3.2 MoE C=64 gather fix (-11.1% vs v3.1, -19.4% vs Triton).
	moeGatherMaxTokens = 64

	// shortContextMinSplits is the minimum split-KV factor that triggers a
	// short-context split-KV accuracy/overhead warning when KV tiles are few.
	shortContextMinSplits = 8

	// shortContextMaxKVTiles is the maximum KV tile count (e.g. 2 tiles) at
	// which a high split-KV factor (SPLITS>=8) risks empty splits and flipped
	// greedy tokens.
	shortContextMaxKVTiles = 4

	// defaultKVTileTokens is the default KV tile size used to estimate KV tile
	// count from seq_len/kv_len when explicit kv_tiles labels are absent.
	defaultKVTileTokens = 128
)

var (
	reSplitsToken = regexp.MustCompile(`(?:^|_)splits?[_=]?(\d+)(?:$|_)`)
	reTilesToken  = regexp.MustCompile(`(?:^|_)(?:kv_?)?tiles?[_=]?(\d+)(?:$|_)`)
	reSeqLenToken = regexp.MustCompile(`(?:^|_)(?:seq|kv|ctx)(?:_?len)?[_=]?(\d+)(?:$|_)`)
	reTokensToken = regexp.MustCompile(`(?:^|_)t[_=]?(\d+)(?:$|_)`)
)

// auditCampaignRules runs the three campaign-derived audit rules:
//   - cpasync-decode-no-tma: sm_90+ attention decode kernels using cp.async /
//     LDGSTS with zero TMA bulk loads (v4 cp.async 2.2x slower than FA4 vs v5
//     TMA 1.39x faster).
//   - moe-1cta-gather: 1-CTA MoE gather kernels at T<=64 (v3.2 C=64 gather fix
//     -11.1% vs v3.1 / -19.4% vs Triton).
//   - short-context-splitkv: split-KV decode kernels with SPLITS>=8 over
//     short contexts (<=4 KV tiles; v4 flipped token at SPLITS=16 on 2 tiles).
func auditCampaignRules(cap *obsprofcore.Capture, arch string, disasm *sass.Disassembly, modules map[*sass.Function]string, ptx parsedPTX, launches []launchRecord, executed map[string]bool, report *Report) {
	if report == nil {
		return
	}
	auditCPAsyncDecodeNoTMA(arch, disasm, modules, ptx, executed, report)
	auditMoE1CTAGather(cap, launches, report)
	auditShortContextSplitKV(cap, launches, report)
}

func isDecodeAttentionKernel(name string, fm *FamilyMap) bool {
	n := strings.ToLower(sass.MatchKey(name))
	if !decodeSymbol.MatchString(n) || prefillSymbol.MatchString(n) || gemmSymbol.MatchString(n) {
		return false
	}
	if fm != nil {
		if fam, ok := fm.Lookup(name, demangleText(name)); ok {
			if fam == "attention" || fam == "mla" {
				return true
			}
		}
	}
	for _, kw := range []string{"attention", "attn", "flash", "fa2", "fa3", "fa4", "fmha", "sdpa", "mla", "paged"} {
		if strings.Contains(n, kw) {
			return true
		}
	}
	return false
}

func auditCPAsyncDecodeNoTMA(arch string, disasm *sass.Disassembly, modules map[*sass.Function]string, ptx parsedPTX, executed map[string]bool, report *Report) {
	sm := parseSM(arch)
	if sm < 90 {
		return
	}
	seen := make(map[string]bool)
	emit := func(kernel, mod string, pc uint64, file string, line int, cpAsyncCount int, kind string, level EvidenceLevel) {
		if seen[kernel] {
			return
		}
		seen[kernel] = true
		report.Items = append(report.Items, Item{
			Rule:                 "cpasync-decode-no-tma",
			Severity:             SeverityCost,
			Category:             CategoryMemory,
			EvidenceLevel:        level,
			NoRuntimeAttribution: level == EvidenceSuspected,
			Location: Location{
				Kernel: kernel,
				Module: mod,
				PC:     pc,
				File:   file,
				Line:   line,
			},
			Finding: fmt.Sprintf("Decode attention kernel %q on %s issues %d %s copies with 0 TMA bulk tensor loads (UTMALDG/UBLKCP); cp.async 1-CTA decode regressed 2.2x vs stock FA4 (184 vs 84 us) while TMA decode reached 1.39x-1.43x",
				kernel, arch, cpAsyncCount, kind),
			ActionableRecommendation: "Stage KV-cache decode tiles through Hopper/Blackwell TMA async bulk tensor loads (cp.async.bulk.tensor -> UTMALDG) rather than thread-level cp.async/LDGSTS, and verify bit-exact parity or dNLL if changing KV precision.",
			NextMeasurement:          "verify UTMALDG/UBLKCP appears in SASS and A/B decode latency and greedy token parity against stock FA4",
		})
	}

	if disasm != nil {
		for _, fn := range disasm.Functions {
			if len(executed) > 0 && !executed[fn.Name] {
				continue
			}
			if !isDecodeAttentionKernel(fn.Name, ptx.familyMap) {
				continue
			}
			var ldgsts, tmaLoads int
			var first sass.Instruction
			for _, inst := range fn.Instructions {
				base := sass.BaseOpcode(strings.ToUpper(inst.Opcode))
				switch base {
				case "LDGSTS":
					if ldgsts == 0 {
						first = inst
					}
					ldgsts++
				case "UTMALDG", "UBLKCP":
					tmaLoads++
				}
			}
			if ldgsts >= minCPAsyncDecodeLoads && tmaLoads == 0 {
				emit(fn.Name, modules[fn], first.Address, first.SourceFile, first.SourceLine, ldgsts, "LDGSTS (cp.async)", EvidenceObserved)
			}
		}
	}

	if ptx.module != nil {
		for _, k := range ptx.module.Kernels {
			if !k.Entry || seen[k.Name] {
				continue
			}
			if len(executed) > 0 && !executed[k.Name] {
				continue
			}
			if disasm != nil && disasm.Function(k.Name) != nil {
				continue
			}
			if !isDecodeAttentionKernel(k.Name, ptx.familyMap) {
				continue
			}
			var cpAsync, tmaBulk int
			var first isa_ptx.Instruction
			for _, inst := range k.Instructions {
				op := strings.ToLower(inst.Opcode)
				if strings.HasPrefix(op, "cp.async.bulk") {
					tmaBulk++
				} else if strings.HasPrefix(op, "cp.async.ca.shared.global") || strings.HasPrefix(op, "cp.async.cg.shared.global") {
					if cpAsync == 0 {
						first = inst
					}
					cpAsync++
				}
			}
			if cpAsync >= minCPAsyncDecodeLoads && tmaBulk == 0 {
				file := first.Loc.File
				line := first.Loc.Line
				if file == "" {
					file = ptx.file
					line = first.Line
				}
				emit(k.Name, "", 0, file, line, cpAsync, "cp.async", EvidenceSuspected)
			}
		}
	}
}

func isMoEGatherKernel(name string) bool {
	n := strings.ToLower(stripTemplateArgs(name))
	if !strings.Contains(n, "moe") && !strings.Contains(n, "expert") {
		return false
	}
	for _, kw := range []string{"gather", "permute", "align_block"} {
		if strings.Contains(n, kw) {
			return true
		}
	}
	return false
}

func auditMoE1CTAGather(cap *obsprofcore.Capture, launches []launchRecord, report *Report) {
	tokensByKernel := extractKernelIntLabels(cap, []string{"tokens", "num_tokens", "batch_tokens", "T"})
	seen := make(map[string]bool)
	for _, l := range launches {
		if seen[l.Kernel] || !isMoEGatherKernel(l.Kernel) {
			continue
		}
		if l.GridBlocks <= 0 || l.GridBlocks > moeGather1CTAMaxBlocks {
			continue
		}
		tokens := tokensByKernel[l.Kernel]
		if tokens == 0 {
			tokens = parseTokenMatch(reTokensToken, l.Kernel)
		}
		if tokens <= 0 || tokens > moeGatherMaxTokens {
			continue
		}
		seen[l.Kernel] = true
		tokNote := fmt.Sprintf("T=%d (<= %d)", tokens, moeGatherMaxTokens)
		report.Items = append(report.Items, Item{
			Rule:          "moe-1cta-gather",
			Severity:      SeverityCost,
			Category:      CategoryMemory,
			EvidenceLevel: EvidenceSuspected,
			Location:      l.Location,
			Finding: fmt.Sprintf("1-CTA MoE gather launch in kernel %q (grid=%d block, %s) serializes token gather across a single CTA; v3.2 MoE C=64 gather fix cut latency -11.1%% vs v3.1 (61.39 -> 54.58 us) and -19.4%% vs Triton with bit-exact parity",
				l.Kernel, l.GridBlocks, tokNote),
			ActionableRecommendation: "Parallelize the MoE token gather across multiple CTAs / vectorized tile loads (as in v3.2 C=64 gather) and benchmark on real routing rather than uniform routing.",
			NextMeasurement:          "A/B gather kernel latency on real routing at T=1..64 and verify torch.equal bit-exact output",
		})
	}
}

func isSplitKVKernel(name string) bool {
	n := strings.ToLower(stripTemplateArgs(name))
	hasSplit := strings.Contains(n, "splitkv") || strings.Contains(n, "split_kv") || strings.Contains(n, "splitk") || strings.Contains(n, "split_k")
	if !hasSplit {
		return false
	}
	for _, kw := range []string{"attention", "attn", "flash", "fa2", "fa3", "fa4", "fmha", "decode", "paged", "kv"} {
		if strings.Contains(n, kw) {
			return true
		}
	}
	return false
}

func auditShortContextSplitKV(cap *obsprofcore.Capture, launches []launchRecord, report *Report) {
	metadata := readRuleMetadata(cap)
	seen := make(map[string]bool)
	sampled := make(map[string]bool)
	check := func(kernel string, loc Location, sample *profile.Sample) {
		if seen[kernel] {
			return
		}
		meta := metadata.Kernels[kernel]
		n := strings.ToLower(sass.MatchKey(kernel))
		if prefillSymbol.MatchString(n) || gemmSymbol.MatchString(n) ||
			(!isSplitKVKernel(kernel) && !(isDecodeAttentionKernel(kernel, nil) &&
				(meta.Splits != nil || meta.Arguments["splits"].Offset != nil))) {
			return
		}
		splits, kvTiles, basis := shortContextGeometry(sample, meta, n)
		if splits < shortContextMinSplits || kvTiles == 0 || kvTiles > shortContextMaxKVTiles || splits <= kvTiles {
			return
		}
		seen[kernel] = true
		report.Items = append(report.Items, Item{
			Rule:          "short-context-splitkv",
			Severity:      SeverityCost,
			Category:      CategoryCompute,
			EvidenceLevel: EvidenceObserved,
			Location:      loc,
			Finding: fmt.Sprintf("Short-context split-KV decode in kernel %q uses SPLITS=%d across only %d KV tile(s) (%s). Empty splits can add reduction work and change rounding.",
				kernel, splits, kvTiles, basis),
			ActionableRecommendation: "Clamp split-KV count to at most the active KV tile count (SPLITS <= kv_tiles) or disable split-KV on short contexts (<= 4 KV tiles) to avoid empty partial reductions and reduction-order drift.",
			NextMeasurement:          "verify greedy token parity and max-ULP error vs FP64 reference across short contexts (1-4 KV tiles) with clamped SPLITS",
		})
	}

	locs := make(map[string]Location)
	for _, l := range launches {
		locs[l.Kernel] = l.Location
	}
	if cap != nil && cap.Profile != nil {
		for _, sample := range cap.Profile.Sample {
			kernel := extractKernelNameFromSample(sample)
			if kernel == "" {
				continue
			}
			sampled[kernel] = true
			loc := locs[kernel]
			loc.Kernel = kernel
			check(kernel, loc, sample)
		}
	}
	for _, l := range launches {
		if !sampled[l.Kernel] {
			loc := l.Location
			loc.Kernel = l.Kernel
			check(l.Kernel, loc, &profile.Sample{})
		}
	}
}

func extractKernelIntLabels(cap *obsprofcore.Capture, keys []string) map[string]int {
	out := make(map[string]int)
	if cap == nil || cap.Profile == nil {
		return out
	}
	for _, s := range cap.Profile.Sample {
		k := extractKernelNameFromSample(s)
		if k == "" || out[k] > 0 {
			continue
		}
		if v := sampleIntLabel(s, keys); v > 0 {
			out[k] = v
		}
	}
	return out
}

func sampleIntLabel(s *profile.Sample, keys []string) int {
	if s == nil {
		return 0
	}
	for _, key := range keys {
		if vals := s.NumLabel[key]; len(vals) > 0 && vals[0] > 0 {
			return int(vals[0])
		}
		if vals := s.Label[key]; len(vals) > 0 {
			if n, err := strconv.Atoi(strings.TrimSpace(vals[0])); err == nil && n > 0 {
				return n
			}
		}
	}
	return 0
}

func parseTokenMatch(re *regexp.Regexp, name string) int {
	m := re.FindStringSubmatch(strings.ToLower(stripTemplateArgs(name)))
	if len(m) < 2 {
		return 0
	}
	n, err := strconv.Atoi(m[1])
	if err != nil || n <= 0 {
		return 0
	}
	return n
}

func shortContextGeometry(sample *profile.Sample, meta ruleKernelMetadata, name string) (splits, tiles uint64, basis string) {
	var from []string
	aliases := map[string][]string{
		"splits":   {"num_splits", "kv_splits", "split_kv"},
		"kv_tiles": {"num_kv_tiles", "tiles"},
		"seq_len":  {"kv_len", "context_len"},
	}
	value := func(key string, explicit *uint64) (uint64, bool) {
		if arg, ok := meta.Arguments[key]; ok && len(sample.Label["args_hex"]) != 0 {
			from = append(from, "captured "+key)
			return capturedRuleArgument(sample, arg), true
		}
		if values := sample.NumLabel[key]; len(values) > 0 {
			from = append(from, "launch "+key)
			if len(values) == 1 && values[0] > 0 {
				return uint64(values[0]), true
			}
			return 0, true
		}
		if values := sample.Label[key]; len(values) > 0 {
			from = append(from, "launch "+key)
			if len(values) == 1 {
				n, err := strconv.ParseUint(values[0], 10, 64)
				if err == nil {
					return n, true
				}
			}
			return 0, true
		}
		if n := sampleIntLabel(sample, aliases[key]); n > 0 {
			from = append(from, "launch "+key)
			return uint64(n), true
		}
		if explicit != nil {
			from = append(from, "metadata "+key)
			return *explicit, true
		}
		return 0, false
	}
	fromSymbol := func(key string, re *regexp.Regexp) uint64 {
		if match := re.FindStringSubmatch(name); match != nil {
			if n, err := strconv.ParseUint(match[1], 10, 64); err == nil {
				from = append(from, "symbol "+key)
				return n
			}
		}
		return 0
	}
	if n, ok := value("splits", meta.Splits); ok {
		splits = n
	} else {
		splits = fromSymbol("splits", reSplitsToken)
	}
	if n, ok := value("kv_tiles", meta.KVTiles); ok {
		tiles = n
	} else {
		seq, haveSeq := value("seq_len", meta.SeqLen)
		if !haveSeq {
			tiles = fromSymbol("kv_tiles", reTilesToken)
			if tiles == 0 {
				seq = fromSymbol("seq_len", reSeqLenToken)
			}
		}
		if seq > 0 {
			tileSize := uint64(defaultKVTileTokens)
			if meta.KVTileTokens != nil {
				tileSize = *meta.KVTileTokens
			} else {
				from = append(from, "assumed 128 tokens/tile")
			}
			if tileSize > 0 {
				tiles = (seq-1)/tileSize + 1
			}
		}
	}
	return splits, tiles, strings.Join(from, ", ")
}

func capturedRuleArgument(sample *profile.Sample, arg ruleArgument) uint64 {
	values := sample.Label["args_hex"]
	if arg.Offset == nil || len(values) != 1 || len(sample.Label["args_absent"]) != 0 {
		return 0
	}
	var width uint64
	switch arg.Type {
	case "u32", "s32":
		width = 4
	case "u64", "s64":
		width = 8
	default:
		return 0
	}
	off := *arg.Offset
	size := uint64(len(values[0]) / 2)
	if len(values[0])%2 != 0 || off > size || width > size-off {
		return 0
	}
	var data [8]byte
	if _, err := hex.Decode(data[:], []byte(values[0][2*off:2*(off+width)])); err != nil {
		return 0
	}
	if width == 4 {
		n := binary.LittleEndian.Uint32(data[:])
		if arg.Type == "s32" && int32(n) < 0 {
			return 0
		}
		return uint64(n)
	}
	n := binary.LittleEndian.Uint64(data[:])
	if arg.Type == "s64" && int64(n) < 0 {
		return 0
	}
	return n
}
