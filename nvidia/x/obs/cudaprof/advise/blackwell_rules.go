package advise

import (
	"encoding/json"
	"fmt"
	"regexp"
	"strings"

	"github.com/tmc/lib/nvidia/x/isa/ptx"
	"github.com/tmc/lib/nvidia/x/isa/sass"
	"github.com/tmc/lib/nvidia/x/obs/internal/obsprofcore"
)

// minMulticastReuseCTAs is an uncalibrated opportunity threshold, not a hardware limit.
const minMulticastReuseCTAs = 2

type ruleWorkload struct {
	ExactParity       bool `json:"exact_parity"`
	AccuracySensitive bool `json:"accuracy_sensitive"`
}

type ruleKernelMetadata struct {
	ruleWorkload
	Splits          *uint64                 `json:"splits"`
	KVTiles         *uint64                 `json:"kv_tiles"`
	SeqLen          *uint64                 `json:"seq_len"`
	KVTileTokens    *uint64                 `json:"kv_tile_tokens"`
	WeightReuseCTAs uint64                  `json:"weight_reuse_ctas"`
	Arguments       map[string]ruleArgument `json:"arguments"`
}

type ruleArgument struct {
	Offset *uint64 `json:"offset"`
	Type   string  `json:"type"`
}

var (
	attentionSymbol     = regexp.MustCompile(`(?:^|[^a-z0-9])(?:attention|attn|softmax|fmha|flash_fwd|mla_paged)(?:$|[^a-z0-9])`)
	decodeSymbol        = regexp.MustCompile(`(?:^|[^a-z0-9])(?:decode|paged_attention|flash_fwd_splitkv|fmha_cutlassf|mla_paged_fwd)(?:$|[^a-z0-9])`)
	prefillSymbol       = regexp.MustCompile(`(?:^|[^a-z0-9])(?:prefill|extend|varlen|ragged|context_attention)(?:$|[^a-z0-9])`)
	gemmSymbol          = regexp.MustCompile(`(?:^|[^a-z0-9])(?:gemm|gemv|matmul)(?:$|[^a-z0-9])`)
	normalizationSymbol = regexp.MustCompile(`(?:^|[^a-z0-9])(?:rmsnorm|rms_norm|layernorm|layer_norm|normalization|normalize|norm)(?:$|[^a-z0-9])`)
)

func auditBlackwellRules(cap *obsprofcore.Capture, arch string, disasm *sass.Disassembly, modules map[*sass.Function]string, mod *ptx.Module, report *Report) {
	metadata := readRuleMetadata(cap)
	sm := parseSM(arch)
	var functions []*sass.Function
	if disasm != nil {
		functions = disasm.Functions
	}
	byName := make(map[string]int)
	for _, fn := range functions {
		byName[fn.Name]++
	}
	ptxByName := make(map[string][]ptx.Instruction)
	var ptxOnly []*sass.Function
	if mod != nil {
		for _, k := range mod.Kernels {
			if !k.Entry {
				continue
			}
			ptxByName[k.Name] = k.Instructions
			if byName[k.Name] == 0 {
				ptxOnly = append(ptxOnly, &sass.Function{Name: k.Name})
			}
		}
	}
	for _, entries := range [][]*sass.Function{functions, ptxOnly} {
		for _, fn := range entries {
			meta := metadata.Kernels[fn.Name]
			name := strings.ToLower(sass.MatchKey(fn.Name))
			loc := Location{Kernel: fn.Name, Module: modules[fn]}
			var tma, approx string
			var tensor, clustered bool
			for _, inst := range fn.Instructions {
				op := strings.ToUpper(inst.Opcode)
				base := sass.BaseOpcode(op)
				switch base {
				case "UTMALDG":
					tma = op
				}
				tensor = tensor || tensorFamilies[base] == "tcgen05"
				clustered = clustered || strings.Contains(op, ".2CTA") || strings.Contains(op, ".MULTICAST")
				if op == "MUFU.RSQ" || op == "MUFU.RCP" || op == "MUFU.RSQ64H" || op == "MUFU.RCP64H" || op == "MUFU.EX2" {
					approx = op
				}
			}
			for _, inst := range ptxByName[fn.Name] {
				if byName[fn.Name] > 1 {
					break // No unambiguous PTX-to-image association.
				}
				op := inst.Opcode
				clustered = clustered || strings.Contains(op, "cta_group::2") || strings.Contains(op, ".multicast")
				if shared, global := strings.Index(op, ".shared::"), strings.Index(op, ".global"); strings.HasPrefix(op, "cp.async.bulk.tensor.") && shared >= 0 && global > shared {
					tma = op
				}
				if strings.HasPrefix(op, "div.approx.") {
					approx = op
				}
			}
			if (sm == 100 || sm == 103) && approx != "" &&
				(metadata.ExactParity || metadata.AccuracySensitive || meta.ExactParity || meta.AccuracySensitive) &&
				(attentionSymbol.MatchString(name) || normalizationSymbol.MatchString(name)) && !gemmSymbol.MatchString(name) {
				report.Items = append(report.Items, Item{
					Rule: "fast-math-approx-drift", Severity: SeverityContext, Category: CategoryCompute, EvidenceLevel: EvidenceSuspected, Location: loc, NoRuntimeAttribution: true,
					Finding:                  fmt.Sprintf("%s can change rounding in a precision-sensitive path; even 1 ULP can affect parity. Actual error is unmeasured.", approx),
					ActionableRecommendation: "Compare against the precise implementation with the same inputs and reduction order.",
					NextMeasurement:          "measure max ULP and check exact output or greedy-token parity",
				})
			}
			if (sm == 100 || sm == 103) && (gemmSymbol.MatchString(name) || attentionSymbol.MatchString(name)) &&
				tensor && tma != "" && !clustered && meta.WeightReuseCTAs > minMulticastReuseCTAs && byName[fn.Name] == 1 {
				report.Items = append(report.Items, Item{
					Rule: "blackwell-tma-no-multicast", Severity: SeverityContext, Category: CategoryArchitecture, EvidenceLevel: EvidenceSuspected, Location: loc, NoRuntimeAttribution: true,
					Finding:                  fmt.Sprintf("tcgen05 and TMA without a retained 2-CTA or multicast marker; workload reports %d CTAs reusing an operand tile (uncalibrated threshold >%d).", meta.WeightReuseCTAs, minMulticastReuseCTAs),
					ActionableRecommendation: "Evaluate paired CTAs and cluster multicast for the shared tile. If using CLC, verify the cluster launch and cancellation path.",
					NextMeasurement:          "A/B DRAM sectors and wall time; verify exact-once coverage for CLC",
				})
			}
		}
	}
}

type ruleMetadata struct {
	ruleWorkload
	Kernels map[string]ruleKernelMetadata `json:"kernels"`
}

func readRuleMetadata(cap *obsprofcore.Capture) ruleMetadata {
	var metadata ruleMetadata
	if cap != nil && json.Unmarshal(cap.Metadata, &metadata) == nil {
		return metadata
	}
	return ruleMetadata{}
}
