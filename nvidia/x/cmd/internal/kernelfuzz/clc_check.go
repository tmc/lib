package kernelfuzz

import (
	"strconv"
	"strings"

	"github.com/tmc/lib/nvidia/x/ir/contract"
	"github.com/tmc/lib/nvidia/x/isa/devicetable"
	"github.com/tmc/lib/nvidia/x/isa/ptx"
)

const (
	clcCancel = "clusterlaunchcontrol.try_cancel."
	clcQuery  = "clusterlaunchcontrol.query_cancel."
)

// checkCLCPtx checks entry-local lexical obligations. It does not establish
// control-flow reachability, barrier phase safety or exactly-once tile coverage.
func checkCLCPtx(src []byte, entry, arch string) (bool, []string) {
	mod, err := ptx.ParseBytes(src)
	if err != nil {
		return false, []string{"invalid_candidate_ptx"}
	}
	k := mod.Kernel(entry)
	if k == nil || !k.Entry || !k.Body {
		return false, []string{"missing_ptx_kernel"}
	}
	var uses, present bool
	for _, i := range k.Instructions {
		present = present || strings.HasPrefix(i.Opcode, "clusterlaunchcontrol.")
		uses = uses || strings.HasPrefix(i.Opcode, clcCancel)
	}
	if !present {
		return false, nil
	}
	var reasons []string
	target, _, _ := strings.Cut(mod.Target, ",")
	target = strings.TrimSpace(target)
	sm, smErr := strconv.Atoi(strings.TrimRight(strings.TrimPrefix(target, "sm_"), "abcdefghijklmnopqrstuvwxyz"))
	ver := strings.Split(mod.Version, ".")
	major, minor := 0, 0
	if len(ver) == 2 {
		major, _ = strconv.Atoi(ver[0])
		minor, _ = strconv.Atoi(ver[1])
	}
	if len(mod.TargetDeclarations) != 1 || !strings.HasPrefix(target, "sm_") || smErr != nil || sm < 100 || major < 8 || (major == 8 && minor < 6) {
		reasons = append(reasons, "clc_unsupported_target")
	} else if target != arch {
		reasons = append(reasons, "clc_ptx_target_mismatch")
	}
	return uses, append(reasons, checkCLCProtocol(k)...)
}

type clcRequest struct {
	barrier                         string
	waited, multicast, clusterScope bool
}

func checkCLCProtocol(k *ptx.Kernel) []string {
	var reasons []string
	var current *clcRequest
	expect := make(map[string]bool)
	guards := make(map[string]string)
	skipUntil := make(map[string]int)
	labels := make(map[string]int)
	for _, label := range k.Labels {
		labels[label.Name] = label.Instruction
	}
	checkWait := func() {
		if current == nil {
			return
		}
		if !current.waited {
			reasons = append(reasons, "clc_mbarrier_wait_missing")
		}
		if current.multicast && !current.clusterScope {
			reasons = append(reasons, "clc_multicast_scope")
		}
		current = nil
	}

	for index, i := range k.Instructions {
		op := i.Opcode
		args := ptx.SplitOperands(i.Operands)
		if len(args) == 0 {
			continue
		}
		switch {
		case strings.HasPrefix(op, "mbarrier.arrive.expect_tx.") || strings.HasPrefix(op, "mbarrier.expect_tx."):
			// The arrive form has a destination state operand before [bar].
			bar := 0
			if strings.HasPrefix(op, "mbarrier.arrive.") {
				bar = 1
			}
			if len(args) > bar && strings.HasPrefix(args[bar], "[") {
				expect[clcOperand(args[bar])] = true
			}
		case strings.HasPrefix(op, clcCancel):
			checkWait()
			clear(guards)
			clear(skipUntil)
			if !strings.Contains(op, ".mbarrier::complete_tx::bytes.") {
				continue
			}
			bar := ""
			if len(args) == 2 {
				bar = clcOperand(args[1])
			}
			if !expect[bar] {
				reasons = append(reasons, "clc_mbarrier_expect_missing")
			}
			delete(expect, bar)
			current = &clcRequest{barrier: bar, multicast: strings.Contains(op, ".multicast::cluster::all")}
		case strings.HasPrefix(op, "mbarrier.try_wait.") || strings.HasPrefix(op, "mbarrier.test_wait."):
			if current != nil && len(args) > 1 && current.barrier != "" && clcOperand(args[1]) == current.barrier {
				current.waited = true
				current.clusterScope = current.clusterScope || clcClusterScope(op)
			}
		case strings.HasPrefix(op, "fence.") || strings.HasPrefix(op, "barrier.cluster."):
			if current != nil {
				current.clusterScope = current.clusterScope || clcClusterScope(op)
			}
		case strings.HasPrefix(op, clcQuery):
			checkWait()
			if len(args) != 2 {
				reasons = append(reasons, "clc_invalid_query")
				continue
			}
			response := clcOperand(args[1])
			if strings.HasPrefix(op, clcQuery+"is_canceled.") && i.Predicate == "" {
				guards[response] = args[0]
				delete(skipUntil, response)
			}
			if strings.HasPrefix(op, clcQuery+"get_first_ctaid") {
				p := guards[response]
				if p == "" || (i.Predicate != "@"+p && index >= skipUntil[response]) {
					reasons = append(reasons, "clc_query_unguarded")
				}
			}
		case i.Mnemonic == "bra":
			for response, p := range guards {
				if i.Predicate == "@!"+p && labels[args[0]] > index {
					skipUntil[response] = labels[args[0]]
				}
			}
		default:
			// A result register reused by another instruction cannot qualify a query.
			for response, p := range guards {
				if args[0] == p || clcOperand(args[0]) == response {
					delete(guards, response)
					delete(skipUntil, response)
				}
			}
		}
	}
	checkWait()
	return reasons
}

func clcOperand(s string) string { return strings.Join(strings.Fields(s), "") }

func clcClusterScope(op string) bool {
	return strings.Contains(op, ".cluster.") || strings.HasSuffix(op, ".cluster")
}

func clcGridTooSmall(req GateRequest) bool {
	sms := req.DeviceSMCount
	if sms == 0 {
		if p, err := devicetable.LookupProfile(req.TargetArch); err == nil && p.SMs.Known() {
			sms = int(p.SMs.Value)
		}
	}
	if sms <= 0 {
		return false
	}
	var grid contract.Dim3
	if req.Launch != nil {
		grid = req.Launch.Grid
	} else if req.Contract != nil {
		grid = req.Contract.Grid.Max // reject only if every legal grid is too small
	}
	if !grid.IsPositive() {
		return false
	}
	remaining := uint64(sms)
	for _, dim := range [...]uint32{grid.X, grid.Y, grid.Z} {
		remaining /= uint64(dim)
	}
	return remaining != 0
}
