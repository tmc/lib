package advise

import (
	"fmt"
	"regexp"
	"slices"
	"sort"
	"strconv"
	"strings"

	"github.com/tmc/lib/nvidia/internal/capturefiles"
	"github.com/tmc/lib/nvidia/x/isa/sass"
	"github.com/tmc/lib/nvidia/x/obs/internal/obsprofcore"
)

var sassRegisterRE = regexp.MustCompile(`\bR[0-9]+\b`)

func auditUncoalescedMemory(cap *obsprofcore.Capture, report *Report, disasm *sass.Disassembly) {
	if cap == nil {
		return
	}

	// A source-fusion failure zeroes every instruction's SourceFile and
	// SourceLine, which are exactly the fields the findings below cite. Left
	// undeclared, each finding reads as a location the analysis could not
	// determine rather than one the capture refused to bind.
	code, fusion, _ := capturefiles.LoadCode(cap)
	if fusion != nil {
		report.SourceFusion = fusion.Error()
	}

	reportedLocations := make(map[string]bool)

	// 1. Correlate SASS metrics / PC sampling stalls
	if cap.Profile != nil && len(cap.Profile.Sample) > 0 {
		var stallIndices []int
		var memThrottleIndices []int
		// memThrottleNames records which sample types the ratio is actually
		// computed from, because the finding below has to cite them by name.
		// The disjunction is historical: only "stall_mem" exists in a profile
		// this tree produces, and a finding that named one of the other two
		// would cite a counter no capture contains.
		var memThrottleNames []string
		var scoreboardIndices []int
		var branchIndices []int
		var waitIndices []int
		// barrierIndices and membarIndices are the split stall types. A
		// profile with neither folds barriers and fences into stall_wait,
		// and a barrier is then inferred from the disassembly.
		var barrierIndices []int
		var membarIndices []int
		for i, st := range cap.Profile.SampleType {
			if strings.HasPrefix(st.Type, "stall_") {
				stallIndices = append(stallIndices, i)
			}
			tLower := strings.ToLower(st.Type)
			if tLower == "stall_memory_throttle" || tLower == "stall_mem_throttle" || tLower == "stall_mem" {
				memThrottleIndices = append(memThrottleIndices, i)
				memThrottleNames = append(memThrottleNames, st.Type)
			} else if tLower == "stall_scoreboard" {
				scoreboardIndices = append(scoreboardIndices, i)
			} else if tLower == "stall_branch" {
				branchIndices = append(branchIndices, i)
			} else if tLower == "stall_wait" {
				waitIndices = append(waitIndices, i)
			} else if tLower == "stall_barrier" || tLower == "stall_sync" {
				barrierIndices = append(barrierIndices, i)
			} else if tLower == "stall_membar" {
				membarIndices = append(membarIndices, i)
			}
		}
		split := len(barrierIndices) > 0 || len(membarIndices) > 0
		memSource := strings.Join(memThrottleNames, "+")
		if memSource == "" {
			memSource = "sass.stall labels"
		}

		type pcStats struct {
			totalStalls      int64
			memStalls        int64
			scoreboardStalls int64
			branchStalls     int64
			waitStalls       int64
			barrierStalls    int64
			membarStalls     int64
			opcode           string
			file             string
			line             int
		}
		byKernelPC := make(map[string]map[uint64]*pcStats)

		for _, s := range cap.Profile.Sample {
			var totalStall, memStall, scoreboardStall, branchStall, waitStall, barrierStall, membarStall int64
			for _, idx := range stallIndices {
				totalStall += s.Value[idx]
			}
			for _, idx := range memThrottleIndices {
				memStall += s.Value[idx]
			}
			for _, idx := range scoreboardIndices {
				scoreboardStall += s.Value[idx]
			}
			for _, idx := range branchIndices {
				branchStall += s.Value[idx]
			}
			for _, idx := range waitIndices {
				waitStall += s.Value[idx]
			}
			for _, idx := range barrierIndices {
				barrierStall += s.Value[idx]
			}
			for _, idx := range membarIndices {
				membarStall += s.Value[idx]
			}

			if memStall == 0 && scoreboardStall == 0 && branchStall == 0 && waitStall == 0 && barrierStall == 0 && membarStall == 0 && s.Label != nil {
				stallReason := ""
				if len(s.Label["sass.stall"]) > 0 {
					stallReason = s.Label["sass.stall"][0]
				} else if len(s.Label["stall"]) > 0 {
					stallReason = s.Label["stall"][0]
				}
				rLower := strings.ToLower(stallReason)
				if strings.Contains(rLower, "memory_throttle") || strings.Contains(rLower, "mem_throttle") || strings.Contains(rLower, "stall_mem") {
					if len(s.Value) > 0 {
						memStall = s.Value[0]
					}
				} else if strings.Contains(rLower, "scoreboard") {
					if len(s.Value) > 0 {
						scoreboardStall = s.Value[0]
					}
				} else if strings.Contains(rLower, "branch") {
					if len(s.Value) > 0 {
						branchStall = s.Value[0]
					}
				} else if strings.Contains(rLower, "membar") {
					if len(s.Value) > 0 {
						membarStall = s.Value[0]
						split = true
					}
				} else if strings.Contains(rLower, "barrier") || strings.Contains(rLower, "sync") {
					if len(s.Value) > 0 {
						barrierStall = s.Value[0]
						split = true
					}
				} else if strings.Contains(rLower, "wait") {
					if len(s.Value) > 0 {
						waitStall = s.Value[0]
					}
				}
				if totalStall == 0 && (memStall > 0 || scoreboardStall > 0 || branchStall > 0 || waitStall > 0 || barrierStall > 0 || membarStall > 0) && len(s.Value) > 0 {
					totalStall = s.Value[0]
				}
			}

			if totalStall == 0 && memStall == 0 && scoreboardStall == 0 && branchStall == 0 && waitStall == 0 && barrierStall == 0 && membarStall == 0 {
				continue
			}

			var kName string
			var pc uint64
			var file string
			var line int
			if len(s.Location) > 0 {
				kName, pc = capturefiles.LocationPC(s.Location[0], s, code, disasm)
				if len(s.Location[0].Line) > 0 && s.Location[0].Line[0].Function != nil {
					file = s.Location[0].Line[0].Function.Filename
					line = int(s.Location[0].Line[0].Line)
				}
			}
			if kName == "" && s.Label != nil && len(s.Label["kernel"]) > 0 {
				kName = s.Label["kernel"][0]
			}
			if kName == "" && disasm != nil && len(disasm.Functions) == 1 {
				kName = disasm.Functions[0].Name
			}
			if kName == "" {
				continue
			}

			opcode := ""
			if s.Label != nil {
				if len(s.Label["sass.opcode"]) > 0 {
					opcode = s.Label["sass.opcode"][0]
				} else if len(s.Label["opcode"]) > 0 {
					opcode = s.Label["opcode"][0]
				}
			}

			if byKernelPC[kName] == nil {
				byKernelPC[kName] = make(map[uint64]*pcStats)
			}
			stat := byKernelPC[kName][pc]
			if stat == nil {
				stat = &pcStats{opcode: opcode, file: file, line: line}
				byKernelPC[kName][pc] = stat
			}
			stat.totalStalls += totalStall
			stat.memStalls += memStall
			stat.scoreboardStalls += scoreboardStall
			stat.branchStalls += branchStall
			stat.waitStalls += waitStall
			stat.barrierStalls += barrierStall
			stat.membarStalls += membarStall
			if stat.opcode == "" && opcode != "" {
				stat.opcode = opcode
			}
		}

		for kName, pcMap := range byKernelPC {
			var fn *sass.Function
			if disasm != nil {
				fn = disasm.Function(kName)
				if fn == nil && len(disasm.Functions) == 1 {
					fn = disasm.Functions[0]
				}
			}

			type stallCand struct {
				pc             uint64
				opcode         string
				file           string
				line           int
				branchPC       uint64
				branchOpcode   string
				branchFound    bool
				defPC          uint64
				usePC          uint64
				useOpcode      string
				defUseDistance int
				defRegister    string
				ratio          float64
				stalls         int64
				sev            Severity
			}
			var memCands []stallCand
			var sbCands []stallCand
			var brCands []stallCand
			var wtCands []stallCand
			var barCands []stallCand
			var fenceCands []stallCand

			// Volume gate. A kernel with too few stall samples is not
			// read at all, and a PC must hold minPCStallSamples of the
			// stall it is cited for: a 35% share of 20 samples is noise.
			var kernelStalls int64
			for _, stat := range pcMap {
				kernelStalls += stat.totalStalls
			}
			if kernelStalls < minKernelStallSamples {
				continue
			}

			for pc, stat := range pcMap {
				if stat.totalStalls <= 0 {
					continue
				}

				opcode := stat.opcode
				file := stat.file
				line := stat.line
				if fn != nil {
					for _, in := range fn.Instructions {
						if in.Address == pc {
							opcode = in.Opcode
							if in.SourceFile != "" {
								file = in.SourceFile
								line = in.SourceLine
							}
							break
						}
					}
				}

				// Memory stalls
				if stat.memStalls >= minPCStallSamples {
					ratio := float64(stat.memStalls) / float64(stat.totalStalls)
					if ratio > 0.35 {
						load, ok := producerLoad(fn, pc)
						if fn == nil && strings.Contains(strings.ToUpper(opcode), "LDG") {
							// No disassembly to walk: only a sample
							// labelled as the load itself names one.
							load, ok = sass.Instruction{Address: pc, Opcode: opcode, SourceFile: file, SourceLine: line}, true
						}
						if ok {
							sev := SeverityCost
							if ratio >= 0.50 {
								sev = SeverityReadFirst
							}
							c := stallCand{
								pc: load.Address, opcode: load.Opcode, file: file, line: line,
								usePC: pc, useOpcode: opcode, ratio: ratio, stalls: stat.memStalls, sev: sev,
							}
							if load.SourceFile != "" {
								c.file, c.line = load.SourceFile, load.SourceLine
							}
							memCands = append(memCands, c)
						}
					}
				}

				// Scoreboard dependency stalls
				if stat.scoreboardStalls > 0 {
					sbRatio := float64(stat.scoreboardStalls) / float64(stat.totalStalls)
					if sbRatio >= 0.25 && stat.scoreboardStalls >= 50 {
						sev := SeverityCost
						if sbRatio >= 0.50 {
							sev = SeverityReadFirst
						}
						defPC, usePC, distance, register := nearestLoadUse(fn, pc)
						sbCands = append(sbCands, stallCand{
							pc: pc, opcode: opcode, file: file, line: line,
							defPC: defPC, usePC: usePC, defUseDistance: distance, defRegister: register,
							ratio: sbRatio, stalls: stat.scoreboardStalls, sev: sev,
						})
					}
				}

				// Branch divergence stalls
				if stat.branchStalls > 0 {
					brRatio := float64(stat.branchStalls) / float64(stat.totalStalls)
					if brRatio >= 0.20 && stat.branchStalls >= 50 {
						sev := SeverityCost
						if brRatio >= 0.50 {
							sev = SeverityReadFirst
						}
						branchPC, branchOpcode := precedingControlFlowBranch(fn, pc)
						brCands = append(brCands, stallCand{
							pc: pc, opcode: opcode, file: file, line: line,
							branchPC: branchPC, branchOpcode: branchOpcode,
							branchFound: branchOpcode != "",
							ratio:       brRatio, stalls: stat.branchStalls, sev: sev,
						})
					}
				}

				// Wait stalls: fixed-latency dependencies, and in a profile
				// without the split types barriers and fences too. The PC
				// must also hold minWaitKernelShare of the kernel's stalls:
				// a pipe-latency wait on an instruction the kernel barely
				// samples (an EXIT, a prologue IADD3) costs it nothing.
				if stat.waitStalls >= minPCStallSamples && !isExit(opcode) &&
					float64(stat.waitStalls) >= minWaitKernelShare*float64(kernelStalls) {
					wtRatio := float64(stat.waitStalls) / float64(stat.totalStalls)
					if wtRatio >= 0.35 {
						wtCands = append(wtCands, stallCand{
							pc: pc, opcode: opcode, file: file, line: line,
							ratio: wtRatio, stalls: stat.waitStalls, sev: SeverityCost,
						})
					}
				}

				// Barrier and fence stalls, from the split stall types.
				if stat.barrierStalls >= minPCStallSamples {
					if r := float64(stat.barrierStalls) / float64(stat.totalStalls); r >= 0.35 {
						barCands = append(barCands, stallCand{
							pc: pc, opcode: opcode, file: file, line: line,
							ratio: r, stalls: stat.barrierStalls, sev: SeverityCost,
						})
					}
				}
				if stat.membarStalls >= minPCStallSamples {
					if r := float64(stat.membarStalls) / float64(stat.totalStalls); r >= 0.35 {
						fenceCands = append(fenceCands, stallCand{
							pc: pc, opcode: opcode, file: file, line: line,
							ratio: r, stalls: stat.membarStalls, sev: SeverityCost,
						})
					}
				}
			}

			// Report Memory Stalls (capped to 3 individual locations + 1 summary)
			// One load waited on by several instructions is one finding,
			// cited at its hottest consumer, which is the first seen once
			// the consumers are in stall order.
			sort.Slice(memCands, func(i, j int) bool {
				a, b := memCands[i], memCands[j]
				if a.stalls != b.stalls {
					return a.stalls > b.stalls
				}
				return a.usePC < b.usePC
			})
			byLoad := make(map[uint64]int)
			var merged []stallCand
			for _, c := range memCands {
				i, ok := byLoad[c.pc]
				if !ok {
					byLoad[c.pc] = len(merged)
					merged = append(merged, c)
					continue
				}
				a := &merged[i]
				a.stalls += c.stalls
				if c.ratio > a.ratio {
					a.ratio, a.sev = c.ratio, c.sev
				}
			}
			memCands = merged
			sort.Slice(memCands, func(i, j int) bool {
				a, b := memCands[i], memCands[j]
				if a.stalls != b.stalls {
					return a.stalls > b.stalls
				}
				return a.pc < b.pc
			})
			limit := len(memCands)
			if limit > 3 {
				// Many adjacent PCs in an unrolled loop are one diagnosis, not
				// separate optimization opportunities. Keep the detailed rows only
				// when the sample set is small enough to remain interpretable.
				limit = 0
			}
			for _, c := range memCands[:limit] {
				recommendation := "Check whether adjacent lane IDs access contiguous bytes within a single 128B cache line; if they already do, the stall is memory latency or bandwidth rather than transaction count, and the fix is reuse or a wider access, not realignment."
				nextMeasurement := "l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum or gld_transactions"
				if reduction, ok := reductionLayoutAdvice(kName, fn); ok {
					recommendation = reduction
					nextMeasurement = "measure sectors per request and compare a transposed/SoA tile against shared-memory or Tensor Core MMA staging"
				}
				waiter := ""
				if c.usePC != c.pc {
					waiter = fmt.Sprintf(", waited on by %s at PC 0x%04x", instructionName(c.useOpcode), c.usePC)
				}
				locKey := fmt.Sprintf("%s:0x%x", kName, c.pc)
				reportedLocations[locKey] = true
				report.Items = append(report.Items, Item{
					Rule:          "stall-mem",
					Severity:      c.sev,
					Category:      CategoryMemory,
					EvidenceLevel: EvidenceSuspected,
					Location: Location{
						Kernel: kName,
						PC:     c.pc,
						File:   c.file,
						Line:   c.line,
					},
					Finding:                  fmt.Sprintf("Memory stalls dominate this load: %s is %.1f%% of stalls (over 35%%) on %s at PC 0x%04x%s in kernel %q", memSource, c.ratio*100, instructionName(c.opcode), c.pc, waiter, kName),
					ActionableRecommendation: recommendation,
					NextMeasurement:          nextMeasurement,
				})
			}
			if len(memCands) > 3 {
				var remainingStalls int64
				var maxRatio float64
				var minPC, maxPC uint64
				for i, c := range memCands {
					remainingStalls += c.stalls
					if c.ratio > maxRatio {
						maxRatio = c.ratio
					}
					if i == 0 || c.pc < minPC {
						minPC = c.pc
					}
					if c.pc > maxPC {
						maxPC = c.pc
					}
				}
				report.Items = append(report.Items, Item{
					Rule:          "stall-mem-region",
					Severity:      SeverityCost,
					Category:      CategoryMemory,
					EvidenceLevel: EvidenceSuspected,
					Location: Location{
						Kernel: kName,
					},
					Finding:                  fmt.Sprintf("Loop/control-flow region PC 0x%04x-0x%04x: %d load instructions share memory stalls in kernel %q (up to %.1f%% of stalls, %d total stall cycles)", minPC, maxPC, len(memCands), kName, maxRatio*100, remainingStalls),
					ActionableRecommendation: memoryRegionRecommendation(kName, fn),
					NextMeasurement:          "l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum or gld_transactions",
				})
			}

			// Report Scoreboard Dependency Stalls (capped to 3)
			sort.Slice(sbCands, func(i, j int) bool {
				a, b := sbCands[i], sbCands[j]
				if a.stalls != b.stalls {
					return a.stalls > b.stalls
				}
				return a.pc < b.pc
			})
			sbLimit := len(sbCands)
			if sbLimit > 3 {
				sbLimit = 0
			}
			for _, c := range sbCands[:sbLimit] {
				distance := ""
				if c.defUseDistance > 0 {
					distance = fmt.Sprintf("; %s loaded at PC 0x%04x is first consumed at PC 0x%04x (%d instructions later)", c.defRegister, c.defPC, c.usePC, c.defUseDistance)
				}
				report.Items = append(report.Items, Item{
					Rule:          "stall-scoreboard",
					Severity:      c.sev,
					Category:      CategoryMemoryCompute,
					EvidenceLevel: EvidenceSuspected,
					Location: Location{
						Kernel: kName,
						PC:     c.pc,
						File:   c.file,
						Line:   c.line,
					},
					Finding:                  fmt.Sprintf("Register scoreboard latency stall: stall_scoreboard is %.1f%% of stalls on %s at PC 0x%04x in kernel %q (%d stall cycles)%s", c.ratio*100, instructionName(c.opcode), c.pc, kName, c.stalls, distance),
					ActionableRecommendation: "Instruction is stalled waiting for register data from a pending memory load or high-latency operation. Use the measured def-use distance to increase instruction-level parallelism (ILP), hoist memory loads further ahead of first use, or use double buffering / software pipelining. Treat the distance as a diagnostic, not a universal architecture threshold.",
					NextMeasurement:          "stall_scoreboard sample reduction or A/B wall-clock timing",
				})
			}
			if len(sbCands) > 3 {
				var total int64
				var minPC, maxPC uint64
				var maxRatio float64
				for i, c := range sbCands {
					total += c.stalls
					if i == 0 || c.pc < minPC {
						minPC = c.pc
					}
					if c.pc > maxPC {
						maxPC = c.pc
					}
					if c.ratio > maxRatio {
						maxRatio = c.ratio
					}
				}
				report.Items = append(report.Items, Item{
					Rule:                     "stall-scoreboard-region",
					Severity:                 SeverityCost,
					Category:                 CategoryMemoryCompute,
					EvidenceLevel:            EvidenceSuspected,
					Location:                 Location{Kernel: kName, PC: minPC},
					Finding:                  fmt.Sprintf("Loop/control-flow region PC 0x%04x-0x%04x: %d instructions share register scoreboard stalls in kernel %q (up to %.1f%% of stalls, %d total stall cycles)", minPC, maxPC, len(sbCands), kName, maxRatio*100, total),
					ActionableRecommendation: "Treat these repeated PCs as one dependency pattern: increase the distance between independent loads and uses, double-buffer the tile, or software-pipeline the loop before optimizing individual instructions.",
					NextMeasurement:          "compare grouped stall cycles and def-use distances before and after loop pipelining",
				})
			}

			// Report Branch Divergence Stalls (capped to 3)
			sort.Slice(brCands, func(i, j int) bool {
				a, b := brCands[i], brCands[j]
				if a.stalls != b.stalls {
					return a.stalls > b.stalls
				}
				return a.pc < b.pc
			})
			brLimit := len(brCands)
			if brLimit > 3 {
				brLimit = 0
			}
			for _, c := range brCands[:brLimit] {
				locationPC := c.pc
				attribution := fmt.Sprintf("sampled at %s", instructionName(c.opcode))
				if c.branchFound {
					locationPC = c.branchPC
					attribution = fmt.Sprintf("created by preceding %s at PC 0x%04x; sampled at %s at PC 0x%04x, which is awaiting warp reconvergence", instructionName(c.branchOpcode), c.branchPC, instructionName(c.opcode), c.pc)
				}
				report.Items = append(report.Items, Item{
					Rule:          "stall-branch",
					Severity:      c.sev,
					Category:      CategoryArchitectureCompute,
					EvidenceLevel: EvidenceSuspected,
					Location: Location{
						Kernel: kName,
						PC:     locationPC,
						File:   c.file,
						Line:   c.line,
					},
					Finding:                  fmt.Sprintf("Warp branch divergence: stall_branch is %.1f%% of stalls in kernel %q (%d stall cycles), %s", c.ratio*100, kName, c.stalls, attribution),
					ActionableRecommendation: "Warp execution path divergence is attributed to the control-flow branch, not the sampled successor instruction. Replace the branch with branchless predicated selects (e.g. SELP / fmaxf) only when the condition is semantically safe, or make the branch condition uniform across each warp.",
					NextMeasurement:          "sm__branch_targets_threads_divergent.sum or A/B wall-clock timing",
				})
			}
			if len(brCands) > 3 {
				var total int64
				var minPC, maxPC uint64
				var maxRatio float64
				for i, c := range brCands {
					total += c.stalls
					if i == 0 || c.pc < minPC {
						minPC = c.pc
					}
					if c.pc > maxPC {
						maxPC = c.pc
					}
					if c.ratio > maxRatio {
						maxRatio = c.ratio
					}
				}
				report.Items = append(report.Items, Item{
					Rule:                     "stall-branch-region",
					Severity:                 SeverityCost,
					Category:                 CategoryArchitectureCompute,
					EvidenceLevel:            EvidenceSuspected,
					Location:                 Location{Kernel: kName, PC: minPC},
					Finding:                  fmt.Sprintf("Loop/control-flow region PC 0x%04x-0x%04x: %d sampled successor instructions share reconvergence stalls in kernel %q (up to %.1f%% of stalls, %d total stall cycles)", minPC, maxPC, len(brCands), kName, maxRatio*100, total),
					ActionableRecommendation: "Treat these repeated successor samples as one control-flow diagnosis: inspect the corresponding branch targets for warp divergence, make predicates uniform where possible, or use branchless selects only when semantically safe.",
					NextMeasurement:          "sm__branch_targets_threads_divergent.sum and a control-flow A/B wall-clock comparison",
				})
			}

			// Report wait stalls (capped to 3)
			sort.Slice(wtCands, func(i, j int) bool {
				a, b := wtCands[i], wtCands[j]
				if a.stalls != b.stalls {
					return a.stalls > b.stalls
				}
				return a.pc < b.pc
			})
			wtLimit := len(wtCands)
			if wtLimit > 3 {
				wtLimit = 3
			}
			for _, c := range wtCands[:wtLimit] {
				// In a profile without the split types, stall_wait folds the
				// PC-sampling reasons wait, barrier, sync and membar into one
				// count, and its dominant member is
				// wait: a fixed-latency dependency the compiler resolves with
				// stall cycles. A barrier is claimed only where the sampled
				// instruction is one, or is the one issued after it. On a
				// barrier-free FMA chain and on a tuned cuBLASLt GEMM the old
				// wording sent the reader to remove barriers that did not exist.
				rule := "stall-fixed-latency"
				finding := fmt.Sprintf("Fixed-latency dependency stall: stall_wait is %.1f%% of stalls on %s at PC 0x%04x in kernel %q (%d stall cycles), with no barrier at or just before this instruction", c.ratio*100, instructionName(c.opcode), c.pc, kName, c.stalls)
				rec := "The warps are waiting on the result of a fixed-latency instruction (an FFMA, HMMA or other math-pipe dependency), not at a barrier. Shorten the serial dependency: interleave independent accumulation chains, unroll so independent instructions fill the latency, or reorder. In a tuned math-bound kernel this can be the pipe latency itself and not recoverable."
				next := "A/B stall_wait share and wall-clock timing with more independent chains in flight"
				switch {
				case split:
					// stall_wait holds no barrier or fence here; they are
					// reported from their own types below.
					finding = fmt.Sprintf("Fixed-latency dependency stall: stall_wait is %.1f%% of stalls on %s at PC 0x%04x in kernel %q (%d stall cycles); barriers and fences are counted apart", c.ratio*100, instructionName(c.opcode), c.pc, kName, c.stalls)
				case afterBarrier(fn, c.pc, c.opcode):
					rule = "stall-wait"
					finding = fmt.Sprintf("Barrier synchronization latency: stall_wait is %.1f%% of stalls on %s at PC 0x%04x in kernel %q (%d stall cycles)", c.ratio*100, instructionName(c.opcode), c.pc, kName, c.stalls)
					rec = "Threads are stalled waiting at a block barrier (__syncthreads / BAR.SYNC). Check for workload imbalance across warps before the barrier, or reduce barrier synchronization frequency."
					next = "A/B wall-clock timing with reduced barrier synchronization"
				case fn == nil:
					finding = fmt.Sprintf("Fixed-latency dependency stall: stall_wait is %.1f%% of stalls on %s at PC 0x%04x in kernel %q (%d stall cycles); without disassembly a barrier at this instruction cannot be ruled out", c.ratio*100, instructionName(c.opcode), c.pc, kName, c.stalls)
					rec = "stall_wait is usually a wait on a fixed-latency result (an FFMA, HMMA or other math-pipe dependency) rather than a barrier, but this capture cannot show which. Find the sampled instruction first: at a BAR, look for imbalance across warps before it; elsewhere, shorten the serial dependency by interleaving independent chains or unrolling."
					next = "Disassemble the kernel to check for BAR at the sampled PC, then " + next
				}
				report.Items = append(report.Items, Item{
					Rule:          rule,
					Severity:      c.sev,
					Category:      CategoryArchitectureDispatch,
					EvidenceLevel: EvidenceSuspected,
					Location: Location{
						Kernel: kName,
						PC:     c.pc,
						File:   c.file,
						Line:   c.line,
					},
					Finding:                  finding,
					ActionableRecommendation: rec,
					NextMeasurement:          next,
				})
			}

			// Barrier and fence stalls, counted by the split stall types,
			// need no disassembly to name: the counter says what the warps
			// waited on.
			for _, g := range []struct {
				cands     []stallCand
				fence     bool
				counter   string
				finding   string
				rec, next string
			}{
				{barCands, false, "stall_barrier+stall_sync", "Barrier synchronization latency",
					"Threads are stalled waiting at a barrier or synchronization primitive (__syncthreads / BAR.SYNC, __syncwarp). Check for workload imbalance across warps before the barrier, or reduce barrier synchronization frequency.",
					"A/B wall-clock timing with reduced barrier synchronization"},
				{fenceCands, true, "stall_membar", "Memory fence latency",
					"Threads are stalled at a memory fence (MEMBAR, __threadfence) waiting for their prior memory operations to become visible. Narrow the fence scope (block or cluster instead of GPU or system), fence once per batch of writes instead of per write, or use release/acquire operations on the flag instead of a full fence.",
					"A/B stall_membar share and wall-clock timing with a narrower or less frequent fence"},
			} {
				sort.Slice(g.cands, func(i, j int) bool {
					a, b := g.cands[i], g.cands[j]
					if a.stalls != b.stalls {
						return a.stalls > b.stalls
					}
					return a.pc < b.pc
				})
				syncRule := "stall-wait"
				if g.fence {
					syncRule = "stall-membar"
				}
				for _, c := range g.cands[:min(len(g.cands), 3)] {
					report.Items = append(report.Items, Item{
						Rule:                     syncRule,
						Severity:                 c.sev,
						Category:                 CategoryArchitectureDispatch,
						EvidenceLevel:            EvidenceObserved,
						Location:                 Location{Kernel: kName, PC: c.pc, File: c.file, Line: c.line},
						Finding:                  fmt.Sprintf("%s: %s is %.1f%% of stalls on %s at PC 0x%04x in kernel %q (%d stall cycles)", g.finding, g.counter, c.ratio*100, instructionName(c.opcode), c.pc, kName, c.stalls),
						ActionableRecommendation: g.rec,
						NextMeasurement:          g.next,
					})
				}
			}
		}
	}

	// 2. Address arithmetic exhibiting non-contiguous strides
	remarks, _, _ := capturefiles.Remarks(cap)
	for _, rmk := range remarks {
		rLower := strings.ToLower(rmk.Reason)
		remLower := strings.ToLower(rmk.Remark)
		nameLower := strings.ToLower(rmk.Name)
		if (strings.Contains(rLower, "non-contiguous") || strings.Contains(rLower, "stride") ||
			strings.Contains(remLower, "uncoalesced") || strings.Contains(nameLower, "uncoalesced")) &&
			!rmk.IsTMAFailure() {
			locKey := fmt.Sprintf("%s:%s:%d", rmk.Function, rmk.File, rmk.Line)
			if !reportedLocations[locKey] {
				reportedLocations[locKey] = true
				finding := "Threads within the warp generate strided or disparate 128-byte cache line requests, generating up to 32 cache transactions per instruction"
				if rmk.Reason != "" {
					finding += fmt.Sprintf(" (reason: %s)", rmk.Reason)
				}
				report.Items = append(report.Items, Item{
					Rule:          "uncoalesced-remark",
					Severity:      SeverityCost,
					Category:      CategoryMemory,
					EvidenceLevel: EvidenceSuspected,
					Location: Location{
						Kernel: rmk.Function,
						File:   rmk.File,
						Line:   rmk.Line,
					},
					Finding:                  finding,
					ActionableRecommendation: "Align and coalesce thread access so adjacent lane IDs access contiguous bytes within a single 128B cache line.",
					NextMeasurement:          "l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum or gld_transactions",
				})
			}
		}
	}

	if cap.Profile != nil {
		for _, s := range cap.Profile.Sample {
			kName := extractKernelNameFromSample(s)
			isUncoalesced := false
			strideVal := ""
			if s.Label != nil {
				if len(s.Label["uncoalesced"]) > 0 && s.Label["uncoalesced"][0] == "true" {
					isUncoalesced = true
				}
				if len(s.Label["stride"]) > 0 {
					strideVal = s.Label["stride"][0]
					if strideVal != "1" && strideVal != "" {
						isUncoalesced = true
					}
				}
			}
			if isUncoalesced && kName != "" {
				locKey := fmt.Sprintf("%s:uncoalesced", kName)
				if !reportedLocations[locKey] {
					reportedLocations[locKey] = true
					finding := fmt.Sprintf("Threads within the warp generate strided or disparate 128-byte cache line requests, generating up to 32 cache transactions per instruction (address arithmetic exhibits non-contiguous stride in kernel %q)", kName)
					if strideVal != "" {
						finding = fmt.Sprintf("Threads within the warp generate strided or disparate 128-byte cache line requests, generating up to 32 cache transactions per instruction (stride %s in kernel %q)", strideVal, kName)
					}
					report.Items = append(report.Items, Item{
						Rule:          "uncoalesced-label",
						Severity:      SeverityCost,
						Category:      CategoryMemory,
						EvidenceLevel: EvidenceSuspected,
						Location: Location{
							Kernel: kName,
						},
						Finding:                  finding,
						ActionableRecommendation: "Align and coalesce thread access so adjacent lane IDs access contiguous bytes within a single 128B cache line.",
						NextMeasurement:          "l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum or gld_transactions",
					})
				}
			}
		}
	}
}

// precedingControlFlowBranch identifies the static branch that most likely
// created a sampled reconvergence stall. PC sampling reports the instruction
// being issued while the warp waits; that instruction is commonly the branch
// successor, not the branch itself. Keep the correlation conservative: only a
// nearby branch in the same function is used, otherwise the sample remains
// un-attributed rather than inventing a control-flow cause.
func precedingControlFlowBranch(fn *sass.Function, pc uint64) (uint64, string) {
	if fn == nil {
		return 0, ""
	}
	var best sass.Instruction
	found := false
	for _, inst := range fn.Instructions {
		if inst.Address >= pc {
			break
		}
		base := strings.ToUpper(sass.BaseOpcode(inst.Opcode))
		if base == "BRA" || base == "BRX" || base == "CBRA" || base == "WARPSYNC" {
			best = inst
			found = true
		}
	}
	if !found || pc-best.Address > 0x200 {
		return 0, ""
	}
	return best.Address, best.Opcode
}

// afterBarrier reports whether a wait stall at pc is a barrier wait: the
// sampled instruction is a BAR, or is the instruction issued right after one,
// since a warp held at a barrier may be sampled on either. Without disassembly
// only an opcode label can say so.
// Volume gates for the per-PC stall rules. A share of a handful of samples
// is noise: on the G2 corpus stall-fixed-latency fired on 179 of 183
// captures, null controls included, citing low-sample pipe-latency
// instructions such as IADD3 and EXIT.
const (
	// minKernelStallSamples is the fewest stall samples a kernel must
	// hold for any per-PC stall rule to read it.
	minKernelStallSamples = 200
	// minPCStallSamples is the fewest samples of the stall a rule cites
	// that the PC must hold.
	minPCStallSamples = 50
	// minWaitKernelShare is the least share of the kernel's stalls a PC's
	// stall_wait must be for stall-fixed-latency to cite it.
	minWaitKernelShare = 0.05
)

// isExit reports whether opcode is EXIT, whose stall_wait is the warp's own
// retirement and no dependency a change could shorten.
func isExit(opcode string) bool {
	op, _, _ := strings.Cut(strings.ToUpper(strings.TrimSpace(opcode)), ".")
	return op == "EXIT"
}

func afterBarrier(fn *sass.Function, pc uint64, opcode string) bool {
	isBAR := func(op string) bool { return strings.ToUpper(sass.BaseOpcode(op)) == "BAR" }
	if fn == nil {
		return isBAR(opcode)
	}
	for i, in := range fn.Instructions {
		if in.Address == pc {
			return isBAR(in.Opcode) || i > 0 && isBAR(fn.Instructions[i-1].Opcode)
		}
	}
	return false
}

// producerLoad returns the global load the instruction at pc is waiting on.
//
// A stall_mem sample is mostly long scoreboard, and that stall lands on the
// consumer: LDG issues asynchronously, and the first instruction to read its
// destination is the one that waits. Only a throttled load is sampled on
// itself. So the instruction at pc is its own producer when it is a load, and
// otherwise the producer is found by walking back from pc through the
// registers it names until a load defines one of them; an unpredicated
// instruction that redefines a register first takes that register out of the
// walk. A load later in a loop body than its consumer is not followed, so a
// loop-carried producer is missed rather than invented.
func producerLoad(fn *sass.Function, pc uint64) (sass.Instruction, bool) {
	if fn == nil {
		return sass.Instruction{}, false
	}
	at := slices.IndexFunc(fn.Instructions, func(in sass.Instruction) bool { return in.Address == pc })
	if at < 0 {
		return sass.Instruction{}, false
	}
	if isGlobalLoad(fn.Instructions[at].Opcode) {
		return fn.Instructions[at], true
	}
	waiting := make(map[string]bool)
	for _, r := range sassRegisterRE.FindAllString(fn.Instructions[at].Operands, -1) {
		waiting[r] = true
	}
	for i := at - 1; i >= 0 && len(waiting) > 0; i-- {
		in := fn.Instructions[i]
		if isGlobalLoad(in.Opcode) {
			for _, r := range loadDestinations(in) {
				if waiting[r] {
					return in, true
				}
			}
			continue
		}
		defs, _, ok := sass.DefsUses(in)
		if !ok || in.Predicate != "" {
			continue
		}
		for _, r := range defs {
			delete(waiting, r.String())
		}
	}
	return sass.Instruction{}, false
}

func isGlobalLoad(opcode string) bool {
	base := strings.ToUpper(sass.BaseOpcode(opcode))
	return base == "LDG" || base == "LD"
}

// loadDestinations returns the registers a load writes: its first register
// operand, and the ones after it for a 64- or 128-bit load.
func loadDestinations(in sass.Instruction) []string {
	regs := sassRegisterRE.FindAllString(in.Operands, -1)
	if len(regs) == 0 {
		return nil
	}
	n := 1
	switch {
	case strings.Contains(in.Opcode, ".128"):
		n = 4
	case strings.Contains(in.Opcode, ".64"):
		n = 2
	}
	first, err := strconv.Atoi(strings.TrimPrefix(regs[0], "R"))
	if err != nil {
		return regs[:1]
	}
	out := make([]string, n)
	for i := range out {
		out[i] = "R" + strconv.Itoa(first+i)
	}
	return out
}

// nearestLoadUse reports the nearest global load before the sampled PC that
// defines a register consumed by the instruction at pc, together with the
// instruction distance between that load and pc.
//
// It requires pc to match an instruction in fn.Instructions so that a PC in a
// different address space (for example, an image-absolute address against
// kernel-relative disassembly) returns zero rather than fabricating a def-use
// pair from an unrelated load. Walking backward from pc (mirroring
// producerLoad) attributes the stall to a load whose destination it consumes
// rather than the first load in the function.
func nearestLoadUse(fn *sass.Function, pc uint64) (defPC, usePC uint64, distance int, register string) {
	if fn == nil {
		return 0, 0, 0, ""
	}
	at := slices.IndexFunc(fn.Instructions, func(in sass.Instruction) bool { return in.Address == pc })
	if at <= 0 {
		return 0, 0, 0, ""
	}
	waiting := make(map[string]bool)
	if _, uses, ok := sass.DefsUses(fn.Instructions[at]); ok && len(uses) > 0 {
		for _, r := range uses {
			waiting[r.String()] = true
		}
	} else {
		for _, r := range sassRegisterRE.FindAllString(fn.Instructions[at].Operands, -1) {
			waiting[r] = true
		}
	}
	for i := at - 1; i >= 0 && len(waiting) > 0; i-- {
		in := fn.Instructions[i]
		if isGlobalLoad(in.Opcode) {
			for _, r := range loadDestinations(in) {
				if waiting[r] {
					return in.Address, fn.Instructions[at].Address, at - i, r
				}
			}
			continue
		}
		defs, _, ok := sass.DefsUses(in)
		if !ok || in.Predicate != "" {
			continue
		}
		for _, r := range defs {
			delete(waiting, r.String())
		}
	}
	return 0, 0, 0, ""
}

func reductionLayoutAdvice(kernel string, fn *sass.Function) (string, bool) {
	name := strings.ToLower(kernel)
	if !strings.Contains(name, "gather") && !strings.Contains(name, "reduce") && !strings.Contains(name, "dot") {
		return "", false
	}
	if fn == nil {
		return "", false
	}
	loads, reductions := 0, 0
	for _, inst := range fn.Instructions {
		base := strings.ToUpper(sass.BaseOpcode(inst.Opcode))
		if base == "LDG" || base == "LD" {
			loads++
		}
		if base == "FADD" || base == "FFMA" || base == "FMUL" || base == "IADD3" {
			reductions++
		}
	}
	if loads < 2 || reductions < 2 {
		return "", false
	}
	return "This looks like an inner-product reduction with strided expert/channel loads, not proof of a coalescing bug. Compare transposed or SoA-repacked weights, direct-to-register tile layouts, shared-memory double buffering, and Tensor Core MMA before recommending lane realignment.", true
}

func memoryRegionRecommendation(kernel string, fn *sass.Function) string {
	if advice, ok := reductionLayoutAdvice(kernel, fn); ok {
		return advice
	}
	return "If memory access is contiguous and aligned, vectorize memory loads to 128-bit (uint4/v4), unroll loops, and pipeline global memory loads across iterations to overlap transfer latency."
}

// instructionName renders the SASS opcode a finding is about. A capture with
// no disassembly and no sass.opcode label cannot name the instruction at all;
// the name is then absent, not empty, and must read as such. Rendering the
// empty string turned "on LDG at PC" into "on  at PC" and quietly demoted a
// Critical finding into one nobody could act on.
func instructionName(opcode string) string {
	if strings.TrimSpace(opcode) == "" {
		return "an unnamed instruction"
	}
	return opcode
}
