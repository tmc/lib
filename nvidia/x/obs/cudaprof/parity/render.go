package parity

import (
	"fmt"
	"strings"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof/diff"
)

// MaxAgentLines is the hard line cap for --format=agent output.
const MaxAgentLines = 60

// RenderOptions configures RenderAgent.
type RenderOptions struct {
	MaxLines          int    // 0 defaults to MaxAgentLines (60)
	NextCmd           string // concrete command with real paths; never invent .pprof names
	AllowParallelSafe bool   // when false (default), [2]/[3] are labeled QUEUE
}

// ExitCode returns the deterministic 4-code exit status (0, 1, 2, or 4) for d.
func ExitCode(d *diff.Diff) int {
	if d == nil {
		return diff.ExitError
	}
	if d.ExitCode != diff.ExitOK {
		return d.ExitCode
	}
	if d.GitDirty || len(d.OverrideFlags) > 0 {
		return diff.ExitBlocked
	}
	return diff.ExitOK
}

// RenderFactTable renders Arm 1: raw diff.Diff fact table without ergonomics fixes.
func RenderFactTable(d *diff.Diff) string {
	if d == nil {
		return "diff: nil\n"
	}
	var b strings.Builder
	fmt.Fprintf(&b, "mode=%s exit=%d blocked_by=%s git_sha=%s git_dirty=%v overrides=%v\n", d.Mode, d.ExitCode, d.BlockedBy, d.GitSHA, d.GitDirty, d.OverrideFlags)
	for _, g := range d.Gates {
		fmt.Fprintf(&b, "gate %s status=%s value_status=%s reason=%s detail=%s\n", g.Name, g.Status, g.ValueStatus, g.Reason, g.Detail)
	}
	for _, p := range d.Phases {
		fmt.Fprintf(&b, "phase %s cand=%.2fms delta=%.2fms (busy=%.2f idle=%.2f memcpy=%.2f launch=%.2f) launches=%d(%+d)\n", p.Phase, p.CandWallMS, p.DeltaWallMS, p.DeltaBusyMS, p.DeltaIdleMS, p.DeltaMemcpyMS, p.DeltaLaunchTaxMS, p.CandLaunches, p.DeltaLaunches)
	}
	for _, op := range d.Ops {
		fmt.Fprintf(&b, "op [%s] %s kernel=%s cand=%.2fms delta=%.2fms source=%s\n", op.MatchTier, op.Key, op.CandKernel, op.CandWallMS, op.DeltaWallMS, op.Source)
	}
	fmt.Fprintf(&b, "memory min_avail=%s(%.2fGiB) rss_delta=%s(%.2fGiB) maj_flt=%s(%d)\n", d.Memory.MinMemAvailStatus, d.Memory.MinMemAvailGiB, d.Memory.RssFileStatus, d.Memory.RssFileDeltaGiB, d.Memory.MajFltStatus, d.Memory.MajFlt)
	for i, cf := range d.Counterfactuals {
		fmt.Fprintf(&b, "[%d] %s: %s (ceiling=%.2fms) source=%s verify=%s\n", i+1, cf.Kind, cf.Summary, cf.CeilingMS, cf.Source, cf.VerifyAction)
	}
	return b.String()
}

// RenderAgent renders Arm 2: a <=60-line ergonomics-hardened report over diff.Diff.
func RenderAgent(d *diff.Diff, opts RenderOptions) string {
	if d == nil {
		return "CUDAPROF AGENT DIFF | exit=1 (ERROR)\n[1] ACTION: diff is nil; re-run parity.RecordAndDiff\n"
	}
	maxLines := opts.MaxLines
	if maxLines <= 0 || maxLines > MaxAgentLines {
		maxLines = MaxAgentLines
	}
	code := ExitCode(d)
	labels := map[int]string{diff.ExitOK: "OK", diff.ExitUsage: "USAGE", diff.ExitBlocked: "BLOCKED"}
	must := []string{fmt.Sprintf("CUDAPROF AGENT DIFF | mode=%s | exit=%d (%s) | git=%s", d.Mode, code, orDefault(labels[code], "ERROR"), orDefault(d.GitSHA, "unknown"))}
	if d.GitDirty {
		must = append(must, "REJECTED [GIT_DIRTY=true]: dirty working tree invalidates parity sign-off; commit or stash first")
	}
	if len(d.OverrideFlags) > 0 {
		must = append(must, "REJECTED [OVERRIDE_FLAGS="+strings.Join(d.OverrideFlags, ",")+"]: override flags invalidate parity sign-off")
	}
	var gates, blind, miss []string
	for _, g := range d.Gates {
		tag := g.Name + "=" + strings.ToUpper(string(g.Status))
		if g.Reason != "" {
			tag += "(" + g.Reason + ")"
		}
		gates = append(gates, tag)
		if g.Status == diff.GateUnmeasured || g.ValueStatus == diff.StatusUnmeasured {
			blind = append(blind, fmt.Sprintf("UNMEASURED (BLIND_SPOT): gate.%s [NOT A PASS] | HOW_TO_MEASURE: %s", g.Name, orDefault(g.HowToMeasure, "enable measurement for gate "+g.Name)))
		}
	}
	if len(gates) > 0 {
		must = append(must, "GATES: "+strings.Join(gates, " | "))
	}
	for _, m := range [3]struct {
		name string
		st   diff.Status
	}{{"min_mem_avail", d.Memory.MinMemAvailStatus}, {"rss_file_delta", d.Memory.RssFileStatus}, {"maj_flt", d.Memory.MajFltStatus}} {
		if m.st == diff.StatusUnmeasured {
			miss = append(miss, m.name)
		}
	}
	if len(miss) > 0 {
		blind = append(blind, fmt.Sprintf("UNMEASURED (BLIND_SPOT): memory.%s [NOT A PASS] | HOW_TO_MEASURE: %s", strings.Join(miss, ","), orDefault(d.Memory.HowToMeasure, "run parity.MemSampler on Linux (/proc/meminfo, /proc/<pid>/{status,stat})")))
	}
	for _, op := range d.Ops {
		if op.SASS != nil && op.SASS.Status == diff.StatusUnmeasured {
			blind = append(blind, fmt.Sprintf("UNMEASURED (BLIND_SPOT): op.%s.sass [NOT A PASS] | HOW_TO_MEASURE: capture SASS/cubin for %s", op.Key, op.CandKernel))
			break
		}
	}
	must = append(must, blind...)
	if d.WorkRelocation != nil && d.WorkRelocation.Detected {
		must = append(must, fmt.Sprintf("WORK_RELOCATION [WARNING]: window_delta=%.2fms | %s", d.WorkRelocation.WindowDeltaMS, d.WorkRelocation.Detail))
	}
	must = append(must, renderActions(d, code, opts)...)
	detail := renderDetails(d)
	if len(must) >= maxLines {
		return strings.Join(must[:maxLines], "\n") + "\n"
	}
	if rem := maxLines - len(must); len(detail) > rem {
		keep := max(rem-1, 0)
		detail = append(detail[:keep], fmt.Sprintf("... (%d detail lines omitted to stay <=%d lines)", len(detail)-keep, maxLines))
	}
	return strings.Join(append(must, detail...), "\n") + "\n"
}

func renderActions(d *diff.Diff, code int, opts RenderOptions) []string {
	var out []string
	if code == diff.ExitBlocked {
		blocker, detail := d.BlockedBy, "resolve failing gate and re-run capture"
		if blocker == "" && d.GitDirty {
			blocker, detail = "git_dirty", "commit or stash dirty changes and re-run capture"
		} else if blocker == "" && len(d.OverrideFlags) > 0 {
			blocker, detail = "override_flags", "remove override flags ("+strings.Join(d.OverrideFlags, ",")+") and re-run capture"
		} else {
			blocker = orDefault(blocker, "gate")
			for _, g := range d.Gates {
				if g.Name == blocker {
					detail = orDefault(g.Detail, orDefault(g.Reason, "gate failed"))
				}
			}
		}
		out = append(out, fmt.Sprintf("[1] ACTION (FIX BLOCKER=%s FIRST): %s", blocker, detail))
		if d.WithheldCount > 0 {
			out = append(out, fmt.Sprintf("WITHHELD: %d perf counterfactuals withheld until all gates pass", d.WithheldCount))
		}
	} else if len(d.Counterfactuals) == 0 {
		out = append(out, "[1] ACTION: NONE (all gates passed; no actionable counterfactuals)")
	} else {
		for i, cf := range d.Counterfactuals[:min(len(d.Counterfactuals), 3)] {
			label := "ACTION"
			if i > 0 {
				label = "QUEUE (do not edit until [1] verified)"
				if opts.AllowParallelSafe && cf.Disjoint {
					label = "PARALLEL_SAFE"
				}
			}
			out = append(out, fmt.Sprintf("[%d] %s: %s (ceiling=%.2fms)", i+1, label, cf.Summary, cf.CeilingMS))
			if cf.Source != "" {
				out = append(out, "  where: source="+cf.Source)
			}
			if i == 0 && cf.VerifyAction != "" {
				out = append(out, "  verify: "+cf.VerifyAction)
			}
		}
	}
	return append(out, "next_cmd: "+orDefault(strings.TrimSpace(opts.NextCmd), "(none; run your parity.RecordAndDiff go test target)"))
}

func renderDetails(d *diff.Diff) []string {
	out := make([]string, 0, len(d.Phases)+len(d.Ops)*2+len(d.UnmatchedOps)+1)
	for _, p := range d.Phases {
		out = append(out, fmt.Sprintf("PHASE %s: cand=%.2fms delta=%+.2fms (busy=%+.2f idle=%+.2f memcpy=%+.2f launch=%+.2f) launches=%d(%+d)", p.Phase, p.CandWallMS, p.DeltaWallMS, p.DeltaBusyMS, p.DeltaIdleMS, p.DeltaMemcpyMS, p.DeltaLaunchTaxMS, p.CandLaunches, p.DeltaLaunches))
	}
	m := d.Memory
	out = append(out, fmt.Sprintf("MEMORY: min_avail=%s(%.2fGiB/floor=%.2fGiB) rss_delta=%s(%+.2fGiB) maj_flt=%s(%d) top_allocs=%d", m.MinMemAvailStatus, m.MinMemAvailGiB, m.MemFloorGiB, m.RssFileStatus, m.RssFileDeltaGiB, m.MajFltStatus, m.MajFlt, len(m.TopAllocs)))
	for _, op := range d.Ops {
		out = append(out, fmt.Sprintf("OP [%s] %s: cand=%.2fms delta=%+.2fms kernel=%s gemm=%s", op.MatchTier, op.Key, op.CandWallMS, op.DeltaWallMS, op.CandKernel, op.GEMMDiff))
		if op.Source != "" {
			out = append(out, "  where: source="+op.Source)
		}
	}
	for _, u := range d.UnmatchedOps {
		out = append(out, fmt.Sprintf("UNMATCHED [%s] kernel=%s wall=%.2fms where: source=%s hint=%s", u.Side, u.Kernel, u.WallMS, u.Source, u.NVTXHint))
	}
	return out
}

func orDefault(v, fallback string) string {
	if v != "" {
		return v
	}
	return fallback
}
