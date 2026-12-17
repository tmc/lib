package main

import (
	"context"
	"errors"
	"fmt"
	"os"
	"slices"
	"strings"
)

const usage = `Usage: cudaprof [pprof flags] capture.pprof

  -http=127.0.0.1:8087  open interactive pprof
  -no_browser          serve without opening a browser
  -top                 show kernel totals (device time only; launch counts and time per launch: cudaprof kernels)
  -allow_unknown_coverage  rank a profile that carries no device time
  -tags                list the labels samples carry: graph_id, graph_node_id, nvtx, correlation, block, registers, ...
  -tagfocus=graph_id=^17$  keep only samples whose label matches the regexp; anchor it, because
                       a bare number is read as a range: -tagfocus=graph_id=17 matches no sample.
                       To bound a report to a named window instead: cudaprof kernels -window NAME
  -list=compute        show annotated source
  -disasm=compute      show PTX and SASS
  -cfg[=kernel]        print control flow graph (DOT format)
  -bbcfg[=kernel]      print basic block control flow graph (DOT format)
  -pressure[=kernel]   print live register pressure and stall metrics

To capture a GPU profile from a command:
  cudaprof capture [-o profile.pprof] [--max-records=N] -- command [args...]

To write the capture agent's sources and build script, or build it, needing only a C compiler and the CUDA toolkit:
  cudaprof agent [-cuda-home DIR] -o NEW_DIR
  cudaprof agent -build [-cc CC] [-cuda-home DIR] -o NEW_DIR

To capture a framework that kills its worker processes, and see how each ended:
  cudaprof capture [--finalize-request=PATH | --finalize-after=DURATION] [--processes=cmd:REGEXP] [--summary=FILE] -o profile.pprof -- command
  cudaprof finalize PATH        (before the framework shuts down)
  cudaprof processes profile.pprof

To drive a warm SGLang server with /start_profile and /stop_profile windowing:
  cudaprof sglang [-url URL] [-concurrency N] [-requests N] [-max-tokens N] [-seed N] [-prompt TEXT] [-finalize-path PATH] [-out-dir DIR] [-base-pprof PATH] [-pprof PATH] [-profile-endpoints=true]

To report expected worker, CUDA Graph node, and step coverage:
  cudaprof coverage [-expect-process pid] [-scopes file.json] [-sglang-spans file.jsonl] capture.pprof

To stream live observations to a separate local sink:
  cudaprof sink --socket PATH [--journal-dir DIR]
  cudaprof stream --socket PATH --inject AGENT -- command [args...]

To retain raw file journals without post-exit conversion:
  cudaprof record --dir NEW_DIR --modules=off --inject AGENT -- command [args...]

To read the agent's timing of its own work (--diag-timing), joined to workload steps:
  cudaprof diag [-steps steps.txt] [-events=false] JOURNAL|DIR...

To view 5-tier pipeline (Go -> CUDA C++ -> Tile IR -> PTX -> SASS):
  cudaprof view [-http=127.0.0.1:8088] [-html=report.html] [kernel] capture.pprof

To explain a PTX instruction, directive, register, or modifier:
  cudaprof explain <ptx-statement-or-keyword>

To diff SASS disassembly between captures or assembly files (code, not time; cudaprof compare compares time):
  cudaprof diff [flags] <base.pprof|base.sass> <target.pprof|target.sass>

To embed an existing capture's files:
  cudaprof -pack output.pprof path/to/gpu.pprof

To extract source, assembly, control flow graphs, and Go trace:
  cudaprof -extract new-directory capture.pprof

To view or render control flow graphs:
  cudaprof cfg [kernel] capture.pprof | dot -Tsvg -o graph.svg
  cudaprof bbcfg [kernel] capture.pprof | dot -Tsvg -o graph.svg
  cudaprof inspect --cfg [kernel] capture.pprof

To total samples by the program line each instruction came from:
  cudaprof lines [-sample type] [-format profile|tileir|rollup|digraph|dot] [-diff other.pprof] [kernel] capture.pprof

To view register pressure:
  cudaprof pressure [kernel] capture.pprof
  cudaprof inspect --pressure [kernel] capture.pprof

To list the effect contract each launched kernel's SASS gives, and its coverage:
  cudaprof effects [-json] [-library REGEXP] [-min FRACTION] capture.pprof

To write or verify a serving-image certificate for captured or standalone modules:
  cudaprof certify -model config.json -settings FILE [-receipt NAME=FILE:LABEL]... [-sass FILE] [-o FILE] capture.pprof|module.cubin...
  cudaprof certify -verify manifest.json -id ID [-model config.json] [-settings FILE] [-json] [capture.pprof|module.cubin...]

To list device-side wait loops and gate on a deadline exit for each:
  cudaprof waits [-json] [-library REGEXP] capture.pprof|module.cubin|listing.sass...

To check where clock and global timer reads sit relative to the work they bracket:
  cudaprof timers [-json] [-iket] capture.pprof|module.cubin|listing.sass...

To view automated kernel optimization advice:
  cudaprof advise [-e] [-limit N] [-calibration-ledger FILE] [-no-calibration] capture.pprof
  cudaprof calibrate record|report [flags]
  cudaprof fuse-plan [-window NAME|START:END] [-rank NAME] [-rank-pattern RE] [-top N] [-json] capture.pprof
  cudaprof inspect --advise capture.pprof

To analyze source-bound counter actions without a profile or CUDA:
  cudaprof advise-counters [-json] [-max-bytes N] actions.json|-

To analyze GPU idle gaps and duty cycle from the capture journal:
  cudaprof gaps [--warmup-ms=N] [--include-sampled] [--json] capture.pprof

To diff the GPU idle gaps of two captures (the axis summed kernel time cannot see):
  cudaprof gaps --diff_base=base.pprof [--json] target.pprof

To write the device timeline as a Perfetto trace, or open it directly in Perfetto UI:
  cudaprof export [-o out.pftrace] [-open [-no-browser] [-http=127.0.0.1:0]] capture.pprof
  cudaprof perfetto [-no-browser] [-http=127.0.0.1:0] <capture.pprof|trace.pftrace>
  cudaprof export-compare -iteration-marker RE [-iteration-count N] -o comparison.tar base.pprof target.pprof

To compare explicitly instrumented workload shapes:
  cudaprof shape-compare [-iteration-marker RE] base.pprof target.pprof

To extract distinct kernel launch shapes with host callers and ELF/SASS metadata:
  cudaprof extract-shapes [-top 10] [-window NAME|START:END [-name-windows a,b] [-window-file FILE]] [-process PID | -rank NAME] [-rank-pattern RE] [-o shapes.json] [-format json|table] capture.pprof

To bisect per-rank eager launch digests against matched node-level graph runs:
  cudaprof parity-bisect -base-graph FILE -target-graph FILE [-repro-out DIR] BASE TARGET

To generate a standalone Nsight Compute / autotune replay harness from a captured kernel's CUBIN and CUPTI launch config:
  cudaprof repro-kernel (-kernel RE | -launch-idx N) -out DIR [-window NAME|START:END [-name-windows a,b] [-window-file FILE]] [-process PID | -rank NAME] [-rank-pattern RE] [-iters N] [-warmup N] [-json] capture.pprof

To collect separately replayed qualified controlled GEMV counters:
  cudaprof counter-gemv workload|collect -h

To inspect retained memory evidence:
  cudaprof memory capture.pprof

To inspect retained device-to-submission links:
  cudaprof correlate [-domain driver|runtime] capture.pprof

To compare the device time of two captures by kernel (or, with -ops or -stages, by op or stage),
each delta split into its launch-count and per-launch parts, in exact nanoseconds, with the
target/base ratio of time per launch (and per step) and the kernels only one capture ran:
  cudaprof compare [-phase i | -window NAME] [-warmup-until=RE | -warmup-ms=N] [-ops ops.txt [-ops-check]] [-stages stages.txt [-stage-entries]] [-by phase|range|module] [-per-step N|replays[:ID]|nvtx:NAME|kernel:RE] [-arch ARCH] [-templates] [-include-sampled] [-allow-unresolved] [-allow-partial] [-max-records=N] [-json] base.pprof target.pprof
  cudaprof compare-nsys [-window NAME|START:END [-name-windows a,b] [-window-file FILE]] [-rank-pattern RE] [-json] capture.pprof report.sqlite

To compare per-step decode and prefill op waterfalls across two or more engines or runs:
  cudaprof delta [-ops FILE|default|ds4] [-marker [ENGINE=]REGEX ...] [-token-kernel [ENGINE=]REGEX ...] [-digest ARM=DIGEST ...] [-position-start [ARM=]N ...] [-census] [-prefill-index N] [-servebench FILE] [-kernels REGEX] [-gaps] [-ncu DIR] [-otlp FILE] [-otlp-file FILE] [-json] A.pprof B.pprof [C.pprof...]
  Trusted qualifies timing capture validity; computation equivalence is reported separately in computation.
  The regression gate rejects known different computations.

To measure each iteration between launches of a marker kernel, with a gate and advice:
  cudaprof iterations -iteration-marker=RE [-nvtx] [-skip-iterations=1] [-expect-markers=N] [-ops ops.txt] [-model-ceiling report.json [-batch N] [-context C]] [-json] capture.pprof

To capture a base, a target and a repeated-base control back to back, and compare them:
  cudaprof ab -o dir -base 'command' -target 'command' [-control] [-order base,target,control] [-quiet 'command'] [-compare 'flags'] [-gpu N] [-allow-void-environment] [-require-environment] [-- capture flags...]

To list each kernel's launches, time per launch (mean, median, min, max), resources and launch configurations in one capture:
  cudaprof kernels [-grep RE] [-phase i] [-warmup-until=RE | -warmup-ms=N] [-per-step N|replays[:ID]|nvtx:NAME|kernel:RE] [-sort time|launches] [-arch ARCH] [-ledger] [-templates] [-include-sampled] [-json] capture.pprof
  cudaprof launches [-window NAME|START:END [-window-file FILE]] [-per-process] [-process PID | -rank NAME] [-rank-pattern RE] [-top N] [-json] capture.pprof
  cudaprof graphs [-window NAME|START:END [-window-file FILE]] [-per-process] [-process PID | -rank NAME] [-rank-pattern RE] [-top N] [-json] capture.pprof
  cudaprof graph-lint [-window NAME|START:END [-name-windows a,b] [-window-file FILE]] [-per-process] [-process PID | -rank NAME] [-rank-pattern RE] [-prefill-buckets CSV] [-decode-buckets CSV] [-max-buckets N] [-json] capture.pprof
  cudaprof overhead [-rank-pattern RE] [-max-records=N] [-journal-bytes=N] [-json] capture.pprof
  cudaprof icache [-grep RE] [-json] capture.pprof

To measure one named window of a capture (a profiler range, an NVTX range or a supplied window), so that
startup, compilation, graph capture and warm-up stay out of the numbers:
  cudaprof kernels -windows capture.pprof
  cudaprof kernels -window NAME [-name-windows a,b] [-window-file FILE] [-per-step ...] capture.pprof
  cudaprof compare -window NAME base.pprof target.pprof
  cudaprof slice -window W [-process P] -o small.pprof capture.pprof
  cudaprof window-mark [-o FILE] NAME start|stop

To tabulate the cuBLASLt calls of a capture made with --gemms, or join two by shape:
  cudaprof gemms [-phase i] [-warmup-until=RE | -warmup-ms=N] [-json] capture.pprof
  cudaprof compare -gemms [-phase i] [-warmup-until=RE | -warmup-ms=N] [-json] base.pprof target.pprof

To score an ABBA timing campaign (blocks of C1,G1,G2,C2 captures) against its noise and sign gates:
  cudaprof qualify-sampled -manifest FILE -markdown FILE
  cudaprof qualify (-warmup-until=RE | -warmup-ms=N) [-noise-multiplier=3] [-noise-floor-ms=1] [-violations=FILE [-violation-margin=2s] [-min-blocks=N]] [-ops ops.txt] [-stages stages.txt] [-max-records=N] [-json] manifest.txt

To measure tray-to-tray replica noise floors or A/B compare single-process or multi-tray TP fleets:
  cudaprof fleet [-a a1.pprof,a2.pprof,...] [-b b1.pprof,b2.pprof,...] [-window NAME [-name-windows a,b] [-window-file FILE]] [-rank-pattern RE] [-align clock|collective] [-json] [-html FILE] [replica.pprof...]

To run a one-command CI regression gate combining comparability, timing/eager regressions, profiler overhead tax, and NVML throttling:
  cudaprof gate -base base.pprof -cand cand.pprof [-max-regress-pct 5.0] [-max-eager-regress-pp 5.0] [-max-overhead-tax moderate] [-allow-incomparable] [-allow-throttled] [-json]

To run cause-aware cross-rank DAG counterfactual simulations:
  cudaprof whatif [-window NAME [-name-windows a,b] [-window-file FILE]] [-rank-pattern RE] [-align clock|collective] [-remove-cause CAUSE] [-cause-rank RANK] [-remove-launch-gaps DURATION] [-speedup RE=PCT]... [-zero-skew] [-json] <capture.pprof | rank0.pprof rank1.pprof...>

To autopsy top-K p99 outlier steps against same-GraphID medians with per-rank host cause attribution:
  cudaprof outliers [-top N] [-window NAME [-name-windows a,b] [-window-file FILE]] [-rank-pattern RE] [-align clock|collective] [-auto-warmup] [-json] <capture.pprof | rank0.pprof rank1.pprof...>

To inspect observed tokens and operation hierarchy:
  cudaprof overview [-html overview.html] [-iteration-marker RE] capture.pprof

To render a self-contained shareable HTML performance report:
  cudaprof report -share [-base BASE.pprof] [-out FILE|-o FILE] [-align collective|clock] [-per-process] [-perfetto URL_OR_PATH] SLICE...

To summarize qualified operation matching and existing alignment receipts:
  cudaprof comparison-summary -h

To collect an interleaved correctness-gated campaign inside one GPU lock:
  cudaprof campaign -h
  cudaprof hillclimb -h

To collect and export evidence for a host-audited optimizer proposal:
  cudaprof optimizer-campaign -native -plan plan.json
  cudaprof campaign-evidence -plan plan.json -campaign runs/campaign.json -reports reports.json
  cudaprof window-run RECEIPT GPU_UUID -- cudaprof optimizer-campaign -native -plan FILE
  cudaprof window-verify CAMPAIGN RECEIPT GPU_UUID

To write the manifest campaign and ab preflight their binaries against:
  cudaprof manifest -revision REV file...

To inspect available dependency evidence:
  cudaprof dependency capture.pprof

To run a controlled native capability probe inside a GPU lock:
  cudaprof probe [-um | -metrics names] [-managed]

To prepare one-pass ServeEmbed counters for an explicit injection session without launching CUDA:
  cudaprof prepare-range-metrics -session HEX -chip CHIP -cupti-version N -metrics NAMES -out-dir NEW_DIR

To validate historical counter selections or compare collected receipts:
  cudaprof counter-receipt select -shape FILE -identity FILE
  cudaprof counter-receipt compare BASE.json TARGET.json

To export, check, summarize, or query a timeline:
  cudaprof trace COMMAND [options]
  cudaprof tracedb load [-format sql|ndjson] [-out FILE] <capture>
  cudaprof summary [-json] [-top N] [-max-records N] capture.pprof

To render a 6-section Nsight Compute-depth report for a single CUDA kernel:
  cudaprof kernel [-json] [-diff base.json] input.json

To retain late GPU isolation evidence in a new capture:
  cudaprof isolation bind -receipt FILE -o NEW.pprof INPUT.pprof

To print the build of this cudaprof:
  cudaprof version

To import a bounded offline Nsight Compute project export:
  cudaprof import-ncu [-json] [-limit N] envelope.json
  cudaprof import-ncu -raw [-json] [-ceiling GB/s] raw.csv

To verify capture completeness receipts against the strict qualification gate:
  cudaprof verify-capture [-json] capture.json...

To compose passive health and workload evidence, optionally importing NVSentinel JSON:
  cudaprof health-capacity -health health.json -telemetry telemetry.jsonl -input options.json [-nvsentinel request.json]

To summarize supplied compiler members against retained activity:
  cudaprof operator-summary -run-id ID context.json activities.jsonl

To read immutable profiling history or plan an observation-driven bisect:
  cudaprof history snapshot.ndjson
  cudaprof history compare [flags] before.json after.json
  cudaprof bisect request.json

To derive an experiment plan from an admitted incident or verify reproducibility:
  cudaprof regress plan -incident incident.json [-o plan.json]
  cudaprof regress check -plan plan.json -environment observed-environment.json
  cudaprof regress export -plan plan.json -o dir

To summarize an IKET trace, check a region DAG, or export Chrome/Perfetto JSON:
  cudaprof iket [-dag file.iket_dag.json] [-chrome out.json] [-json] trace.iket.json

To compare two IKET span JSONL traces node by node and write a differential trace:
  cudaprof iket-diff [-a-name NAME] [-b-name NAME] [-otlp FILE] [-top N] [-json] a.jsonl b.jsonl

To check that the kernels a capture launched carry out a step plan's launch ops:
  cudaprof plan-check -plan ops.json [-skip N] [-steps N] [-json] capture.pprof

To plan an adaptive one-sided NCCL GIN collective across network rails:
  cudaprof gin [-ranks N] [-op alltoall|allreduce|reducescatter|allgather] [-bytes N] [-contexts N] [-rails N] [-degraded N] [-stalled N] [-json]

To inspect SASS instruction waterfalls, ABI metadata, scoreboard blame arcs, determinism, optable, equivalence, and fault attribution:
  cudaprof sass-waterfall [-json] [-kernel NAME] [-arch ARCH] [-warp-slots N] <file.sass|file.cubin>
  cudaprof sass-abi [-json] [-kernel NAME] [-params SIZES] [-param-bytes N] [-smem N] [-regs N] [-block DIM] <file.cubin>
  cudaprof sass-blame [-json] [-kernel NAME] [-arch ARCH] <file.sass|file.cubin>
  cudaprof sass-determinism [-json] [-kernel NAME] [-arch ARCH] <file.sass|file.cubin>
  cudaprof sass-optable [-json] [-kernel NAME] [-arch ARCH] <file.sass|file.cubin>
  cudaprof sass-equiv [-json] [-kernel NAME] [-arch ARCH] [-scramble] <a.sass|a.cubin> <b.sass|b.cubin>
  cudaprof sass-fault [-json] [-kernel NAME] [-arch ARCH] -pc HEX <file.sass|file.cubin>

To print the usage of a command:
  cudaprof help [command]
Additional profiling, tracing, benchmark, and qualification commands:
  cudaprof recorded [flags]
  cudaprof repro [-record replay.json | -attribute sanitizer.log] capture.json
  cudaprof tracehost -pid P -library PATH -version V [flags]
  cudaprof cuptimetrics [-device N] [-additive] [-match SUBSTR] [-sets]
  cudaprof cuptibench-import [flags] [file...]
  cudaprof bench-export [flags] [file...]
  cudaprof nsysgaps [flags] capture.sqlite
  cudaprof otlpsend [flags] [spans.jsonl]
  cudaprof requesttrace [flags]
  cudaprof tracecheck [flags] [spans.jsonl]
  cudaprof tracesummary [flags] [spans.jsonl]
  cudaprof pairedtiming [flags] [file]
  cudaprof ceiling [-o file.json] [-commit rev] [-gpu 0] [-runs 10]
  cudaprof roofline [-ceiling file.json] [-device NAME] [-precision P] [-svg out.svg] [-html out.html] [-json] phases.json
  cudaprof streamceiling [flags]
  cudaprof modelceiling -shape FILE -checkpoint DIR|FILE [flags]
  cudaprof loadprofile [flags]
  cudaprof servebench <subcommand> [flags]
  cudaprof trainstat <subcommand> [flags]
  cudaprof diagdemo [flags]
  cudaprof diageval [flags]
  cudaprof runbook <pack|run|redact|validate|weights> [flags]
`

const (
	extractUsage = "usage: cudaprof -extract [--capture-file-bytes=N] [--capture-total-bytes=N] new-directory capture.pprof"
	packUsage    = "usage: cudaprof -pack output.pprof path/to/gpu.pprof"
	helpUsage    = "usage: cudaprof help [command]"
	versionUsage = "usage: cudaprof version"
	summaryUsage = "usage: cudaprof summary [-json] [-top N] [-max-records N] <capture.pprof|capture.journal>"
)

// A command is a cudaprof subcommand.
type command struct {
	name    string
	aliases []string

	// usage is printed for -h and by "cudaprof help name".
	// It is empty for a command that prints its own help for -h.
	usage string

	// run runs the command. args[0] is the name it was invoked by.
	run func(args []string) error
}

// commands returns the subcommands that run dispatches.
func commands() []command {
	return allCommandsWithFolded([]command{
		{name: "isolation", run: func(args []string) error { return runIsolationCommand(args[1:], os.Stdout) }},
		{name: "trace", run: func(args []string) error { return runTraceCommand(args[1:]) }},
		{name: "tracedb", usage: tracedbUsage, run: func(args []string) error { return runTraceDBCommand(args[1:], os.Stdout) }},
		{name: "summary", usage: summaryUsage, run: func(args []string) error { return runTraceAlias("summary", args) }},
		{name: "kernel", usage: kernelUsage, run: func(args []string) error { return runKernelCLI(args, os.Stdout) }},
		{name: "counter-gemv", run: func(args []string) error { return runCounterGEMVCommand(args[1:]) }},
		{name: "overview", run: func(args []string) error { return runOverviewCommand(args[1:]) }},
		{name: "report", usage: reportUsage, run: func(args []string) error { return runReportCommand(args[1:], os.Stdout, os.Stderr) }},
		{name: "comparison-summary", run: func(args []string) error { return runComparisonSummaryCommand(args[1:], os.Stdout) }},
		{name: "manifest", usage: manifestUsage, run: func(args []string) error { return runManifestCommand(args[1:], os.Stdout) }},
		{name: "hillclimb", usage: hillclimbUsage, run: func(args []string) error { return runHillclimb(args[1:], os.Stdout, os.Stderr) }},
		{name: "campaign", run: func(args []string) error { return runCampaignCommand(args[1:], os.Stdout, os.Stderr) }},
		{name: "window-run", usage: optimizerWindowRunUsage, run: func(args []string) error { return runOptimizerWindow(args[1:], os.Stdin, os.Stdout, os.Stderr) }},
		{name: "window-verify", usage: optimizerWindowVerifyUsage, run: func(args []string) error { return runVerifyOptimizerWindow(args[1:], os.Stdout) }},
		{name: "optimizer-campaign", usage: optimizerCampaignUsage, run: func(args []string) error { return runOptimizerCampaign(args[1:], os.Stdout, os.Stderr) }},
		{name: "campaign-evidence", usage: campaignEvidenceUsage, run: func(args []string) error { return runCampaignEvidence(args[1:], os.Stdout, os.Stderr) }},
		{name: "dependency", run: func(args []string) error { return runDependencyCommand(args[1:]) }},
		{name: "probe", run: func(args []string) error { return runProbeCommand(args[1:]) }},
		{name: "counter-receipt", run: func(args []string) error { return runCounterReceiptCommand(args[1:]) }},
		{name: "agent", run: func(args []string) error { return runAgentCommand(args[1:], os.Stdout) }},
		{name: "capture", run: func(args []string) error { return runCaptureCommand(args[1:]) }},
		{name: "finalize", usage: finalizeUsage, run: func(args []string) error { return runFinalizeCommand(args[1:], os.Stdout) }},
		{name: "sglang", usage: sglangUsage, run: func(args []string) error { return runSGLangCommand(args[1:], os.Stdout) }},
		{name: "processes", usage: processesUsage, run: func(args []string) error { return runProcessesCommand(args[1:], os.Stdout) }},
		{name: "verify-capture", usage: verifyCaptureUsage, run: func(args []string) error { return runVerifyCaptureCommand(args[1:], os.Stdout) }},
		{name: "sink", run: func(args []string) error { return runSinkCommand(args[1:]) }},
		{name: "stream", run: func(args []string) error { return runStreamCommand(args[1:]) }},
		{name: "record", run: func(args []string) error { return runRecordCommand(args[1:]) }},
		{name: "diag", usage: diagUsage, run: func(args []string) error { return runDiagCommand(args[1:], os.Stdout) }},
		{name: "import-ncu", usage: importNCUUsage, run: func(args []string) error { return runImportNCUCommand(args[1:], os.Stdout) }},
		{name: "health-capacity", usage: healthCapacityUsage, run: func(args []string) error { return runHealthCapacityCommand(args[1:], os.Stdout) }},
		{name: "operator-summary", usage: operatorSummaryUsage, run: func(args []string) error { return runOperatorSummaryCommand(args[1:], os.Stdout) }},
		{name: "history", usage: historyUsage, run: func(args []string) error { return runHistoryCommand(args[1:], os.Stdout) }},
		{name: "bisect", usage: bisectUsage, run: func(args []string) error { return runBisectCommand(args[1:], os.Stdout) }},
		{name: "regress", usage: regressUsage, run: func(args []string) error { return runRegressCommand(args[1:], os.Stdout) }},
		{name: "iket", usage: iketUsage, run: func(args []string) error { return runIKETCommand(args[1:], os.Stdout) }},
		{name: "iket-diff", usage: iketDiffUsage, run: func(args []string) error { return runIKETDiffCommand(args[1:], os.Stdout) }},
		{name: "gin", usage: ginUsage, run: func(args []string) error { return cmdGIN(context.Background(), os.Stdout, os.Stderr, args[1:]) }},
		{name: "sass-waterfall", usage: sassWaterfallUsage, run: func(args []string) error { return runSASSWaterfallCommand(args[1:], os.Stdout) }},
		{name: "sass-abi", usage: sassABIUsage, run: func(args []string) error { return runSASSABICommand(args[1:], os.Stdout) }},
		{name: "sass-blame", usage: sassBlameUsage, run: func(args []string) error { return runSASSBlameCommand(args[1:], os.Stdout) }},
		{name: "sass-determinism", usage: sassDeterminismUsage, run: func(args []string) error { return runSASSDeterminismCommand(args[1:], os.Stdout) }},
		{name: "sass-optable", usage: sassOptableUsage, run: func(args []string) error { return runSASSOptableCommand(args[1:], os.Stdout) }},
		{name: "sass-equiv", usage: sassEquivUsage, run: func(args []string) error { return runSASSEquivCommand(args[1:], os.Stdout) }},
		{name: "sass-fault", usage: sassFaultUsage, run: func(args []string) error { return runSASSFaultCommand(args[1:], os.Stdout) }},
		{name: "inspect", usage: inspectUsage, run: func(args []string) error { return runInspectCommand(args[1:]) }},
		{name: "export-compare", run: func(args []string) error { return runTraceAlias("compare", args) }},
		{name: "export", run: func(args []string) error { return runTraceAlias("export", args) }},
		{name: "perfetto", aliases: []string{"timeline"}, run: func(args []string) error { return runPerfettoCommand(args[1:]) }},
		{name: "explain", usage: explainUsage, run: func(args []string) error { return runExplainCommand(args[1:]) }},
		{name: "diff", usage: diffUsage, run: func(args []string) error { return runDiffCommand(args[1:]) }},
		{name: "cfg", usage: cfgUsage, run: runCFGCommand},
		{name: "bbcfg", usage: bbcfgUsage, run: runCFGCommand},
		{name: "view", aliases: []string{"web"}, run: runViewCommand},
		{name: "coverage", usage: coverageUsage, run: func(args []string) error { return runCoverageCommand(args[1:], os.Stdout) }},
		{name: "advise", usage: adviseUsage, run: func(args []string) error { return runAdviseCommand(args[1:]) }},
		{name: "calibrate", usage: calibrateUsage, run: func(args []string) error { return runCalibrateCommand(args[1:], os.Stdout) }},
		{name: "fuse-plan", usage: fusePlanUsage, run: func(args []string) error { return runFusePlanCommand(args[1:], os.Stdout) }},
		{name: "advise-counters", usage: adviseCountersUsage, run: func(args []string) error { return runAdviseCountersCommand(args[1:], os.Stdin, os.Stdout) }},
		{name: "gaps", run: func(args []string) error { return runGapsCommand(args[1:]) }},
		{name: "gemms", usage: gemmsUsage, run: runGEMMsCommand},
		{name: "shape-compare", run: func(args []string) error { return runShapeCompareCommand(args[1:]) }},
		{name: "extract-shapes", usage: extractShapesUsage, run: func(args []string) error { return runExtractShapesCommand(args[1:], os.Stdout) }},
		{name: "parity-bisect", usage: parityBisectUsage, run: func(args []string) error { return runParityBisect(args[1:], os.Stdout) }},
		{name: "repro-kernel", usage: reproKernelUsage, run: func(args []string) error { return runReproKernelCommand(args[1:], os.Stdout) }},
		{name: "memory", run: func(args []string) error { return runMemoryCommand(args[1:]) }},
		{name: "correlate", run: func(args []string) error { return runCorrelateCommand(args[1:]) }},
		{name: "compare", run: func(args []string) error { return runCompareCommand(args[1:], os.Stdout) }},
		{name: "compare-nsys", run: func(args []string) error { return runCompareNsysCommand(args[1:], os.Stdout) }},
		{name: "delta", usage: deltaUsage, run: func(args []string) error { return runDeltaCommand(args[1:], os.Stdout, os.Stderr) }},
		{name: "plan-check", usage: planCheckUsage, run: func(args []string) error { return runPlanCheckCommand(args[1:], os.Stdout) }},
		{name: "iterations", usage: iterationsUsage, run: func(args []string) error { return runIterationsCommand(args[1:], os.Stdout) }},
		{name: "ab", run: func(args []string) error { return runABCommand(args[1:], os.Stdout, os.Stderr) }},
		{name: "kernels", run: func(args []string) error { return runKernelsCommand(args[1:], os.Stdout) }},
		{name: "launches", run: func(args []string) error { return runLaunchesCommand(args[1:], os.Stdout) }},
		{name: "graphs", run: func(args []string) error { return runGraphsCommand(args[1:], os.Stdout) }},
		{name: "graph-lint", run: func(args []string) error { return runGraphLintCommand(args[1:], os.Stdout) }},
		{name: "overhead", usage: overheadUsage, run: func(args []string) error { return runOverheadCommand(args[1:], os.Stdout) }},
		{name: "prepare-range-metrics", usage: prepareRangeMetricsUsage, run: func(args []string) error {
			return runPrepareRangeMetrics(args[1:], os.Stdout, cuptiMetrics{})
		}},
		{name: "icache", run: func(args []string) error { return runIcacheCommand(args[1:], os.Stdout) }},
		{name: "slice", usage: sliceUsage, run: func(args []string) error { return runSliceCommand(args[1:], os.Stdout) }},
		{name: "window-mark", run: func(args []string) error { return runWindowMarkCommand(args[1:], os.Stdout, monotonicNanos) }},
		{name: "qualify", run: func(args []string) error { return runQualifyCommand(args[1:], os.Stdout) }},
		{name: "qualify-sampled", usage: sampledQualUsage, run: func(args []string) error { return runSampledQual(args[1:], os.Stdout) }},
		{name: "fleet", usage: fleetUsage, run: func(args []string) error { return runFleetCommand(args[1:], os.Stdout, os.Stderr) }},
		{name: "gate", usage: gateUsage, run: func(args []string) error { return runGateCommand(args[1:], os.Stdout, os.Stderr) }},
		{name: "whatif", usage: whatifUsage, run: func(args []string) error { return runWhatIfCommand(args[1:], os.Stdout, os.Stderr) }},
		{name: "outliers", usage: outliersUsage, run: func(args []string) error { return runOutliersCommand(args[1:], os.Stdout, os.Stderr) }},
		{name: "lines", usage: linesUsage, run: func(args []string) error { return runLinesCommand(args[1:]) }},
		{name: "effects", usage: effectsUsage, run: func(args []string) error { return runEffectsCommand(args[1:], os.Stdout) }},
		{name: "certify", usage: certifyUsage, run: func(args []string) error { return runCertifyCommand(args[1:], os.Stdout, os.Stderr) }},
		{name: "pressure", usage: pressureUsage, run: runPressureCommand},
		{name: "waits", usage: waitsUsage, run: func(args []string) error { return runWaitsCommand(args[1:], os.Stdout) }},
		{name: "timers", usage: timersUsage, run: func(args []string) error { return runTimersCommand(args[1:], os.Stdout) }},
		{name: "-extract", usage: extractUsage, run: runExtractCommand},
		{name: "-pack", usage: packUsage, run: runPackCommand},
		{name: "version", usage: versionUsage, run: runVersionCommand},
		{name: "help", usage: helpUsage, run: runHelpCommand},
	})
}

func allCommandsWithFolded(base []command) []command {
	return append(base, foldedCommands()...)
}

// lookupCommand returns the command named by arg, the first argument.
// Besides the command names, it accepts the pprof-style flag spellings
// -cfg, -bbcfg, -pressure (each optionally =kernel) and -web.
func lookupCommand(arg string) (command, bool) {
	name := arg
	for _, n := range []string{"cfg", "bbcfg", "pressure"} {
		if arg == "-"+n || strings.HasPrefix(arg, "-"+n+"=") || strings.HasPrefix(arg, "--"+n) {
			name = n
		}
	}
	if arg == "-web" || arg == "--web" {
		name = "web"
	}
	for _, c := range commands() {
		if c.name == name || slices.Contains(c.aliases, name) {
			return c, true
		}
	}
	return command{}, false
}

// invoke runs c, printing c.usage instead when args asks only for help.
func (c command) invoke(args []string) error {
	if c.usage != "" && len(args) == 2 && isHelpFlag(args[1]) {
		fmt.Println(c.usage)
		return nil
	}
	return c.run(args)
}

func isHelpFlag(arg string) bool {
	return arg == "-h" || arg == "-help" || arg == "--help"
}

// runHelpCommand implements "cudaprof help [command]".
func runHelpCommand(args []string) error {
	if len(args) == 3 && args[1] == "trace" {
		return runTraceCommand([]string{args[2], "-h"})
	}
	switch len(args) {
	case 1:
		fmt.Print(usage)
		return nil
	case 2:
		c, ok := lookupCommand(args[1])
		if !ok {
			return fmt.Errorf("help: unknown command %q\n%s", args[1], helpUsage)
		}
		return c.invoke([]string{args[1], "-h"})
	}
	return errors.New(helpUsage)
}

// runExtractCommand implements "cudaprof -extract".
func runExtractCommand(args []string) error {
	args, limits, err := parseReadLimits(args[1:])
	if err != nil {
		return err
	}
	if len(args) != 2 {
		return errors.New(extractUsage)
	}
	return extract(args[0], args[1], limits)
}

// runPackCommand implements "cudaprof -pack".
func runPackCommand(args []string) error {
	if len(args) != 3 {
		return errors.New(packUsage)
	}
	return pack(args[1], args[2])
}
