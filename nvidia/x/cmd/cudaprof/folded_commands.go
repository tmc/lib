package main

import (
	"github.com/tmc/lib/nvidia/x/cmd/cudaprof/internal/ceilingcmd"
	"github.com/tmc/lib/nvidia/x/cmd/cudaprof/internal/cuptibenchimportcmd"
	"github.com/tmc/lib/nvidia/x/cmd/cudaprof/internal/cuptimetricscmd"
	"github.com/tmc/lib/nvidia/x/cmd/cudaprof/internal/diagdemocmd"
	"github.com/tmc/lib/nvidia/x/cmd/cudaprof/internal/diagevalcmd"
	"github.com/tmc/lib/nvidia/x/cmd/cudaprof/internal/loadprofilecmd"
	"github.com/tmc/lib/nvidia/x/cmd/cudaprof/internal/modelceilingcmd"
	"github.com/tmc/lib/nvidia/x/cmd/cudaprof/internal/nsysgapscmd"
	"github.com/tmc/lib/nvidia/x/cmd/cudaprof/internal/otlpsendcmd"
	"github.com/tmc/lib/nvidia/x/cmd/cudaprof/internal/pairedtimingcmd"
	"github.com/tmc/lib/nvidia/x/cmd/cudaprof/internal/recordedcmd"
	"github.com/tmc/lib/nvidia/x/cmd/cudaprof/internal/reprocmd"
	"github.com/tmc/lib/nvidia/x/cmd/cudaprof/internal/requesttracecmd"
	"github.com/tmc/lib/nvidia/x/cmd/cudaprof/internal/runbookcmd"
	"github.com/tmc/lib/nvidia/x/cmd/cudaprof/internal/servebenchcmd"
	"github.com/tmc/lib/nvidia/x/cmd/cudaprof/internal/streamceilingcmd"
	"github.com/tmc/lib/nvidia/x/cmd/cudaprof/internal/tracecheckcmd"
	"github.com/tmc/lib/nvidia/x/cmd/cudaprof/internal/tracehostcmd"
	"github.com/tmc/lib/nvidia/x/cmd/cudaprof/internal/tracesummarycmd"
	"github.com/tmc/lib/nvidia/x/cmd/cudaprof/internal/trainstatcmd"
)

func wrapExitCode(fn func([]string) int) func([]string) error {
	return func(args []string) error {
		if code := fn(args[1:]); code != 0 {
			return &exitCodeError{Code: code}
		}
		return nil
	}
}

func foldedCommands() []command {
	return []command{
		{name: "recorded", usage: "Usage: cudaprof recorded [flags]", run: wrapExitCode(recordedcmd.Run)},
		{name: "repro", usage: "Usage: cudaprof repro [-record replay.json | -attribute sanitizer.log] capture.json", run: wrapExitCode(reprocmd.Run)},
		{name: "tracehost", usage: "Usage: cudaprof tracehost -pid P -library PATH -version V [flags]", run: wrapExitCode(tracehostcmd.Run)},
		{name: "cuptimetrics", usage: "Usage: cudaprof cuptimetrics [-device N] [-additive] [-match SUBSTR | -names NAME,... | -sets]", run: wrapExitCode(cuptimetricscmd.Run)},
		{name: "cuptibench-import", aliases: []string{"bench-export"}, usage: "Usage: cudaprof cuptibench-import [flags] [file...]", run: wrapExitCode(cuptibenchimportcmd.Run)},
		{name: "nsysgaps", usage: "Usage: cudaprof nsysgaps [flags] capture.sqlite", run: wrapExitCode(nsysgapscmd.Run)},
		{name: "otlpsend", usage: "Usage: cudaprof otlpsend [flags] [spans.jsonl]", run: wrapExitCode(otlpsendcmd.Run)},
		{name: "requesttrace", usage: "Usage: cudaprof requesttrace [flags]", run: wrapExitCode(requesttracecmd.Run)},
		{name: "tracecheck", usage: "Usage: cudaprof tracecheck [flags] [spans.jsonl]", run: wrapExitCode(tracecheckcmd.Run)},
		{name: "tracesummary", usage: "Usage: cudaprof tracesummary [flags] [spans.jsonl]", run: wrapExitCode(tracesummarycmd.Run)},
		{name: "pairedtiming", usage: "Usage: cudaprof pairedtiming [flags] [file]", run: wrapExitCode(pairedtimingcmd.Run)},
		{name: "ceiling", usage: "Usage: cudaprof ceiling [-o file.json] [-commit rev] [-gpu 0] [-runs 10]", run: wrapExitCode(ceilingcmd.RunCeiling)},
		{name: "roofline", usage: "Usage: cudaprof roofline [-ceiling file.json] [-device NAME] [-precision P] [-svg out.svg] [-html out.html] [-json] phases.json", run: wrapExitCode(ceilingcmd.RunRoofline)},
		{name: "streamceiling", usage: "Usage: cudaprof streamceiling [flags]", run: wrapExitCode(streamceilingcmd.Run)},
		{name: "modelceiling", usage: "Usage: cudaprof modelceiling -shape FILE -checkpoint DIR|FILE [flags]", run: wrapExitCode(modelceilingcmd.Run)},
		{name: "loadprofile", usage: "Usage: cudaprof loadprofile [flags]", run: wrapExitCode(loadprofilecmd.Run)},
		{name: "servebench", usage: "Usage: cudaprof servebench <subcommand> [flags]", run: wrapExitCode(servebenchcmd.Run)},
		{name: "trainstat", usage: "Usage: cudaprof trainstat <subcommand> [flags]", run: wrapExitCode(trainstatcmd.Run)},
		{name: "diagdemo", usage: "Usage: cudaprof diagdemo [flags]", run: wrapExitCode(diagdemocmd.Run)},
		{name: "diageval", usage: "Usage: cudaprof diageval [flags]", run: wrapExitCode(diagevalcmd.Run)},
		{name: "runbook", usage: "Usage: cudaprof runbook <pack|run|redact|validate|weights> [flags]", run: wrapExitCode(runbookcmd.Run)},
	}
}
