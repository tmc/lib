package main

import (
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strconv"
)

// nativeKnobsFile is record's receipt of every knob the agent reads, beside
// the journals.
const nativeKnobsFile = "native-knobs.json"

// record and stream share collection settings and replace themselves with
// the target. Neither reads journals, converts profiles, nor validates a
// target's recording after exit. The consumer owns that work and its cost.
type rawOptions struct {
	kind                          string
	endpoint                      string
	inject                        string
	injectMode                    string
	modules                       string
	modulesSet                    bool
	windowMS                      int
	windowSet                     bool
	apiRecords                    string
	args                          string
	diagTiming                    string
	apiCalls                      string
	markers, driverActivity       bool
	markersSet, driverActivitySet bool
	// budgets holds the agent budgets a flag set; every other budget is
	// exported at its default. See nativeKnobs.
	budgets map[string]string
	command []string
}

func runRecordCommand(args []string) error {
	return runRawCommand("record", args)
}

func parseRawArgs(kind string, args []string) (rawOptions, error) {
	o := rawOptions{kind: kind}
	f := flag.NewFlagSet(kind, flag.ContinueOnError)
	f.SetOutput(os.Stdout)
	endpoint := "socket"
	if kind == "record" {
		endpoint = "dir"
		f.StringVar(&o.endpoint, endpoint, "", "new raw journal directory (must not already exist)")
	} else {
		f.StringVar(&o.endpoint, endpoint, "", "Unix socket of a separately running cudaprof sink")
	}
	f.StringVar(&o.inject, "inject", os.Getenv("CUDAPROF_INJECT"), "CUPTI agent shared library")
	f.StringVar(&o.injectMode, "inject-mode", injectModePreload, "preload or cuda-injection")
	f.StringVar(&o.modules, "modules", "off", "module images: off or on (stream supports off only)")
	f.IntVar(&o.windowMS, "window-ms", 1000, "WINDOW period in milliseconds; an explicit flag overrides CUDAPROF_WINDOW_MS")
	f.StringVar(&o.apiRecords, "api-records", "", "all, referenced, or off; unset leaves the agent's default, referenced, and refuses an inherited CUDAPROF_API_RECORDS of any other value")
	f.StringVar(&o.args, "args", "off", "kernel argument bytes: off or on; exported either way, so an inherited CUDAPROF_ARGS cannot turn the copy on")
	o.budgets = map[string]string{}
	for _, b := range nativeBudgetFlags {
		f.Func(b.flag, fmt.Sprintf("agent budget %s, %d to %d; unset exports the agent's default, never an inherited value", b.name, b.min, b.max), func(v string) error {
			return parseNativeBudget(o.budgets, b.flag, v)
		})
	}
	f.BoolVar(&o.markers, "markers", false, "enable NVTX marker activity in graph mode")
	f.BoolVar(&o.driverActivity, "driver-activity", false, "enable CUPTI driver API activity in graph mode")
	f.StringVar(&o.apiCalls, "api-callbacks", "off", "all records every runtime and driver API call through the callback API (kind 16), a diagnostic configuration whose overhead is not the default's: off or all")
	f.StringVar(&o.diagTiming, "diag-timing", "off", "CLOCK_MONOTONIC spans of the agent's journal writes, flushes, buffer completions, admission waits and argument copies (kind 15; read with cudaprof diag): off or on")
	f.Usage = func() {
		fmt.Fprintf(f.Output(), "Usage: cudaprof %s --%s PATH --inject AGENT [options] -- command [args...]\n", kind, endpoint)
		if kind == "record" {
			fmt.Fprintln(f.Output(), "Writes native CDW1 journals and handshake metadata, with module images OFF by default.")
			fmt.Fprintln(f.Output(), "No journal decoding, pprof conversion, compression, or post-exit projection runs.")
			fmt.Fprintln(f.Output(), "--modules=on explicitly opts into module-image files beside the journals.")
		} else {
			fmt.Fprintln(f.Output(), "Streams CDW1 records with live WINDOWs; writes no local journal or pprof.")
			fmt.Fprintln(f.Output(), "Use sink --journal-dir DIR to opt into full raw retention at the receiver.")
		}
		fmt.Fprintln(f.Output(), "Execs the target: exit status is the target's, not a recording-success claim.")
		fmt.Fprintln(f.Output(), "Validate finalization/loss outside the target cgroup; caller owns all raw scratch.")
		f.PrintDefaults()
	}
	if err := f.Parse(args); err != nil {
		return o, err
	}
	f.Visit(func(v *flag.Flag) {
		o.modulesSet = o.modulesSet || v.Name == "modules"
		o.windowSet = o.windowSet || v.Name == "window-ms"
		o.markersSet = o.markersSet || v.Name == "markers"
		o.driverActivitySet = o.driverActivitySet || v.Name == "driver-activity"
	})
	o.command = append([]string(nil), f.Args()...)
	switch {
	case o.endpoint == "" || len(o.command) == 0:
		return o, fmt.Errorf("%s requires --%s and a command", kind, endpoint)
	case o.injectMode != injectModePreload && o.injectMode != injectModeCUDA:
		return o, errors.New("inject-mode must be preload or cuda-injection")
	case o.modules != "off" && o.modules != "on":
		return o, errors.New("modules must be off or on")
	case kind == "stream" && o.modules != "off":
		return o, errors.New("stream supports --modules=off only; use record or capture for module images")
	case o.windowMS <= 0:
		return o, errors.New("window-ms must be positive")
	case o.apiRecords != "" && o.apiRecords != "all" && o.apiRecords != "referenced" && o.apiRecords != "off":
		return o, errors.New("api-records must be all, referenced, or off")
	case o.args != "off" && o.args != "on":
		return o, errors.New("args must be off or on")
	case o.diagTiming != "off" && o.diagTiming != "on":
		return o, errors.New("diag-timing must be off or on")
	case o.apiCalls != "off" && o.apiCalls != "all":
		return o, errors.New("api-callbacks must be off or all")
	}
	return o, nil
}

func runRawCommand(kind string, args []string) error {
	o, err := parseRawArgs(kind, args)
	if errors.Is(err, flag.ErrHelp) {
		return nil
	}
	if err != nil {
		return err
	}
	if runtime.GOOS != "linux" {
		return fmt.Errorf("%s injection requires Linux", kind)
	}
	if o.inject == "" {
		exe, err := os.Executable()
		if err != nil {
			return err
		}
		dir := filepath.Dir(exe)
		if o.inject = findAgent(dir, os.Getenv); o.inject == "" {
			// record and stream have no uninstrumented mode to offer.
			return fmt.Errorf("%s requires an injection library (specify --inject /path/to/agent.so or CUDAPROF_INJECT)%s", kind, agentSearchNote(agentCandidates(dir, os.Getenv)))
		}
	}
	agent, err := filepath.Abs(o.inject)
	if err != nil {
		return err
	}
	info, err := os.Stat(agent)
	if err != nil {
		return fmt.Errorf("stat injection library: %w", err)
	}
	if !info.Mode().IsRegular() {
		return fmt.Errorf("injection library is not a regular file: %s", agent)
	}
	path, err := exec.LookPath(o.command[0])
	if err != nil {
		return err
	}
	endpoint, err := filepath.Abs(o.endpoint)
	if err != nil {
		return err
	}
	l, err := o.launch(os.Environ(), endpoint, agent)
	if err != nil {
		return err
	}
	receipt, err := json.Marshal(struct {
		Session     string                     `json:"session"`
		NativeKnobs map[string]nativeKnobValue `json:"native_knobs"`
		NVTX        nvtxInjection              `json:"nvtx_injection"`
	}{l.session, l.knobs, l.nvtx})
	if err != nil {
		return err
	}
	if kind == "record" {
		if err := os.Mkdir(endpoint, 0700); err != nil {
			return fmt.Errorf("create raw journal directory: %w", err)
		}
		// The receipt goes beside the journals; a reader checks it against
		// each journal's capability record.
		if err := os.WriteFile(filepath.Join(endpoint, nativeKnobsFile), append(receipt, '\n'), 0600); err != nil {
			return fmt.Errorf("write native knob receipt: %w", err)
		}
	} else {
		fmt.Fprintf(os.Stderr, "cudaprof: stream native knobs %s\n", receipt)
	}
	if l.nvtx.State != nvtxArmed {
		fmt.Fprintf(os.Stderr, "cudaprof: warning: %s; the target's NVTX ranges are not collected\n", l.nvtx)
	}
	fmt.Fprintf(os.Stderr, "cudaprof: %s session %s at %s; target exit status only\n", kind, l.session, endpoint)
	return execStreamTarget(path, o.command, l.env)
}

// environment returns the target's environment and session.
func (o rawOptions) environment(base []string, endpoint, agent string) ([]string, string, error) {
	l, err := o.launch(base, endpoint, agent)
	return l.env, l.session, err
}

// A rawLaunch is the target's environment and session, nativeKnobReceipt's
// statement of every knob, and what was done to get the target's NVTX
// ranges to the agent.
type rawLaunch struct {
	env     []string
	session string
	knobs   map[string]nativeKnobValue
	nvtx    nvtxInjection
}

// launch prepares the target's launch. Every budget is exported: a flag's
// value, else the default; the one exception is CUDAPROF_WINDOW_MS, whose
// inherited value is honoured when --window-ms is not given, as its help
// says.
func (o rawOptions) launch(base []string, endpoint, agent string) (rawLaunch, error) {
	env := append([]string(nil), base...)
	if o.injectMode == injectModeCUDA && lookupEnv(env, "CUDA_INJECTION64_PATH") != "" {
		return rawLaunch{}, errors.New("CUDA_INJECTION64_PATH is already set; refusing to replace another injection library")
	}
	windowMS := o.windowMS
	sources := flagSources(o.budgets)
	if o.windowSet {
		sources["CUDAPROF_WINDOW_MS"] = "flag"
	} else {
		if v := lookupEnv(env, "CUDAPROF_WINDOW_MS"); v != "" {
			n, err := strconv.Atoi(v)
			if err != nil || n <= 0 {
				return rawLaunch{}, fmt.Errorf("invalid inherited CUDAPROF_WINDOW_MS %q", v)
			}
			windowMS = n
			sources["CUDAPROF_WINDOW_MS"] = "inherited"
		}
	}
	if o.kind == "stream" && !o.modulesSet {
		if v := lookupEnv(env, "CUDAPROF_MODULES"); v != "" && v != "0" && v != "off" {
			return rawLaunch{}, errors.New("stream does not capture module images; use record or capture for opt-in code artifacts")
		}
	}
	var id [16]byte
	if _, err := rand.Read(id[:]); err != nil {
		return rawLaunch{}, fmt.Errorf("create recording session: %w", err)
	}
	session := hex.EncodeToString(id[:])
	env = setCaptureEnv(env, "CUDAPROF_SESSION", session)
	if o.kind == "record" {
		env = setCaptureEnv(env, "CUDAPROF_STREAM", "")
		env = setCaptureEnv(env, "CUDAPROF_TRANSPORT", endpoint)
	}
	if o.kind == "stream" {
		env = setCaptureEnv(env, "CUDAPROF_STREAM", endpoint)
		env = setCaptureEnv(env, "CUDAPROF_TRANSPORT", "")
	}
	// Every pinned switch is exported; memsets, unified memory and memory
	// policy have no flag here and stay at their default, off.
	env = pinNativeSwitches(env, map[string]string{
		"CUDAPROF_MODULES":       onOff(o.modules == "on"),
		"CUDAPROF_ARGS":          onOff(o.args == "on"),
		"CUDAPROF_DIAG_TIMING":   onOff(o.diagTiming == "on"),
		"CUDAPROF_API_CALLBACKS": apiCallbacksMode(o.apiCalls),
	})
	env = pinNativeBudgets(env, o.budgets, map[string]string{"CUDAPROF_WINDOW_MS": strconv.Itoa(windowMS)})
	if o.markersSet {
		env = setCaptureEnv(env, "CUDAPROF_MARKERS", onOff(o.markers))
		sources["CUDAPROF_MARKERS"] = "flag"
	}
	if o.driverActivitySet {
		env = setCaptureEnv(env, "CUDAPROF_DRIVER_ACTIVITY", onOff(o.driverActivity))
		sources["CUDAPROF_DRIVER_ACTIVITY"] = "flag"
	}
	if o.apiRecords != "" {
		env = setCaptureEnv(env, "CUDAPROF_API_RECORDS", o.apiRecords)
		sources["CUDAPROF_API_RECORDS"] = "flag"
	}
	if o.injectMode == injectModeCUDA {
		env = setCaptureEnv(env, "CUDA_INJECTION64_PATH", agent)
	} else {
		preload := agent
		if old := lookupEnv(env, "LD_PRELOAD"); old != "" {
			preload += ":" + old
		}
		env = setCaptureEnv(env, "LD_PRELOAD", preload)
	}
	env, nvtx := armNVTXInjection(env, agent)
	receipt := nativeKnobReceipt(base, env, sources)
	if err := refuseInheritedSwitches(receipt); err != nil {
		return rawLaunch{}, err
	}
	return rawLaunch{env, session, receipt, nvtx}, nil
}
