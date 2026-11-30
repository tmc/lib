package main

import (
	"encoding/json"
	"fmt"
	"slices"
	"sort"
	"strconv"
	"strings"
)

// A nativeKnob is one CUDAPROF_ environment variable the native agent
// reads. Every one of them is listed here, and a test diffs this table
// against the agent's source, so a knob added to the agent and not here
// fails it.
//
// The launchers treat the three kinds differently:
//
//   - A launcher knob is the transport the launcher sets up itself: the
//     session, the journal directory and the stream socket.
//   - A budget sizes one of the agent's queues, tables, bounds or cadences.
//     It decides what the arm being measured can hold, so the launchers
//     export every budget explicitly, the flag's value when one was given
//     and the agent's documented default otherwise, and never pass an
//     inherited value through. An agent that refuses a value says so in a
//     failure record and runs with its default; the receipt's cross-check
//     against the capability record then names the knob.
//   - A switch turns a kind of collection on or off. Each switch has a
//     Policy, and no launcher passes an inherited value through silently.
//   - Ablations pass through the environment and are recorded in the capture.
//
// A switch with policy "pin" is exported by every launcher: the flag's value
// when one was given and Default otherwise, so an inherited value never
// reaches the agent. These are the switches every launcher already decides:
// API_CALLBACKS, ARGS, DIAG_TIMING, MODULES (capture's own default is 1),
// FINALIZE_REQUEST, MEMSETS, UNIFIED_MEMORY and MEMORY_POLICY. The last four
// have no flag in record or stream, which export 0.
//
// For a switch with policy "refuse", a launcher's flag for it decides where
// the launcher has one; otherwise an inherited value is refused unless it
// is Default, a value the agent treats exactly as it treats the variable
// unset. These are the switches a caller turns on for one run, where pinning
// would silently drop the request: the refusal names the switch and says to
// use the flag or unset it. HOST_SAMPLE_ROOT may only be unset: it points
// the sampler at a fixture tree.
//
// Either way the receipt records the value the agent saw, where it came
// from and the switch's policy.
//
// A Diagnostic switch turns on a configuration whose overhead is not the
// default's, made to answer one question: CUDAPROF_API_CALLBACKS=all, which
// records every runtime and driver call through the callback API. A capture
// taken with one is labelled diagnostic, and a campaign or A/B arm that runs
// one reports its numbers and is UNQUALIFIED at best (see diagnosticArms).
//
// Default is a budget's default, or the value a switch is pinned to or may
// be inherited at. Capability names the capability record field that
// reports the value the agent used, where it reports one; a dotted name is a
// field of an object. For a budget the field is the number the agent ran
// with. For a switch it says whether the agent took the switch as asked for:
// a string field is Off when it did not, and a bool field is true when it
// did. An agent that asked for a switch it could not provide still reports
// it asked ("requested_unavailable" and the like), so the field states what
// the agent was asked, not what it delivered.
//
// on is the agent's own reading of a switch's environment: whether, given
// the target's environment, the agent takes the switch as asked for. mode
// replaces on for a switch whose capability field names a mode rather than
// on or off; it returns the mode the agent runs in.
type nativeKnob struct {
	Name       string
	Kind       string // "launcher", "budget", "switch" or "ablation"
	Policy     string // a switch's: "pin" or "refuse"
	Default    string
	Capability string
	Off        string
	Diagnostic bool
	on         func(env envLookup) bool
	mode       func(env envLookup) string
}

// An envLookup returns an environment variable's value and whether it is
// set at all.
type envLookup func(name string) (string, bool)

// onUnless is the agent's reading of a switch that is on when set to
// anything but one of off.
func onUnless(name string, off ...string) func(envLookup) bool {
	return func(env envLookup) bool {
		v, ok := env(name)
		return ok && !slices.Contains(off, v)
	}
}

// onIf is the agent's reading of a switch that is on only when set to one
// of on.
func onIf(name string, on ...string) func(envLookup) bool {
	return func(env envLookup) bool {
		v, ok := env(name)
		return ok && slices.Contains(on, v)
	}
}

// onIfPositive is the agent's reading of a switch that is on when set to a
// decimal number greater than zero.
func onIfPositive(name string) func(envLookup) bool {
	return func(env envLookup) bool {
		v, _ := env(name)
		n, err := strconv.ParseUint(v, 10, 64)
		return err == nil && n > 0
	}
}

// agentAPIRecordMode is the agent's reading of CUDAPROF_API_RECORDS: all,
// referenced or off, with CUDAPROF_API_ACTIVITY=0 meaning off when
// API_RECORDS is unset or empty, and anything else meaning referenced.
func agentAPIRecordMode(env envLookup) string {
	v, _ := env("CUDAPROF_API_RECORDS")
	switch v {
	case "":
		if a, ok := env("CUDAPROF_API_ACTIVITY"); ok && a == "0" {
			return "off"
		}
	case "all", "off":
		return v
	}
	return "referenced"
}

var nativeKnobs = []nativeKnob{
	// Ablations are passed through by launcher profiles. Only "0" overrides
	// the native policy, and the native capability records each override.
	{Name: "CUDAPROF_ABLATE_DRIVER_ACTIVITY", Kind: "ablation", Default: "1"},
	{Name: "CUDAPROF_ABLATE_DRIVER_CB", Kind: "ablation", Default: "1"},
	{Name: "CUDAPROF_ABLATE_EXTERNAL_CORRELATION", Kind: "ablation", Default: "1"},
	{Name: "CUDAPROF_ABLATE_GRAPH_TRACE", Kind: "ablation", Default: "1"},
	{Name: "CUDAPROF_ABLATE_INIT", Kind: "ablation", Default: "1"},
	{Name: "CUDAPROF_ABLATE_CLOCK_UNIFY", Kind: "ablation", Default: "1"},
	{Name: "CUDAPROF_ABLATE_INIT_ATTRIBUTES", Kind: "ablation", Default: "1"},
	{Name: "CUDAPROF_ABLATE_KERNEL", Kind: "ablation", Default: "1"},
	{Name: "CUDAPROF_ABLATE_MARKER", Kind: "ablation", Default: "1"},
	{Name: "CUDAPROF_ABLATE_MEMCPY", Kind: "ablation", Default: "1"},
	{Name: "CUDAPROF_ABLATE_MEMCPY2", Kind: "ablation", Default: "1"},
	{Name: "CUDAPROF_ABLATE_MEMSET", Kind: "ablation", Default: "1"},
	{Name: "CUDAPROF_ABLATE_OVERHEAD", Kind: "ablation", Default: "1"},
	{Name: "CUDAPROF_ABLATE_RESOURCE_CB", Kind: "ablation", Default: "1"},
	{Name: "CUDAPROF_ABLATE_RUNTIME_ACTIVITY", Kind: "ablation", Default: "1"},
	{Name: "CUDAPROF_ABLATE_RUNTIME_CB", Kind: "ablation", Default: "1"},
	{Name: "CUDAPROF_ABLATE_SUBSCRIBE", Kind: "ablation", Default: "1"},
	{Name: "CUDAPROF_ABLATE_SYNCHRONIZATION", Kind: "ablation", Default: "1"},
	{Name: "CUDAPROF_KERNEL_MODE", Kind: "ablation", Default: "concurrent"},

	{Name: "CUDAPROF_SESSION", Kind: "launcher"},
	{Name: "CUDAPROF_TRANSPORT", Kind: "launcher"},
	{Name: "CUDAPROF_STREAM", Kind: "launcher"},
	// The launcher forwards explicit sampling overrides without pinning an
	// inherited value or replacing the mode-dependent native defaults.
	{Name: "CUDAPROF_GRAPH_NODE_SAMPLE_EVERY", Kind: "launcher"},
	{Name: "CUDAPROF_GRAPH_NODE_SAMPLE_WINDOW", Kind: "launcher"},

	{Name: "CUDAPROF_BUFFER_POOL", Kind: "budget", Default: "64", Capability: "buffer_count"},
	{Name: "CUDAPROF_PENDING_RECORDS", Kind: "budget", Default: "16384", Capability: "queue_capacity"},
	{Name: "CUDAPROF_ARGS_QUEUE", Kind: "budget", Default: "2048", Capability: "arg_queue"},
	{Name: "CUDAPROF_ARGS_LAUNCH_BYTES", Kind: "budget", Default: "4096", Capability: "arg_launch_bytes"},
	{Name: "CUDAPROF_ARGS_TOTAL_BYTES", Kind: "budget", Default: "67108864", Capability: "arg_total_bytes"},
	{Name: "CUDAPROF_DEVICE_BUFFER_MB", Kind: "budget", Default: "32"},
	{Name: "CUDAPROF_HW_TRACE_BUFFER_MB", Kind: "budget", Default: "0"},
	{Name: "CUDAPROF_MODULE_FILE_BYTES", Kind: "budget", Default: "16777216", Capability: "module_file_bytes"},
	{Name: "CUDAPROF_MODULE_TOTAL_BYTES", Kind: "budget", Default: "134217728", Capability: "module_total_bytes"},
	{Name: "CUDAPROF_PLAN_COPY_BYTES", Kind: "budget", Default: "1048576"},
	{Name: "CUDAPROF_PCSAMPLING_PERIOD", Kind: "budget", Default: "14", Capability: "pc_sampling_period"},
	{Name: "CUDAPROF_PCSAMPLING_HARDWARE_BYTES", Kind: "budget", Default: "536870912"},
	{Name: "CUDAPROF_PCSAMPLING_SCRATCH_BYTES", Kind: "budget", Default: "134217728"},
	{Name: "CUDAPROF_PCSAMPLING_PCS", Kind: "budget", Default: "65536"},
	{Name: "CUDAPROF_PCSAMPLING_TABLE_SLOTS", Kind: "budget", Default: "65536"},
	{Name: "CUDAPROF_PM_BUFFER_MB", Kind: "budget", Default: "128"},
	{Name: "CUDAPROF_PM_SAMPLING_INTERVAL_US", Kind: "budget", Default: "1000", Capability: "pm_sampling_interval_us"},
	{Name: "CUDAPROF_STREAM_TIMEOUT_MS", Kind: "budget", Default: "1000"},
	{Name: "CUDAPROF_FLUSH_INTERVAL_MS", Kind: "budget", Default: "0", Capability: "flush_interval_ms"},
	// record and stream honour an inherited CUDAPROF_WINDOW_MS when
	// --window-ms is not given, as their help says, and export the value in
	// force; capture exports its own. The default is capture's: none.
	{Name: "CUDAPROF_WINDOW_MS", Kind: "budget", Default: "0", Capability: "window_ms"},

	{Name: "CUDAPROF_ANNOTATE_GRAPHS", Kind: "switch", Policy: "pin", Default: "0"},
	// The agent reads API_ACTIVITY only when API_RECORDS is unset, and
	// only "0" changes anything; API_RECORDS's mode says what it did.
	{Name: "CUDAPROF_API_ACTIVITY", Kind: "switch", Policy: "refuse", Default: "1"},
	{Name: "CUDAPROF_API_RECORDS", Kind: "switch", Policy: "refuse", Default: "referenced", Capability: "api_record_mode", mode: agentAPIRecordMode},
	// Only all turns it on; another value is refused by the agent in a
	// failure record.
	{Name: "CUDAPROF_API_CALLBACKS", Kind: "switch", Policy: "pin", Default: "off", Capability: "api_callback_mode", Off: "off", Diagnostic: true, on: onIf("CUDAPROF_API_CALLBACKS", "all")},
	{Name: "CUDAPROF_ARGS", Kind: "switch", Policy: "pin", Default: "0", Capability: "arg_capture", Off: "off", on: onUnless("CUDAPROF_ARGS", "", "0", "off")},
	// Only cudaProfilerApi gates.
	{Name: "CUDAPROF_CAPTURE_RANGE", Kind: "switch", Policy: "refuse", Default: "none", Capability: "capture_range", Off: "none", on: onIf("CUDAPROF_CAPTURE_RANGE", "cudaProfilerApi")},
	{Name: "CUDAPROF_CRASH_TRACE", Kind: "switch", Policy: "refuse", Default: "0", Capability: "crash_trace", Off: "off", on: onIfPositive("CUDAPROF_CRASH_TRACE")},
	{Name: "CUDAPROF_DEPENDENCIES", Kind: "switch", Policy: "refuse", Default: "0", Capability: "dependencies", Off: "off", on: onIf("CUDAPROF_DEPENDENCIES", "1")},
	{Name: "CUDAPROF_OVERHEAD_COUNTERS", Kind: "switch", Policy: "pin", Default: "0"},
	{Name: "CUDAPROF_DIAG_TIMING", Kind: "switch", Policy: "pin", Default: "0", Capability: "diag_timing", Off: "off", on: onUnless("CUDAPROF_DIAG_TIMING", "", "0", "off")},
	{Name: "CUDAPROF_DORMANT", Kind: "switch", Policy: "pin", Default: "0", Capability: "dormant", Off: "off", on: onIf("CUDAPROF_DORMANT", "1")},
	// Only profiler-stop and exit-group change the finalizer.
	{Name: "CUDAPROF_DRIVER_ACTIVITY", Kind: "switch", Policy: "refuse", Default: "auto"},
	{Name: "CUDAPROF_FINALIZE", Kind: "switch", Policy: "refuse", Default: "exit", Capability: "finalize", Off: "exit", on: onIf("CUDAPROF_FINALIZE", "profiler-stop", "exit-group")},
	// The path of the file whose appearance finalizes the journal; 0 and
	// empty are off. capture exports the path under --finalize-request.
	{Name: "CUDAPROF_FINALIZE_REQUEST", Kind: "switch", Policy: "pin", Default: "0", Capability: "finalize_request", on: onUnless("CUDAPROF_FINALIZE_REQUEST", "", "0")},
	{Name: "CUDAPROF_GEMMS", Kind: "switch", Policy: "refuse", Default: "0", Capability: "gemms", Off: "off", on: onUnless("CUDAPROF_GEMMS", "0", "off")},
	{Name: "CUDAPROF_GRAPH_LIFECYCLE", Kind: "switch", Policy: "refuse", Default: "0", Capability: "graph_lifecycle", Off: "off", on: onIf("CUDAPROF_GRAPH_LIFECYCLE", "1")},
	// Default is graph (replay envelope); node mode or ablation exposes per-node kernel records.
	{Name: "CUDAPROF_GRAPH_TRACE", Kind: "switch", Policy: "refuse", Default: "graph", Capability: "graph_trace_mode", Off: "graph", on: func(env envLookup) bool {
		requested, _ := env("CUDAPROF_GRAPH_TRACE")
		ablation, _ := env("CUDAPROF_ABLATE_GRAPH_TRACE")
		every, _ := env("CUDAPROF_GRAPH_NODE_SAMPLE_EVERY")
		n, _ := strconv.ParseUint(every, 10, 64)
		return requested == "node" || requested == "node-sampled" || n > 1 || ablation == "0"
	}},
	{Name: "CUDAPROF_HOST_SAMPLE", Kind: "switch", Policy: "refuse", Default: "0", Capability: "host_sample", Off: "off", on: onIfPositive("CUDAPROF_HOST_SAMPLE")},
	// The agent reads the root only while it samples, and the refusal is
	// the only rule: it may not be inherited at all.
	{Name: "CUDAPROF_HOST_SAMPLE_ROOT", Kind: "switch", Policy: "refuse"},
	{Name: "CUDAPROF_HW_TRACE", Kind: "switch", Policy: "refuse", Default: "0", Capability: "hw_trace_requested", on: onUnless("CUDAPROF_HW_TRACE", "0", "off", "false")},
	{Name: "CUDAPROF_HW_TRACE_BIND_CTX_ON_DRAIN", Kind: "switch", Policy: "refuse", Default: "1"},
	{Name: "CUDAPROF_HW_TRACE_METHOD", Kind: "switch", Policy: "refuse", Default: "attr"},
	{Name: "CUDAPROF_MEMORY_POLICY", Kind: "switch", Policy: "pin", Default: "0", Capability: "memory_policy.requested", on: onIf("CUDAPROF_MEMORY_POLICY", "1")},
	{Name: "CUDAPROF_MEMORY_TIMELINE", Kind: "switch", Policy: "pin", Default: "0", Capability: "memory_timeline.requested", on: onIf("CUDAPROF_MEMORY_TIMELINE", "1")},
	// The value is the request directory capture prepared; record and
	// stream prepare none and export 0.
	{Name: "CUDAPROF_METRICS", Kind: "switch", Policy: "pin", Default: "0", on: onUnless("CUDAPROF_METRICS", "", "0", "off")},
	{Name: "CUDAPROF_MARKERS", Kind: "switch", Policy: "refuse", Default: "auto"},
	{Name: "CUDAPROF_MEMSETS", Kind: "switch", Policy: "pin", Default: "0", Capability: "memsets_requested", on: onIf("CUDAPROF_MEMSETS", "1")},
	{Name: "CUDAPROF_MODULES", Kind: "switch", Policy: "pin", Default: "0", Capability: "modules", Off: "off", on: onUnless("CUDAPROF_MODULES", "0", "off")},
	{Name: "CUDAPROF_PCSAMPLING", Kind: "switch", Policy: "refuse", Default: "0", Capability: "pc_sampling", Off: "off", on: onUnless("CUDAPROF_PCSAMPLING", "", "0", "off")},
	{Name: "CUDAPROF_PCSAMPLING_NO_FLUSH", Kind: "switch", Policy: "refuse", Default: "0"},
	{Name: "CUDAPROF_PM_METRICS", Kind: "switch", Policy: "refuse", Default: "default"},
	{Name: "CUDAPROF_PM_SAMPLING", Kind: "switch", Policy: "refuse", Default: "0", Capability: "pm_sampling", Off: "off", on: onUnless("CUDAPROF_PM_SAMPLING", "", "0", "off", "false")},
	// A launch plan is written on the target's calling thread and the skew
	// moves its allocations, so neither may reach a timed capture.
	{Name: "CUDAPROF_PLAN", Kind: "switch", Policy: "refuse", Default: "0", on: onIf("CUDAPROF_PLAN", "1")},
	{Name: "CUDAPROF_PLAN_SKEW", Kind: "switch", Policy: "refuse", Default: "0", on: onIfPositive("CUDAPROF_PLAN_SKEW")},
	{Name: "CUDAPROF_SIGTERM_RECHAIN", Kind: "switch", Policy: "pin", Default: "0"},
	{Name: "CUDAPROF_UNIFIED_MEMORY", Kind: "switch", Policy: "pin", Default: "0", Capability: "unified_memory.requested", on: onIf("CUDAPROF_UNIFIED_MEMORY", "1")},
}

// nativeKnobValue is one knob's entry in a receipt. Value is what the
// target's environment holds; Set is false when it holds nothing and the
// agent uses its own default. Source is "flag", "default" or, where a
// launcher documents that it honours one, "inherited" for a budget, and for
// the rest "launcher" (this launcher exported it), "inherited" (the
// caller's environment held it and the launcher left it) or "unset".
type nativeKnobValue struct {
	Value  string `json:"value"`
	Set    bool   `json:"set"`
	Source string `json:"source"`
	Policy string `json:"policy,omitempty"`
}

// nativeKnobReceipt states, for every knob, the value env gives the agent
// and where it came from. base is the environment the launcher started
// from, and sources says where each budget not at its default came from and
// which switches a flag set.
func nativeKnobReceipt(base, env []string, sources map[string]string) map[string]nativeKnobValue {
	r := make(map[string]nativeKnobValue, len(nativeKnobs))
	for _, k := range nativeKnobs {
		v := nativeKnobValue{Policy: k.Policy}
		v.Value, v.Set = lookupEnvOK(env, k.Name)
		was, inherited := lookupEnvOK(base, k.Name)
		s, flagged := sources[k.Name]
		switch {
		case k.Kind == "budget":
			v.Source = "default"
			if flagged {
				v.Source = s
			}
		case flagged && v.Set:
			v.Source = s
		case !v.Set:
			v.Source = "unset"
		case inherited && was == v.Value:
			v.Source = "inherited"
		default:
			v.Source = "launcher"
		}
		r[k.Name] = v
	}
	return r
}

// refuseInheritedSwitches returns an error naming every switch with policy
// "refuse" that the receipt shows inherited at a value other than its
// Default. Launchers call it before starting the target.
func refuseInheritedSwitches(receipt map[string]nativeKnobValue) error {
	var bad []string
	for _, k := range nativeKnobs {
		v := receipt[k.Name]
		if k.Policy == "refuse" && v.Source == "inherited" && v.Value != k.Default {
			want := "unset"
			if k.Default != "" {
				want = fmt.Sprintf("unset or %q", k.Default)
			}
			bad = append(bad, fmt.Sprintf("%s=%q (want %s)", k.Name, v.Value, want))
		}
	}
	if len(bad) > 0 {
		return fmt.Errorf("refusing inherited agent switches: %s; set them with the launcher's flags or unset them", strings.Join(bad, ", "))
	}
	return nil
}

// pinNativeSwitches exports each switch with policy "pin" that set does
// not name at its Default; set holds the values the launcher chose.
func pinNativeSwitches(env []string, set map[string]string) []string {
	for _, k := range nativeKnobs {
		if k.Policy != "pin" {
			continue
		}
		v, ok := set[k.Name]
		if !ok {
			v = k.Default
		}
		env = setCaptureEnv(env, k.Name, v)
	}
	return env
}

// pinNativeBudgets exports every budget: the value flags gives it, else
// the launcher's own default from defaults, else the agent's.
func pinNativeBudgets(env []string, flags, defaults map[string]string) []string {
	for _, k := range nativeKnobs {
		if k.Kind != "budget" {
			continue
		}
		v, ok := flags[k.Name]
		if !ok {
			v, ok = defaults[k.Name]
		}
		if !ok {
			v = k.Default
		}
		env = setCaptureEnv(env, k.Name, v)
	}
	return env
}

// nativeBudgetFlags are the budgets a caller can set, with their flags and
// the range the agent accepts.
var nativeBudgetFlags = []struct {
	flag, name string
	min, max   uint64
}{
	{"args-queue", "CUDAPROF_ARGS_QUEUE", 1, 65536},
	{"args-launch-bytes", "CUDAPROF_ARGS_LAUNCH_BYTES", 1, 32764},
	{"args-total-bytes", "CUDAPROF_ARGS_TOTAL_BYTES", 1, 1 << 40},
	{"buffer-pool", "CUDAPROF_BUFFER_POOL", 1, 256},
}

// parseNativeBudget checks a budget flag's value and stores it in flags.
func parseNativeBudget(flags map[string]string, flag, value string) error {
	for _, b := range nativeBudgetFlags {
		if b.flag != flag {
			continue
		}
		n, err := strconv.ParseUint(value, 10, 64)
		if err != nil || n < b.min || n > b.max {
			return fmt.Errorf("invalid --%s %q (%d to %d)", flag, value, b.min, b.max)
		}
		flags[b.name] = strconv.FormatUint(n, 10)
		return nil
	}
	return fmt.Errorf("unknown budget flag --%s", flag)
}

// checkNativeKnobs compares the receipt with the capability record the
// agent wrote and returns, naming the knob, each budget the agent reports
// at another value than the one exported and each switch the agent reports
// taking otherwise than the exported value asks. A budget mismatch is a
// value the agent refused or a launcher and agent that disagree on a
// default. A switch mismatch is a value the target's environment held that
// the launcher did not export: a command run through env, a wrapper script
// or the program itself setting it. The capability record is what the
// agent saw, so this catches the change whatever its route.
//
// A field the capability record lacks is not compared: an agent writes
// arg_queue only when argument capture was asked for, and an older one
// none of them. Likewise, a budget absent from an older receipt is not
// compared.
func checkNativeKnobs(receipt map[string]nativeKnobValue, capability json.RawMessage) []string {
	if len(receipt) == 0 || len(capability) == 0 {
		return nil
	}
	var c map[string]json.RawMessage
	if json.Unmarshal(capability, &c) != nil {
		return nil
	}
	env := func(name string) (string, bool) {
		v := receipt[name]
		return v.Value, v.Set
	}
	var bad []string
	for _, k := range nativeKnobs {
		if k.Capability == "" {
			continue
		}
		raw, ok := capabilityField(c, k.Capability)
		if !ok {
			continue
		}
		v, recorded := receipt[k.Name]
		exported := "unset"
		if v.Set {
			exported = strconv.Quote(v.Value)
		}
		if k.Kind == "budget" {
			if !recorded {
				continue
			}
			var got uint64
			if json.Unmarshal(raw, &got) != nil {
				bad = append(bad, fmt.Sprintf("%s: capability %s is %s", k.Name, k.Capability, raw))
				continue
			}
			want, err := strconv.ParseUint(v.Value, 10, 64)
			if !v.Set || err != nil || want != got {
				bad = append(bad, fmt.Sprintf("%s: exported %s, agent reports %s %d", k.Name, exported, k.Capability, got))
			}
			continue
		}
		var match bool
		switch {
		case k.mode != nil:
			var got string
			match = json.Unmarshal(raw, &got) == nil && got == k.mode(env)
		case k.Off != "":
			var got string
			match = json.Unmarshal(raw, &got) == nil && (got != k.Off) == k.on(env)
		default:
			var got bool
			match = json.Unmarshal(raw, &got) == nil && got == k.on(env)
		}
		if !match {
			bad = append(bad, fmt.Sprintf("%s: exported %s, agent reports %s %s", k.Name, exported, k.Capability, raw))
		}
	}
	sort.Strings(bad)
	return bad
}

// diagnosticKnobs names each diagnostic switch the capability record says
// the agent was asked for, whether or not it could provide it: a run that
// asked for a diagnostic is not a normal run either way.
func diagnosticKnobs(capability json.RawMessage) []string {
	var c map[string]json.RawMessage
	if len(capability) == 0 || json.Unmarshal(capability, &c) != nil {
		return nil
	}
	var on []string
	for _, k := range nativeKnobs {
		if !k.Diagnostic {
			continue
		}
		raw, ok := capabilityField(c, k.Capability)
		var got string
		if ok && json.Unmarshal(raw, &got) == nil && got != k.Off {
			on = append(on, fmt.Sprintf("%s (agent reports %s %q)", k.Name, k.Capability, got))
		}
	}
	return on
}

// diagnosticExports names each diagnostic switch the receipt exports on.
func diagnosticExports(receipt map[string]nativeKnobValue) []string {
	env := func(name string) (string, bool) {
		v := receipt[name]
		return v.Value, v.Set
	}
	var on []string
	for _, k := range nativeKnobs {
		if k.Diagnostic && k.on(env) {
			on = append(on, fmt.Sprintf("%s=%s (exported)", k.Name, receipt[k.Name].Value))
		}
	}
	return on
}

// capabilityField returns the field a dotted name names in a capability
// record.
func capabilityField(c map[string]json.RawMessage, name string) (json.RawMessage, bool) {
	first, rest, nested := strings.Cut(name, ".")
	raw, ok := c[first]
	if !ok || !nested {
		return raw, ok
	}
	var inner map[string]json.RawMessage
	if json.Unmarshal(raw, &inner) != nil {
		return nil, false
	}
	return capabilityField(inner, rest)
}

// lookupEnvOK is lookupEnv, reporting whether env holds key at all.
// flagSources marks every budget in flags as set by a flag.
func flagSources(flags map[string]string) map[string]string {
	s := make(map[string]string, len(flags))
	for k := range flags {
		s[k] = "flag"
	}
	return s
}

func lookupEnvOK(env []string, key string) (string, bool) {
	prefix := key + "="
	for _, item := range env {
		if v, ok := strings.CutPrefix(item, prefix); ok {
			return v, true
		}
	}
	return "", false
}
