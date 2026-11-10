//go:build !tpu

package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"math"
	"net/http"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/tmc/lib/examples/internal/servesettings"
	"github.com/tmc/lib/nvidia/x/cudaotlp"
)

func newRuntimeSettings(cfg Config) (*servesettings.Manager, error) {
	slots, err := servingSlots(cfg)
	if err != nil {
		return nil, fmt.Errorf("configure serving slots: %w", err)
	}
	flightValues, err := flightBootstrapValues(cfg.FlightRecorder)
	if err != nil {
		return nil, err
	}
	if cfg.Settings != nil {
		// An existing manager owns its immutable startup fields. Contradictory
		// programmatic options require a new manager rather than being ignored.
		snap := cfg.Settings.Snapshot()
		current := map[string]any{"trace.flight_dir": snap.Compiler.FlightDir, "trace.flight_ring_slots": snap.Compiler.FlightRingSlots, "trace.flight_test_delay_step": snap.Compiler.FlightTestDelayStep, "trace.flight_test_delay_ns": snap.Compiler.FlightTestDelayNS, "trace.flight_reproducers": snap.Compiler.FlightReproducers, "trace.flight_reproducer_kv": snap.Compiler.FlightReproducerKV}
		for key, value := range flightValues {
			if current[key] != value {
				return nil, fmt.Errorf("%s contradicts settings startup snapshot", key)
			}
		}
		if active := cfg.Settings.Snapshot().Admission.MaxActive; active > slots {
			return nil, fmt.Errorf("serve.max_active %d exceeds allocated slot capacity %d", active, slots)
		}
		return cfg.Settings, nil
	}
	flags := make(map[string]string)
	flag.Visit(func(f *flag.Flag) { flags[f.Name] = f.Value.String() })
	values, sources, err := servesettings.BootstrapEnvironment(flags)
	if err != nil {
		return nil, fmt.Errorf("bootstrap serving settings: %w", err)
	}
	set := func(key string, value any) {
		values[key], sources[key] = value, "bootstrap_flag"
	}
	for key, value := range flightValues {
		set(key, value)
	}
	if cfg.ServeSlots != 0 {
		set("serve.slots", cfg.ServeSlots)
	}
	if override, ok := values["serve.slots"].(int); ok {
		cfg.ServeSlots = override
		slots, err = servingSlots(cfg)
		if err != nil {
			return nil, fmt.Errorf("configure serving slots: %w", err)
		}
	}
	// Programmatic server construction uses the same typed bootstrap path.
	for key, value := range map[string]string{"model.path": cfg.ModelPath, "model.precision": cfg.Precision, "server.http_addr": cfg.HTTPAddr, "mesh.peer_addr": cfg.PeerAddr, "mesh.node_key_path": cfg.NodeKeyPath, "mesh.peer_state_path": cfg.PeerStatePath, "cli.prompt": cfg.Prompt} {
		if value != "" {
			set(key, value)
		}
	}
	if cfg.Precision == "fp8" {
		if value, ok := values["serve.weight_dtype"]; ok && value != "fp8" {
			return nil, fmt.Errorf("serve.weight_dtype cannot select bf16 for fp8 model weights")
		}
		set("serve.weight_dtype", "fp8")
	}
	if cfg.ServeMode {
		set("server.serve_mode", true)
	}
	if cfg.FuseEGraph {
		set("compiler.fuse_egraph", true)
	}
	if cfg.MMapWeights {
		set("model.mmap_weights", true)
	}
	if cfg.AdminToken != "" {
		set("server.admin_token", cfg.AdminToken)
	}
	if cfg.SettingsFile != "" {
		set("server.settings_file", cfg.SettingsFile)
	}
	if cfg.ServeStepLogPath != "" {
		set("serve.step_log_path", cfg.ServeStepLogPath)
	}
	if cfg.TraceRequests.Enabled {
		set("trace.requests_enabled", true)
	}
	if cfg.TraceRequests.Token != "" {
		set("trace.requests_token", cfg.TraceRequests.Token)
	}
	if cfg.TraceRequests.Dir != "" {
		set("trace.requests_dir", cfg.TraceRequests.Dir)
	}
	if cfg.TraceRequests.MaxConcurrent > 0 {
		set("trace.requests_max_concurrent", cfg.TraceRequests.MaxConcurrent)
	}
	if cfg.TraceRequests.MaxStepsPerSecond > 0 {
		set("trace.requests_max_steps_per_sec", cfg.TraceRequests.MaxStepsPerSecond)
	}
	if cfg.ServeBurstPrefillTokens != 0 {
		set("serve.burst_prefill_tokens", cfg.ServeBurstPrefillTokens)
	}
	if cfg.MaxSeqLen > 0 {
		set("model.max_seq_len", cfg.MaxSeqLen)
		if _, ok := values["serve.default_max_tokens"]; !ok && cfg.MaxSeqLen < 64 {
			set("serve.default_max_tokens", cfg.MaxSeqLen)
		}
	}
	if _, ok := values["serve.max_active"]; !ok {
		set("serve.max_active", slots)
	}
	// Metal retains its existing gather window; Linux's default is zero.
	if _, ok := values["serve.batch_wait_ms"]; !ok && servingBatchWait != 0 {
		set("serve.batch_wait_ms", float64(servingBatchWait)/float64(time.Millisecond))
	}
	token, _ := values["server.admin_token"].(string)
	manager, err := servesettings.New(servesettings.Options{Bootstrap: values, BootstrapSources: sources, AdminToken: token, Transition: hostSettingsTransitionForCapacity(slots)})
	if err != nil {
		return nil, err
	}
	if active := manager.Snapshot().Admission.MaxActive; active > slots {
		return nil, fmt.Errorf("serve.max_active %d exceeds allocated slot capacity %d", active, slots)
	}
	return manager, nil
}

func hostSettingsTransitionForCapacity(slots int) servesettings.Transition {
	return func(ctx context.Context, prev, next *servesettings.Snapshot, activate func()) error {
		if next.Admission.MaxActive > slots {
			return fmt.Errorf("serve.max_active %d exceeds allocated slot capacity %d", next.Admission.MaxActive, slots)
		}
		return hostSettingsTransition(ctx, prev, next, activate)
	}
}

// hostSettingsTransition implements the settings supported by the common
// scheduler and request admission. CUDA installs its preparation transaction
// before requests or file updates can start.
func hostSettingsTransition(ctx context.Context, prev, next *servesettings.Snapshot, activate func()) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	p, n := prev.Prefill, next.Prefill
	p.Version, n.Version = "", ""
	p.PrefixCache = n.PrefixCache
	if p != n {
		return errors.New("prefill settings require a configurable CUDA backend")
	}
	t, u := prev.Tracing, next.Tracing
	t.Version, u.Version = "", ""
	if t != u {
		return errors.New("tracing settings require a configurable CUDA backend")
	}
	if next.Scheduler.StepBudgetMS != prev.Scheduler.StepBudgetMS || next.Scheduler.StepBudgetMult != prev.Scheduler.StepBudgetMult || next.Scheduler.DecodeBaseMS != prev.Scheduler.DecodeBaseMS || next.Scheduler.DecodeRowMS != prev.Scheduler.DecodeRowMS || next.Scheduler.PromptRowMS != prev.Scheduler.PromptRowMS || next.Tracing.StepLogPath != prev.Tracing.StepLogPath {
		return errors.New("step budget and step logs require a configurable CUDA backend")
	}
	if err := validateSamplingSettings(next); err != nil {
		return err
	}
	activate()
	return nil
}

func validateSamplingSettings(next *servesettings.Snapshot) error {
	if next.Sampling.DefaultTemperature != 0 || next.Sampling.DefaultTopK != 0 || next.Sampling.DefaultSeed != 0 {
		return errors.New("sampling defaults require a stochastic serving backend; this backend uses argmax")
	}
	return nil
}

func (s *TelemetryServer) startSettingsSource() {
	if s.settings == nil || s.settings.Snapshot().Server.SettingsFile == "" {
		return
	}
	ctx, cancel := context.WithCancel(context.Background())
	s.settingsCancel = cancel
	s.settingsDone = make(chan struct{})
	go func() {
		defer close(s.settingsDone)
		s.settings.Run(ctx, servesettings.FileSource{Path: s.settings.Snapshot().Server.SettingsFile, Interval: time.Second})
	}()
}

func (s *TelemetryServer) handleSettings(w http.ResponseWriter, r *http.Request) {
	if s.settings == nil {
		http.Error(w, "settings unavailable", http.StatusForbidden)
		return
	}
	s.settings.ServeHTTP(w, r)
}

// requestMaxTokens pins request defaults at admission; later updates affect
// only requests admitted after this one.
func (s *TelemetryServer) requestMaxTokens(requested int) int {
	if requested > 0 {
		return requested
	}
	if s.settings != nil {
		return s.settings.Snapshot().Admission.DefaultMaxTokens
	}
	return 64
}

// registerServingSettingsFlags uses the registry for names, types and defaults.
// Flags already owned by the command keep their existing registration.
func registerServingSettingsFlags(fs *flag.FlagSet) {
	for _, spec := range servesettings.Specs() {
		if spec.Flag == "" || fs.Lookup(spec.Flag) != nil {
			continue
		}
		fs.Var(&servingSettingsFlag{spec: spec, value: spec.Default}, spec.Flag, spec.Key+" ("+spec.Range+")")
	}
}

type servingSettingsFlag struct {
	spec  servesettings.Spec
	value any
}

func (v *servingSettingsFlag) String() string   { return fmt.Sprint(v.value) }
func (v *servingSettingsFlag) IsBoolFlag() bool { return v.spec.Type == "bool" }
func (v *servingSettingsFlag) Get() any         { return v.value }
func (v *servingSettingsFlag) Set(raw string) error {
	var value any
	var err error
	switch v.spec.Type {
	case "bool":
		value, err = strconv.ParseBool(raw)
	case "int":
		value, err = strconv.Atoi(raw)
	case "int64":
		if strings.HasSuffix(v.spec.Range, "duration flag") {
			var parsed map[string]any
			parsed, _, err = servesettings.BootstrapValues(map[string]string{v.spec.Flag: raw}, nil)
			value = parsed[v.spec.Key]
		} else {
			value, err = strconv.ParseInt(raw, 10, 64)
		}
	case "float64", "float32":
		value, err = strconv.ParseFloat(raw, 64)
	case "string":
		value = raw
	default:
		return fmt.Errorf("%s: unsupported flag type %s", v.spec.Key, v.spec.Type)
	}
	if err != nil {
		return fmt.Errorf("%s: invalid %s", v.spec.Key, v.spec.Type)
	}
	v.value = value
	return nil
}

var defaultServeSettingsSnapshot = sync.OnceValue(func() *servesettings.Snapshot {
	manager, err := servesettings.New(servesettings.Options{})
	if err != nil {
		panic("invalid default serving settings: " + err.Error())
	}
	return manager.Snapshot()
})

// flightBootstrapValues supplies only explicit startup options. Live tail policy
// remains owned by Tracing and is not changed by this compiler bootstrap seam.
func flightBootstrapValues(o serveFlightOptions) (map[string]any, error) {
	if o.TestDelayStep > math.MaxInt64 {
		return nil, fmt.Errorf("trace.flight_test_delay_step exceeds int64")
	}
	values := make(map[string]any)
	if o.Dir != "" {
		values["trace.flight_dir"] = o.Dir
	}
	if o.Ring != 0 {
		values["trace.flight_ring_slots"] = o.Ring
	}
	if o.TestDelayStep != 0 {
		values["trace.flight_test_delay_step"] = int64(o.TestDelayStep)
	}
	if o.TestDelay != 0 {
		values["trace.flight_test_delay_ns"] = int64(o.TestDelay)
	}
	if o.Reproducers {
		values["trace.flight_reproducers"] = true
	}
	if o.ReproducerKV != "" {
		values["trace.flight_reproducer_kv"] = o.ReproducerKV
	}
	return values, nil
}

// flightOptionsFromSettings activates the validated compiler startup snapshot.
// Non-registry recorder options keep their caller-owned defaults and values.
func flightOptionsFromSettings(snapshot *servesettings.Snapshot, base serveFlightOptions) (serveFlightOptions, error) {
	if snapshot == nil {
		return base, fmt.Errorf("flight recorder settings snapshot is nil")
	}
	if err := snapshot.Compiler.Validate(); err != nil {
		return base, err
	}
	base = base.withDefaults()
	c := snapshot.Compiler
	base.Dir, base.Ring = c.FlightDir, c.FlightRingSlots
	base.TestDelayStep, base.TestDelay = uint64(c.FlightTestDelayStep), time.Duration(c.FlightTestDelayNS)
	base.Reproducers, base.ReproducerKV = c.FlightReproducers, c.FlightReproducerKV

	// trace.baseline_sample_one_in_n samples step span export, which is
	// cheap, and defaults to every step. It does not set SampleEvery: a
	// healthy flight capture writes a bundle to the flight directory.
	t := snapshot.Tracing
	base.TTFTTarget = time.Duration(t.TailTTFTThresholdMS * float64(time.Millisecond))
	base.ITLTarget = time.Duration(t.TailITLThresholdMS * float64(time.Millisecond))
	sample, err := cudaotlp.ParseTraceSample(t.Sample)
	if err != nil {
		return base, err
	}
	if sample.Kind == cudaotlp.SampleTail {
		base.StepThreshold = sample.Threshold
	}
	base.ignoreErrors = !t.TailKeepOnError
	// Zero leaves the continuous target unbounded; the lane50 hard cap remains.
	base.eventBudget = 30000
	if t.ContinuousEventsPerMinute > 0 {
		base.eventBudget = min(base.eventBudget, t.ContinuousEventsPerMinute)
	}
	return base, nil
}

// validateFlightTracingUpdate refuses changes to a running recorder's immutable
// tail policy. Other tracing controls retain their own activation boundaries.
func validateFlightTracingUpdate(current, next *servesettings.Snapshot, enabled bool) error {
	if !enabled {
		return nil
	}
	if current == nil || next == nil {
		return fmt.Errorf("flight recorder tracing snapshot is nil")
	}
	before, after := current.Tracing, next.Tracing
	for _, change := range []struct {
		key     string
		changed bool
	}{
		{"trace.tail_keep_on_error", before.TailKeepOnError != after.TailKeepOnError},
		{"trace.tail_ttft_threshold_ms", before.TailTTFTThresholdMS != after.TailTTFTThresholdMS},
		{"trace.tail_itl_threshold_ms", before.TailITLThresholdMS != after.TailITLThresholdMS},
		{"trace.continuous_events_per_minute", before.ContinuousEventsPerMinute != after.ContinuousEventsPerMinute},
	} {
		if change.changed {
			return fmt.Errorf("%s requires restart while flight recording is active", change.key)
		}
	}
	return nil
}
