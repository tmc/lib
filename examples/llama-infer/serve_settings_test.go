//go:build !tpu

package main

import (
	"bytes"
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/tmc/lib/examples/internal/continuousbatch"
	"github.com/tmc/lib/examples/internal/servesettings"
)

func TestSettingsServerRoutes(t *testing.T) {
	for _, token := range []string{"", "admin-secret"} {
		s := NewTelemetryServer(nil, Config{AdminToken: token})
		if s.continuousInitErr != nil {
			t.Fatal(s.continuousInitErr)
		}
		for _, path := range []string{"/debug/settings", "/debug/runtime", "/debug/config_dump"} {
			for _, supplied := range []string{"", "wrong", "admin-secret"} {
				r := httptest.NewRequest(http.MethodGet, path, nil)
				r.Header.Set("X-Llama-Admin-Token", supplied)
				w := httptest.NewRecorder()
				s.mux.ServeHTTP(w, r)
				want := http.StatusForbidden
				if token != "" && supplied == token {
					want = http.StatusOK
				}
				if w.Code != want {
					t.Fatalf("%s token=%q supplied=%q: status%d want%d", path, token, supplied, w.Code, want)
				}
				if strings.Contains(w.Body.String(), "admin-secret") {
					t.Fatalf("%s leaked admin token", path)
				}
			}
		}
		s.Close()
	}
}

func TestSettingsRequestDefaults(t *testing.T) {
	s := NewTelemetryServer(nil, Config{AdminToken: "secret"})
	defer s.Close()
	if got := s.requestMaxTokens(0); got != 64 {
		t.Fatalf("default=%d want64", got)
	}
	pinned := s.requestMaxTokens(0)
	result := s.settings.Apply(context.Background(), servesettings.Update{Layer: "admin", Version: "tokens-7", Values: map[string]any{"serve.default_max_tokens": 7}})
	if !result.ACK {
		t.Fatal(result.Error)
	}
	if pinned != 64 || s.requestMaxTokens(0) != 7 || s.requestMaxTokens(3) != 3 {
		t.Fatal("request defaults are not pinned or explicit limit changed")
	}
	generation := s.settings.Snapshot().Generation
	result = s.settings.Apply(context.Background(), servesettings.Update{Layer: "admin", Version: "bad-tokens", Values: map[string]any{"serve.default_max_tokens": 0}})
	if result.ACK || s.settings.Snapshot().Generation != generation || s.requestMaxTokens(0) != 7 {
		t.Fatal("rejected default changed live request settings")
	}
	if s.runtimeSchedulingTelemetry().SettingsGeneration != generation {
		t.Fatal("scheduling metadata did not report generation")
	}
}

func TestServingSettingsFlags(t *testing.T) {
	fs := flag.NewFlagSet("serving-settings", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	registerServingSettingsFlags(fs)
	for _, spec := range servesettings.Specs() {
		if spec.Flag == "" {
			continue
		}
		got := fs.Lookup(spec.Flag)
		if got == nil || got.DefValue != fmt.Sprint(spec.Default) {
			t.Errorf("flag %s = %v, want registry default %v", spec.Flag, got, spec.Default)
		}
	}
	if err := fs.Parse([]string{"-serve-prompt-rows-per-step=128", "-serve-max-active=16", "-serve-host-timing", "-serve-weight-dtype=fp8", "-admin-token=secret"}); err != nil {
		t.Fatal(err)
	}
	flags := map[string]string{}
	fs.Visit(func(f *flag.Flag) { flags[f.Name] = f.Value.String() })
	values, sources, err := servesettings.BootstrapValues(flags, func(name string) (string, bool) {
		if strings.HasPrefix(name, "LLAMA_SERVE_") {
			t.Fatalf("serving env lookup %s", name)
		}
		return "", false
	})
	if err != nil {
		t.Fatal(err)
	}
	m, err := servesettings.New(servesettings.Options{Bootstrap: values, BootstrapSources: sources})
	if err != nil {
		t.Fatal(err)
	}
	s := m.Snapshot()
	if s.Prefill.PromptRowsPerStep != 128 || s.Admission.MaxActive != 16 || !s.Tracing.HostTiming || s.Model.WeightDType != "fp8" || s.Server.AdminToken != "secret" {
		t.Fatal("flags did not populate typed snapshot")
	}
	if err := fs.Set("serve-max-active", "not-an-integer"); err == nil {
		t.Fatal("invalid integer accepted")
	}
}

func TestSettingsModelAwareAdmissionDefault(t *testing.T) {
	cfg := Llama3_8BConfig("checkpoint")
	cfg.MaxSeqLen = 8192
	m, err := newRuntimeSettings(cfg)
	if err != nil {
		t.Fatal(err)
	}
	want, err := effectiveServingSequences(cfg)
	if err != nil {
		t.Fatal(err)
	}
	if got := m.Snapshot().Admission.MaxActive; got != want {
		t.Fatalf("default max active %d, want physical default %d", got, want)
	}
	if m.Snapshot().Admission.MaxActive >= servingSequences {
		t.Fatal("fixture does not constrain the physical pool")
	}
}

func TestSettingsWeightDTypeMatchesPrecision(t *testing.T) {
	m, err := newRuntimeSettings(Config{Precision: "fp8"})
	if err != nil {
		t.Fatal(err)
	}
	if got := m.Snapshot().Model.WeightDType; got != "fp8" {
		t.Fatalf("weight dtype %s, want fp8", got)
	}
}

func TestSettingsRejectsAdmissionBeyondPhysicalPool(t *testing.T) {
	cfg := Llama3_8BConfig("checkpoint")
	cfg.MaxSeqLen = 16384
	server := NewTelemetryServer(nil, cfg)
	defer server.Close()
	if server.continuousInitErr != nil {
		t.Fatal(server.continuousInitErr)
	}
	capacity, err := effectiveServingSequences(cfg)
	if err != nil {
		t.Fatal(err)
	}
	if capacity >= servingSequences {
		t.Fatal("fixture does not constrain physical capacity")
	}
	before := server.settings.Snapshot()
	result := server.settings.Apply(context.Background(), servesettings.Update{Layer: "admin", Version: "too-many-slots", Values: map[string]any{"serve.max_active": servingSequences}})
	if result.ACK || server.settings.Snapshot() != before || !strings.Contains(result.Error, "slot capacity") {
		t.Fatalf("physical pool bound not enforced: %+v", result)
	}
}

type settingsTraceBackend struct{ tokens []continuousbatch.Token }

func (b *settingsTraceBackend) Prefill(context.Context, *continuousbatch.State) (continuousbatch.Token, error) {
	return b.tokens[0], nil
}
func (b *settingsTraceBackend) DecodeBatch(_ context.Context, states []*continuousbatch.State) []continuousbatch.Result {
	result := make([]continuousbatch.Result, len(states))
	for i, state := range states {
		result[i].Token = b.tokens[state.Generated]
	}
	return result
}
func (*settingsTraceBackend) Release(*continuousbatch.State) {}

func TestSettingsGenerationsSurviveHeldTokens(t *testing.T) {
	for _, tt := range []struct {
		name         string
		texts        []string
		stops        StopList
		wantText     string
		wantCount    int
		unknownSteps bool
	}{
		{"utf8", []string{"\xe2", "\x82", "\xac"}, nil, "€", 3, false},
		{"stop-prefix", []string{"b", "x", "z"}, StopList{"bye"}, "bx", 2, false},
		{"unknown-steps", []string{"\xe2", "\x82", "\xac"}, nil, "€", 0, true},
	} {
		t.Run(tt.name, func(t *testing.T) {
			backend := &settingsTraceBackend{}
			for i, text := range tt.texts {
				backend.tokens = append(backend.tokens, continuousbatch.Token{ID: int32(i + 1), Text: text, StepID: uint64(i + 10), SettingsGeneration: uint64(i + 7)})
				if tt.unknownSteps {
					backend.tokens[len(backend.tokens)-1].StepID = 0
				}
			}
			server := NewTelemetryServer(nil, Config{Name: "settings-trace"})
			var err error
			server.continuous, err = continuousbatch.New(backend, continuousbatch.Config{MaxActive: 1, MaxQueue: 1, TokenBuffer: 4})
			if err != nil {
				t.Fatal(err)
			}
			defer server.Close()
			body, _ := json.Marshal(ChatCompletionRequest{Prompt: "trace", MaxTokens: 3, Stream: true, Stop: tt.stops})
			response := httptest.NewRecorder()
			server.ServeHTTP(response, httptest.NewRequest(http.MethodPost, "/v1/completions", bytes.NewReader(body)))
			if response.Code != http.StatusOK {
				t.Fatal(response.Code, response.Body.String())
			}
			found := false
			for _, line := range strings.Split(response.Body.String(), "\n") {
				if !strings.HasPrefix(line, "data: ") || strings.Contains(line, "[DONE]") {
					continue
				}
				var chunk ChatCompletionChunk
				if err := json.Unmarshal([]byte(strings.TrimPrefix(line, "data: ")), &chunk); err != nil {
					t.Fatal(err)
				}
				if len(chunk.Choices) == 0 || chunk.Choices[0].Text == nil || *chunk.Choices[0].Text != tt.wantText {
					continue
				}
				found = true
				var wantGeneration uint64
				if tt.wantCount > 0 {
					wantGeneration = uint64(6 + tt.wantCount)
				}
				if len(chunk.TokenStepIDs) != tt.wantCount || len(chunk.TokenSettingsGenerations) != tt.wantCount || chunk.SettingsGeneration != wantGeneration {
					t.Fatalf("metadata %+v", chunk)
				}
				for i, generation := range chunk.TokenSettingsGenerations {
					if generation != uint64(i+7) || chunk.TokenStepIDs[i] != uint64(i+10) {
						t.Fatalf("token generations %v steps %v", chunk.TokenSettingsGenerations, chunk.TokenStepIDs)
					}
				}
			}
			if !found {
				t.Fatal("held tokens not emitted", response.Body.String())
			}
		})
	}
}

func TestSettingsInvalidPhysicalSlotsNACK(t *testing.T) {
	for _, slots := range []int{-1, 65} {
		cfg := Config{ServeSlots: slots}
		if _, err := newRuntimeSettings(cfg); err == nil {
			t.Fatalf("invalid physical slots %d accepted", slots)
		}
		server := NewTelemetryServer(nil, cfg)
		if server.continuousInitErr == nil || server.settings != nil {
			t.Fatalf("invalid slots %d did not stop startup", slots)
		}
		server.Close()
	}
}
func TestSettingsPhysicalSlotsBootstrap(t *testing.T) {
	manager, err := newRuntimeSettings(Config{ServeSlots: 8})
	if err != nil {
		t.Fatal(err)
	}
	if s := manager.Snapshot(); s.Model.ServeSlots != 8 || s.Admission.MaxActive != 8 {
		t.Fatalf("physical bootstrap not reflected: %+v", s.Admission)
	}
	result := manager.Apply(context.Background(), servesettings.Update{Layer: "admin", Version: "resize", Values: map[string]any{"serve.slots": 16}})
	if result.ACK || !strings.Contains(result.Error, "restart") {
		t.Fatalf("physical pool resized live: %+v", result)
	}
}

func TestSettingsRejectsBootstrapAdmissionBeyondPhysicalSlots(t *testing.T) {
	manager, err := servesettings.New(servesettings.Options{Bootstrap: map[string]any{"serve.slots": 8, "serve.max_active": 9}})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := newRuntimeSettings(Config{Settings: manager}); err == nil {
		t.Fatal("logical admission beyond supplied physical pool accepted")
	}
}

func TestDefaultServeSettingsMatchBaseline(t *testing.T) {
	s := defaultServeSettingsSnapshot()
	tests := []struct {
		name string
		got  any
		want any
	}{
		{"serve.max_alloc_rows", s.Model.MaxAllocRows, 512},
		{"serve.prompt_rows_per_step", s.Prefill.PromptRowsPerStep, 512},
		{"serve.prefill_rows", s.Prefill.ChunkRows, 512},
		{"serve.burst_prefill_tokens", s.Prefill.BurstPrefillTokens, 512},
		{"serve.untiled_prefill_attn", s.Prefill.UntiledAttention, false},
		{"serve.eager", s.Prefill.Eager, false},
		{"serve.pre_capture_graphs", s.Prefill.PreCaptureGraphs, false},
		{"serve.prefix_cache", s.Prefill.PrefixCache, false},
		{"serve.pageable_io", s.Prefill.PageableIO, false},
		{"serve.sync_detokenize", s.Prefill.SyncDetokenize, false},
		{"serve.batch_wait_ms", s.Scheduler.BatchWaitMS, float64(0)},
		{"serve.burst_coalesce_ms", s.Scheduler.BurstCoalesceMS, float64(0)},
		{"serve.step_budget_ms", s.Scheduler.StepBudgetMS, float64(0)},
		{"serve.step_budget_mult", s.Scheduler.StepBudgetMult, float64(0)},
		{"serve.green_decode_sms", s.Scheduler.GreenDecodeSMs, ""},
		{"serve.green_ignore_coscheduling", s.Scheduler.GreenIgnoreCoscheduling, false},
		{"serve.max_active", s.Admission.MaxActive, 64},
		{"serve.default_max_tokens", s.Admission.DefaultMaxTokens, 64},
		{"serve.weight_dtype", s.Model.WeightDType, "bf16"},
		{"serve.tensor_parallel", s.Model.TensorParallel, 1},
		{"serve.pd_roles", s.Model.PDRoles, "off"},
		{"serve.cublaslt_autotune", s.Compiler.CUBLASLtAutotune, true},
		{"serve.cublaslt_autotune_tolerance", s.Compiler.CUBLASLtAutotuneTolerance, false},
		{"serve.pdl", s.Compiler.PDL, false},
		{"serve.megakernel", s.Compiler.Megakernel, false},
		{"serve.megakernel_head", s.Compiler.MegakernelHead, false},
		{"serve.host_timing", s.Tracing.HostTiming, false},
		{"trace.iket_enabled", s.Tracing.IKETEnabled, false},
		{"trace.iket_substages", s.Tracing.IKETSubStages, false},
		{"trace.iket_gemm_timestamps", s.Tracing.IKETGEMMTimestamps, true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if tt.got != tt.want {
				t.Fatalf("%s = %v, want %v", tt.name, tt.got, tt.want)
			}
		})
	}
}

// TestSettingsMaxActiveFitsFreeMemory checks that a defaulted
// serve.max_active follows the slot count fitted to free memory, and that
// configured values past that count are refused.
func TestSettingsMaxActiveFitsFreeMemory(t *testing.T) {
	const gib = 1 << 30
	twoSlots := int64(2*4*gib + servingMemoryReserve + gib/2) // 4 GiB per slot at 131072
	supplied := func(active int) *servesettings.Manager {
		m, err := servesettings.New(servesettings.Options{Bootstrap: map[string]any{"serve.max_active": active}})
		if err != nil {
			t.Fatal(err)
		}
		return m
	}
	tests := []struct {
		name       string
		slots      int
		settings   *servesettings.Manager
		flags      map[string]string // command-line flags set
		free       int64
		wantActive int
		wantErr    string
	}{
		{name: "default, memory unknown", wantActive: 4},
		{name: "default fitted to free memory", free: twoSlots, wantActive: 2},
		{name: "supplied max_active fits", settings: supplied(2), free: twoSlots, wantActive: 2},
		{name: "supplied max_active past capacity", settings: supplied(4), free: twoSlots, wantErr: "serve.max_active 4 exceeds allocated slot capacity 2"},
		{name: "flag max_active fits", flags: map[string]string{"serve-max-active": "2"}, free: twoSlots, wantActive: 2},
		{name: "flag max_active past capacity", flags: map[string]string{"serve-max-active": "4"}, free: twoSlots, wantErr: "serve.max_active 4 exceeds allocated slot capacity 2"},
		{name: "serve slots past capacity", slots: 4, free: twoSlots, wantErr: "-serve-slots 4"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			oldFlags := flag.CommandLine
			flag.CommandLine = flag.NewFlagSet(tt.name, flag.ContinueOnError)
			t.Cleanup(func() { flag.CommandLine = oldFlags })
			registerServingSettingsFlags(flag.CommandLine)
			for name, value := range tt.flags {
				if err := flag.CommandLine.Set(name, value); err != nil {
					t.Fatal(err)
				}
			}
			cfg := Llama3_2_1BConfig("")
			cfg.MaxSeqLen, cfg.ServeSlots, cfg.Settings = 131072, tt.slots, tt.settings
			if tt.free != 0 {
				cfg.deviceMemory = []deviceMemory{{Free: tt.free, PerSlot: kvBytesPerSlot(cfg)}}
			}
			m, err := newRuntimeSettings(cfg)
			if tt.wantErr != "" {
				if err == nil || !strings.Contains(err.Error(), tt.wantErr) {
					t.Fatalf("newRuntimeSettings error = %v, want %q", err, tt.wantErr)
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			if got := m.Snapshot().Admission.MaxActive; got != tt.wantActive {
				t.Errorf("serve.max_active = %d, want %d", got, tt.wantActive)
			}
			if got, err := servingSlots(cfg); err != nil || got < tt.wantActive {
				t.Errorf("servingSlots = %d, %v; want at least %d", got, err, tt.wantActive)
			}
		})
	}
}
