package servesettings

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"
)

func newManager(t *testing.T, opts Options) *Manager {
	t.Helper()
	if opts.Transition == nil {
		opts.Transition = ImmediateTransition
	}
	m, err := New(opts)
	if err != nil {
		t.Fatal(err)
	}
	return m
}
func request(m *Manager, method, path, body, token string) *httptest.ResponseRecorder {
	r := httptest.NewRequest(method, path, strings.NewReader(body))
	r.Header.Set("X-Llama-Admin-Token", token)
	w := httptest.NewRecorder()
	m.ServeHTTP(w, r)
	return w
}
func resultFrom(t *testing.T, w *httptest.ResponseRecorder) Result {
	t.Helper()
	var r Result
	if err := json.Unmarshal(w.Body.Bytes(), &r); err != nil {
		t.Fatalf("decode result: %v: %s", err, w.Body.String())
	}
	return r
}

func TestLayerPrecedenceAndResourceVersions(t *testing.T) {
	m := newManager(t, Options{Bootstrap: map[string]any{"serve.burst_coalesce_ms": float64(1)}, BootstrapSources: map[string]string{"serve.burst_coalesce_ms": "bootstrap_env"}})
	apply := func(u Update) {
		t.Helper()
		r := m.Apply(context.Background(), u)
		if !r.ACK {
			t.Fatal(r.Error)
		}
	}
	if m.Snapshot().Sources["serve.burst_coalesce_ms"] != "bootstrap_env" {
		t.Fatal("bootstrap provenance missing")
	}
	apply(Update{Layer: "file", Version: "f1", Replace: true, Values: map[string]any{"serve.burst_coalesce_ms": float64(2)}})
	apply(Update{Layer: "admin", Version: "a1", Values: map[string]any{"serve.burst_coalesce_ms": float64(3)}})
	apply(Update{Layer: "file", Version: "f2", Replace: true, Values: map[string]any{"serve.burst_coalesce_ms": float64(4)}})
	if got := m.Snapshot(); got.Scheduler.BurstCoalesceMS != 3 || got.Sources["serve.burst_coalesce_ms"] != "admin" {
		t.Fatalf("admin precedence: %+v", got.Scheduler)
	}
	apply(Update{Layer: "admin", Version: "a2", Values: map[string]any{"serve.burst_coalesce_ms": nil}})
	if got := m.Snapshot(); got.Scheduler.BurstCoalesceMS != 4 || got.Sources["serve.burst_coalesce_ms"] != "file" {
		t.Fatal("delete did not reveal file layer")
	}
	apply(Update{Layer: "file", Version: "f3", Replace: true, Values: map[string]any{}})
	if got := m.Snapshot(); got.Scheduler.BurstCoalesceMS != 1 || got.Scheduler.Version != "f3" || got.Sources["serve.burst_coalesce_ms"] != "bootstrap_env" {
		t.Fatal("empty file replacement lost provenance/version")
	}
	dump := m.ConfigDump()
	if dump.Resources["scheduler"].Version != "f3" || dump.Resources["scheduler"].ActivationGeneration != m.Snapshot().Generation {
		t.Fatal("removed field resource status stale")
	}
	runtime := m.Runtime()
	if len(runtime["layers"].(map[string]map[string]any)) != 4 {
		t.Fatal("four layers missing")
	}
}

func TestACKNACKAcrossSources(t *testing.T) {
	for _, source := range []string{"admin", "file", "inprocess"} {
		t.Run(source, func(t *testing.T) {
			m := newManager(t, Options{AdminToken: "control-secret"})
			apply := func(values map[string]any, version string) Result {
				t.Helper()
				switch source {
				case "admin":
					b, _ := json.Marshal(values)
					w := request(m, http.MethodPatch, "/debug/settings", string(b), "control-secret")
					return resultFrom(t, w)
				case "file":
					path := filepath.Join(t.TempDir(), "settings.json")
					b, _ := json.Marshal(values)
					if err := os.WriteFile(path, b, 0600); err != nil {
						t.Fatal(err)
					}
					ctx, cancel := context.WithCancel(context.Background())
					defer cancel()
					u := <-(FileSource{Path: path}).Watch(ctx)
					return m.Apply(ctx, u)
				default:
					updates := make(chan Update, 1)
					reply := make(chan Result, 1)
					updates <- Update{Layer: "admin", Version: version, Values: values, Reply: reply}
					close(updates)
					m.Run(context.Background(), InProcessSource{Updates: updates})
					return <-reply
				}
			}
			good := apply(map[string]any{"serve.burst_coalesce_ms": float64(2)}, "good")
			if !good.ACK {
				t.Fatal(good.Error)
			}
			prev := m.Snapshot()
			for _, tt := range []struct {
				name   string
				values map[string]any
			}{
				{"range", map[string]any{"serve.burst_coalesce_ms": float64(-1), "serve.default_max_tokens": int(32)}},
				{"restart", map[string]any{"model.path": "new-model"}},
				{"cross-resource", map[string]any{"serve.prefill_rows": int(1024), "serve.burst_prefill_tokens": int(512)}},
				{"alloc-cap", map[string]any{"serve.burst_prefill_tokens": int(2048)}},
				{"fit", map[string]any{"serve.step_budget_mult": float64(1.3)}},
			} {
				t.Run(tt.name, func(t *testing.T) {
					r := apply(tt.values, "bad")
					if r.ACK || r.Error == "" {
						t.Fatalf("unexpected ACK %+v", r)
					}
					if m.Snapshot() != prev || r.Generation != prev.Generation {
						t.Fatal("NACK changed live snapshot")
					}
					d := m.ConfigDump()
					if d.LastNACK == nil || d.NACKCount == 0 {
						t.Fatal("NACK status missing")
					}
					for key := range tt.values {
						resource := ResourceForKey(key)
						if resource != "" && d.Resources[resource].LastNACK == nil {
							t.Fatalf("resource %s NACK missing", resource)
						}
					}
				})
			}
		})
	}
}

func TestFailedWarmingKeepsPreviousSnapshot(t *testing.T) {
	m := newManager(t, Options{Bootstrap: map[string]any{"serve.max_alloc_rows": 2048}})
	m.SetTransition(func(ctx context.Context, p, n *Snapshot, activate func()) error { return errors.New("capture failed") })
	prev := m.Snapshot()
	r := m.Apply(context.Background(), Update{Layer: "admin", Version: "wide", Values: map[string]any{"serve.burst_prefill_tokens": 2048}})
	if r.ACK || m.Snapshot() != prev || !strings.Contains(r.Error, "capture failed") {
		t.Fatalf("failed warming changed live state: %+v", r)
	}
	st := m.ConfigDump().Resources["prefill"]
	if st.LastNACK == nil || st.LastNACK.Version != "wide" || st.ACKCount != 0 || st.NACKCount != 1 {
		t.Fatalf("bad warm NACK metadata %+v", st)
	}
}

func TestWarmingBeforeActivation(t *testing.T) {
	m := newManager(t, Options{Bootstrap: map[string]any{"serve.max_alloc_rows": 2048}})
	prev := m.Snapshot()
	prepared := false
	m.SetTransition(func(ctx context.Context, p, n *Snapshot, activate func()) error {
		if m.Snapshot() != prev {
			t.Fatal("published before warm")
		}
		prepared = true
		activate()
		if m.Snapshot() != n {
			t.Fatal("not activated at boundary")
		}
		return nil
	})
	r := m.Apply(context.Background(), Update{Layer: "admin", Version: "warm", Values: map[string]any{"serve.burst_prefill_tokens": 2048}})
	if !prepared || !r.ACK || m.Snapshot().ActivationGeneration != r.Generation || m.Snapshot().WarmDurationMS < 0 {
		t.Fatalf("bad activation %+v", r)
	}
}

func TestSnapshotConsistentDuringStep(t *testing.T) {
	m := newManager(t, Options{})
	start := make(chan *Snapshot)
	resume := make(chan struct{})
	done := make(chan *Snapshot)
	go func() {
		step := m.Snapshot()
		start <- step
		<-resume
		if step.Scheduler.BurstCoalesceMS != 0 {
			panic("immutable snapshot changed")
		}
		done <- step
	}()
	step := <-start
	r := m.Apply(context.Background(), Update{Layer: "admin", Version: "next", Values: map[string]any{"serve.burst_coalesce_ms": 3}})
	if !r.ACK {
		t.Fatal(r.Error)
	}
	close(resume)
	got := <-done
	if got.Generation != step.Generation || got.Generation == m.Snapshot().Generation {
		t.Fatal("step mixed generations")
	}
}

func TestHTTPTokenAndSecretRedaction(t *testing.T) {
	for _, token := range []string{"", "wrong"} {
		m := newManager(t, Options{AdminToken: "admin-secret"})
		for _, path := range []string{"/debug/settings", "/debug/runtime", "/debug/config_dump"} {
			if w := request(m, http.MethodGet, path, "", token); w.Code != http.StatusForbidden {
				t.Fatalf("%s token %q got %d", path, token, w.Code)
			}
		}
	}
	disabled := newManager(t, Options{})
	if w := request(disabled, http.MethodGet, "/debug/settings", "", ""); w.Code != http.StatusForbidden {
		t.Fatal("unset token enabled endpoint")
	}
	m := newManager(t, Options{AdminToken: "admin-secret", Bootstrap: map[string]any{"trace.requests_token": "trace-secret"}})
	if r := resultFrom(t, request(m, http.MethodPatch, "/debug/settings", `{"trace.requests_token":"new-secret"}`, "admin-secret")); !r.ACK {
		t.Fatal(r.Error)
	}
	m.SetTransition(func(ctx context.Context, p, n *Snapshot, activate func()) error {
		return errors.New("admin-secret trace-secret new-secret")
	})
	request(m, http.MethodPatch, "/debug/settings", `{"serve.burst_coalesce_ms":2}`, "admin-secret")
	for _, path := range []string{"/debug/settings", "/debug/runtime", "/debug/config_dump"} {
		w := request(m, http.MethodGet, path, "", "admin-secret")
		if w.Code != http.StatusOK {
			t.Fatal(w.Code)
		}
		for _, secret := range []string{"admin-secret", "trace-secret", "new-secret"} {
			if bytes.Contains(w.Body.Bytes(), []byte(secret)) {
				t.Fatalf("%s leaked %s", path, secret)
			}
		}
	}
}

func TestMalformedSourceNACK(t *testing.T) {
	m := newManager(t, Options{AdminToken: "secret"})
	prev := m.Snapshot()
	for _, body := range []string{`null`, `{"serve.burst_coalesce_ms":`, `{} {}`} {
		w := request(m, http.MethodPatch, "/debug/settings", body, "secret")
		if w.Code != 400 || resultFrom(t, w).ACK {
			t.Fatalf("accepted malformed body %q", body)
		}
	}
	path := filepath.Join(t.TempDir(), "settings.json")
	os.WriteFile(path, []byte("null"), 0600)
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	u := <-(FileSource{Path: path}).Watch(ctx)
	if r := m.Apply(ctx, u); r.ACK {
		t.Fatal("accepted null file")
	}
	if m.Snapshot() != prev || m.ConfigDump().NACKCount != 4 {
		t.Fatal("source NACKs did not preserve snapshot or counters")
	}
}

func TestBootstrapParsing(t *testing.T) {
	values, sources, err := BootstrapValues(map[string]string{"serve-burst-coalesce-ms": "3", "serve-max-alloc-rows": "2048", "serve-burst-prefill-tokens": "2048", "serve-eager": "true"}, func(k string) (string, bool) {
		if strings.HasPrefix(k, "LLAMA_SERVE_") {
			t.Fatalf("serving environment read: %s", k)
		}
		if k == "LLAMA_INFER_FP8_KV_SCALE" {
			return "2", true
		}
		return "", false
	})
	if err != nil {
		t.Fatal(err)
	}
	m := newManager(t, Options{Bootstrap: values, BootstrapSources: sources})
	snap := m.Snapshot()
	if snap.Prefill.BurstPrefillTokens != 2048 || !snap.Prefill.Eager || snap.Scheduler.BurstCoalesceMS != 3 || snap.Sources["serve.eager"] != "bootstrap_flag" || snap.Sources["kv.fp8_scale"] != "bootstrap_env" {
		t.Fatal("bootstrap parse/provenance failed")
	}
	if _, _, err := BootstrapValues(map[string]string{"serve-burst-prefill-tokens": "bad"}, nil); err == nil {
		t.Fatal("accepted invalid bootstrap")
	}
}

func TestInputValuesAreCopied(t *testing.T) {
	value := float64(2)
	m := newManager(t, Options{Bootstrap: map[string]any{"serve.burst_coalesce_ms": &value}})
	value = 9
	if m.Snapshot().Scheduler.BurstCoalesceMS != 2 {
		t.Fatal("bootstrap value retained caller pointer")
	}
	value = 3
	if r := m.Apply(context.Background(), Update{Layer: "admin", Version: "pointer", Values: map[string]any{"serve.burst_coalesce_ms": &value}}); !r.ACK {
		t.Fatal(r.Error)
	}
	value = 10
	if r := m.Apply(context.Background(), Update{Layer: "admin", Version: "other", Values: map[string]any{"serve.default_max_tokens": 32}}); !r.ACK {
		t.Fatal(r.Error)
	}
	if m.Snapshot().Scheduler.BurstCoalesceMS != 3 {
		t.Fatal("layer retained caller pointer")
	}
}

func TestConcurrentSnapshotReads(t *testing.T) {
	m := newManager(t, Options{})
	var wg sync.WaitGroup
	for range 4 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for range 100 {
				s := m.Snapshot()
				_ = s.Scheduler.BurstCoalesceMS
				_ = s.Generation
			}
		}()
	}
	for n := range 20 {
		r := m.Apply(context.Background(), Update{Layer: "admin", Version: fmt.Sprint(n), Values: map[string]any{"serve.burst_coalesce_ms": float64(n)}})
		if !r.ACK {
			t.Fatal(r.Error)
		}
	}
	wg.Wait()
}

func TestFileWatcherReplacement(t *testing.T) {
	m := newManager(t, Options{})
	path := filepath.Join(t.TempDir(), "settings.json")
	if err := os.WriteFile(path, []byte(`{"serve.burst_coalesce_ms":2}`), 0600); err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
	defer cancel()
	ch := (FileSource{Path: path, Interval: time.Millisecond}).Watch(ctx)
	u := <-ch
	if !m.Apply(ctx, u).ACK {
		t.Fatal("initial file rejected")
	}
	if err := os.WriteFile(path+".new", []byte(`{}`), 0600); err != nil {
		t.Fatal(err)
	}
	if err := os.Rename(path+".new", path); err != nil {
		t.Fatal(err)
	}
	select {
	case u = <-ch:
		if !m.Apply(ctx, u).ACK || m.Snapshot().Scheduler.BurstCoalesceMS != 0 {
			t.Fatal("empty replacement failed")
		}
	case <-ctx.Done():
		t.Fatal(ctx.Err())
	}
}

func Example() {
	m, _ := New(Options{Transition: ImmediateTransition})
	r := m.Apply(context.Background(), Update{Layer: "admin", Version: "v2", Values: map[string]any{"serve.burst_coalesce_ms": 2}})
	fmt.Println(r.ACK, m.Snapshot().Scheduler.BurstCoalesceMS)
	// Output: true 2
}
func ExampleBootstrapValues() {
	values, sources, _ := BootstrapValues(map[string]string{"serve-burst-coalesce-ms": "2"}, nil)
	fmt.Println(values["serve.burst_coalesce_ms"], sources["serve.burst_coalesce_ms"])
	// Output: 2 bootstrap_flag
}

func TestSourcesPreserveInt64Seed(t *testing.T) {
	const seed int64 = 9007199254740993
	m := newManager(t, Options{AdminToken: "secret"})
	w := request(m, http.MethodPatch, "/debug/settings", `{"sampling.default_seed":9007199254740993}`, "secret")
	if !resultFrom(t, w).ACK || m.Snapshot().Sampling.DefaultSeed != seed {
		t.Fatalf("admin rounded int64 seed: %s", w.Body.String())
	}
	m = newManager(t, Options{})
	path := filepath.Join(t.TempDir(), "settings.json")
	os.WriteFile(path, []byte(`{"sampling.default_seed":9007199254740993}`), 0600)
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	u := <-(FileSource{Path: path}).Watch(ctx)
	if !m.Apply(ctx, u).ACK || m.Snapshot().Sampling.DefaultSeed != seed {
		t.Fatal("file rounded int64 seed")
	}
}

func TestBootstrapServingFlags(t *testing.T) {
	for _, tt := range []struct {
		name       string
		flags      map[string]string
		wantBudget int
		wantIKET   bool
	}{
		{name: "defaults", wantBudget: 512},
		{name: "burst flag", flags: map[string]string{"serve-max-alloc-rows": "2048", "serve-burst-prefill-tokens": "2048"}, wantBudget: 2048},
		{name: "OTLP implies instrumentation", flags: map[string]string{"serve-iket-otlp-out": "trace.jsonl"}, wantBudget: 512, wantIKET: true},
		{name: "Perfetto implies instrumentation", flags: map[string]string{"serve-iket-perfetto-out": "trace.pftrace"}, wantBudget: 512, wantIKET: true},
		{name: "explicit off overrides Perfetto", flags: map[string]string{"serve-iket-perfetto-out": "trace.pftrace", "serve-iket": "false"}, wantBudget: 512},
		{name: "explicit disable", flags: map[string]string{"serve-iket-otlp-out": "trace.jsonl", "serve-iket": "false"}, wantBudget: 512},
	} {
		t.Run(tt.name, func(t *testing.T) {
			values, sources, err := BootstrapValues(tt.flags, func(k string) (string, bool) {
				if strings.HasPrefix(k, "LLAMA_SERVE_") {
					t.Fatalf("serving environment read: %s", k)
				}
				return "", false
			})
			if err != nil {
				t.Fatal(err)
			}
			m := newManager(t, Options{Bootstrap: values, BootstrapSources: sources})
			if snap := m.Snapshot(); snap.Prefill.BurstPrefillTokens != tt.wantBudget || snap.Tracing.IKETEnabled != tt.wantIKET {
				t.Fatalf("bootstrap mismatch %+v %+v", snap.Prefill, snap.Tracing)
			}
		})
	}
}

func TestBootstrapOTLPRequiresSubstages(t *testing.T) {
	values, sources, err := BootstrapValues(map[string]string{"serve-iket-otlp-out": "trace.jsonl", "serve-iket-substages": "false"}, nil)
	if err != nil {
		t.Fatal(err)
	}
	m := newManager(t, Options{Bootstrap: values, BootstrapSources: sources})
	if !m.Snapshot().Tracing.IKETSubStages {
		t.Fatal("OTLP startup metadata omitted required substages")
	}
}

func TestServingRegistryFlagOnly(t *testing.T) {
	for _, spec := range Specs() {
		for _, env := range spec.Env {
			if strings.HasPrefix(env, "LLAMA_SERVE_") {
				t.Errorf("%s retains serving environment alias %s", spec.Key, env)
			}
		}
		if strings.HasPrefix(spec.Key, "serve.") || strings.HasPrefix(spec.Key, "trace.") || spec.Key == "server.admin_token" {
			if spec.Flag == "" {
				t.Errorf("%s has no bootstrap flag", spec.Key)
			}
			if len(spec.Env) != 0 {
				t.Errorf("%s retains serving environment inputs", spec.Key)
			}
		}
	}
}

func TestServingKnobsAtomic(t *testing.T) {
	m := newManager(t, Options{})
	values := map[string]any{"serve.prompt_rows_per_step": 128, "serve.max_active": 16, "serve.step_budget_ms": 14.0, "serve.cost_decode_base_ms": 10.75, "serve.cost_decode_row_ms": .035, "serve.cost_prompt_row_ms": .029, "serve.burst_coalesce_ms": 2.0}
	if r := m.Apply(context.Background(), Update{Layer: "admin", Version: "knobs", Values: values}); !r.ACK {
		t.Fatal(r.Error)
	}
	prev := m.Snapshot()
	if prev.Prefill.PromptRowsPerStep != 128 || prev.Admission.MaxActive != 16 || prev.Scheduler.StepBudgetMS != 14 || prev.Scheduler.BurstCoalesceMS != 2 {
		t.Fatal("live knobs did not activate together")
	}
	for _, tt := range []struct {
		name, key string
		value     any
	}{
		{"mixed capacity", "serve.prompt_rows_per_step", 513}, {"mixed minimum", "serve.prompt_rows_per_step", 0}, {"slot capacity", "serve.max_active", 65}, {"slot minimum", "serve.max_active", 0},
	} {
		t.Run(tt.name, func(t *testing.T) {
			if r := m.Apply(context.Background(), Update{Layer: "admin", Version: "bad", Values: map[string]any{tt.key: tt.value}}); r.ACK {
				t.Fatal("invalid knob accepted")
			}
			if m.Snapshot() != prev {
				t.Fatal("invalid knob replaced the snapshot")
			}
		})
	}
}

func TestDetokenizerModeRequiresRestart(t *testing.T) {
	m, err := New(Options{Transition: ImmediateTransition})
	if err != nil {
		t.Fatal(err)
	}
	prev := m.Snapshot()
	result := m.Apply(context.Background(), Update{Layer: "admin", Version: "sync-detok", Values: map[string]any{"serve.sync_detokenize": true}})
	if result.ACK || m.Snapshot() != prev || !strings.Contains(result.Error, "detokenizer worker") {
		t.Fatalf("update %+v changed worker lifetime", result)
	}
}

func TestRegistryDefaultsMatchBaseline(t *testing.T) {
	m := newManager(t, Options{})
	snap := m.Snapshot()
	specs := Specs()
	byKey := make(map[string]Spec, len(specs))
	for _, sp := range specs {
		byKey[sp.Key] = sp
	}
	tests := []struct {
		key  string
		want any
	}{
		{"serve.slots", 0},
		{"serve.spec_ngram", 0},
		{"serve.batch_wait_ms", float64(0)},
		{"serve.burst_coalesce_ms", float64(0)},
		{"serve.step_budget_ms", float64(0)},
		{"serve.step_budget_mult", float64(0)},
		{"serve.cost_decode_base_ms", float64(0)},
		{"serve.cost_decode_row_ms", float64(0)},
		{"serve.cost_prompt_row_ms", float64(0)},
		{"serve.admission_log", false},
		{"serve.green_decode_sms", ""},
		{"serve.green_ignore_coscheduling", false},
		{"serve.step_log_path", ""},
		{"serve.prompt_rows_per_step", 512},
		{"serve.prefill_rows", 512},
		{"serve.burst_prefill_tokens", 512},
		{"serve.untiled_prefill_attn", false},
		{"serve.eager", false},
		{"serve.pre_capture_graphs", false},
		{"serve.prefix_cache", false},
		{"serve.pageable_io", false},
		{"serve.sync_detokenize", false},
		{"serve.host_timing", false},
		{"serve.max_active", 64},
		{"serve.default_max_tokens", 64},
		{"trace.mode", ""},
		{"trace.sample", ""},
		{"trace.out", ""},
		{"trace.telemetry", false},
		{"trace.requests_enabled", false},
		{"trace.requests_token", ""},
		{"trace.requests_dir", "llama-traces"},
		{"trace.requests_max_concurrent", 1},
		{"trace.requests_max_steps_per_sec", 20},
		{"trace.request_phases_out", ""},
		{"trace.request_phases_queue", 4096},
		{"trace.iket_all_warps", false},
		{"trace.iket_options", ""},
		{"trace.iket_enabled", false},
		{"trace.iket_substages", false},
		{"trace.iket_gemm_timestamps", true},
		{"trace.iket_otlp_out", ""},
		{"trace.iket_perfetto_out", ""},
		{"trace.tail_keep_on_error", true},
		{"trace.tail_ttft_threshold_ms", float64(0)},
		{"trace.tail_itl_threshold_ms", float64(0)},
		{"trace.baseline_sample_one_in_n", 1},
		{"trace.continuous_events_per_minute", 0},
		{"sampling.default_temperature", float64(0)},
		{"sampling.default_top_k", 0},
		{"sampling.default_seed", int64(0)},
		{"model.preset", "llama3.2-1b"},
		{"model.path", ""},
		{"model.precision", ""},
		{"model.dtype", ""},
		{"model.max_seq_len", 2048},
		{"model.mmap_weights", false},
		{"kv.fp8_enabled", false},
		{"kv.fp8_scale", float64(1)},
		{"kv.nvfp4_enabled", false},
		{"kv.paged_enabled", false},
		{"model.memory_plan", false},
		{"kv.paged_max_seqs", 4},
		{"kv.paged_prefix_cache", false},
		{"kv.prefix_eviction", "lru"},
		{"cli.mxfp4_enabled", false},
		{"server.http_addr", ""},
		{"server.admin_token", ""},
		{"server.settings_file", ""},
		{"server.serve_mode", false},
		{"mesh.peer_addr", ""},
		{"mesh.node_key_path", ""},
		{"mesh.peer_state_path", ""},
		{"cli.prompt", "The key to scalable AI architectures is"},
		{"cli.bench_mode", false},
		{"cli.bench_count", 10},
		{"cli.inferbench_spec", ""},
		{"cli.replay_descriptors", ""},
		{"cli.replay_reproducer", ""},
		{"cli.replay_runs", 20},
		{"cli.replay_test_delay_ns", int64(0)},
		{"server.gpuvis_retained_bundle", ""},
		{"server.serve_batch_argmax_manifest", ""},
		{"server.serve_batch_argmax_manifest_sha256", ""},
		{"server.serve_batch_argmax_optimizer_allowed_signers", ""},
		{"server.serve_batch_argmax_optimizer_authorization", ""},
		{"server.serve_batch_argmax_optimizer_principal", ""},
		{"server.serve_batch_argmax_optimizer_signature", ""},
		{"server.tp_gpuvis_profile_dir", ""},
		{"server.tp_gpuvis_publish", false},
		{"server.tp_gpuvis_publisher_config", ""},
		{"server.tp_gpuvis_window", int64(0)},
		{"server.cudaprof_finalize", ""},
		{"server.cudaprof_graph_lifecycle", ""},
		{"server.cudaprof_metrics", ""},
		{"server.cudaprof_pcsampling", ""},
		{"server.cudaprof_pm_sampling", ""},
		{"server.cudaprof_session", ""},
		{"server.cuda_visible_devices", ""},
		{"server.llama_gpuvis_token", ""},
		{"cli.mmap_pack", ""},
		{"server.serve_cert", ""},
		{"server.serve_cert_id", ""},
		{"serve.descriptors", false},
		{"serve.descriptor_log_path", ""},
		{"serve.descriptor_log_max_bytes", 256 << 20},
		{"serve.descriptor_log_keep", 4},
		{"serve.prefill_split_path", ""},
		{"sys.home_dir", ""},
		{"compiler.fuse_egraph", false},
		{"compiler.search_graphs", 100},
		{"compiler.search_depths", ""},
		{"compiler.kernel_report_path", ""},
		{"trace.cuda_perfetto_path", ""},
		{"compiler.startup_log_path", ""},
		{"cli.cuda_graph", false},
		{"cli.cudalayer", false},
		{"compiler.modelir_check", false},
		{"compiler.serve_physical_lines", false},
		{"compiler.serve_source_path", ""},
		{"serve.weight_dtype", "bf16"},
		{"trace.flight_dir", ""},
		{"trace.flight_ring_slots", 4},
		{"trace.flight_test_delay_step", int64(0)},
		{"trace.flight_test_delay_ns", int64(0)},
		{"trace.flight_reproducers", false},
		{"trace.flight_reproducer_kv", "prefill"},
		{"serve.tensor_parallel", 1},
		{"serve.pd_roles", "off"},
		{"trace.iket_ring_slots", 1},
		{"serve.cublaslt_autotune", true},
		{"serve.cublaslt_autotune_tolerance", false},
		{"serve.pdl", false},
		{"serve.megakernel", false},
		{"serve.megakernel_head", false},
		{"serve.fp8_exact", false},
		{"serve.tune_cache_dir", ""},
		{"serve.continual_autotune", false},
		{"serve.continual_autotune_out", ""},
		{"serve.step_plan", false},
		{"serve.logprobs", ""},
		{"serve.logprob_log_path", ""},
		{"serve.logprob_record_path", ""},
		{"cli.logprob_rescore", ""},
		{"cli.logprob_out", ""},
		{"cli.logprob_rescore_workers", 1},
		{"cli.logprob_plant", ""},
		{"serve.regime_reextract", false},
		{"serve.max_alloc_rows", 512},
		{"serve.spec_draft_path", ""},
		{"serve.spec_draft_k", 4},
		{"serve.prefill_chunk", 0},
		{"compiler.spec_draft_megakernel", true},
		{"compiler.fp8_spec_exact", "algo"},
	}
	if len(tests) != len(specs) {
		t.Fatalf("default table covers %d keys, registry has %d", len(tests), len(specs))
	}
	for _, tt := range tests {
		t.Run(tt.key, func(t *testing.T) {
			sp, ok := byKey[tt.key]
			if !ok {
				t.Fatalf("missing spec %s", tt.key)
			}
			if sp.Default != tt.want {
				t.Fatalf("%s spec default = %v (%T), want %v (%T)", tt.key, sp.Default, sp.Default, tt.want, tt.want)
			}
			if got := fieldValue(snap, sp); got != tt.want {
				t.Fatalf("%s snapshot value = %v (%T), want %v (%T)", tt.key, got, got, tt.want, tt.want)
			}
		})
	}
}

func TestMMapWeightsBootstrap(t *testing.T) {
	for _, tt := range []struct {
		name    string
		flags   map[string]string
		want    bool
		wantErr bool
	}{
		{name: "default off", want: false},
		{name: "flag on", flags: map[string]string{"mmap-weights": "true"}, want: true},
		{name: "tensor parallel", flags: map[string]string{"mmap-weights": "true", "serve-tp": "2"}, wantErr: true},
	} {
		t.Run(tt.name, func(t *testing.T) {
			// The setting is flag-only: an environment that names it
			// must not turn it on.
			values, sources, err := BootstrapValues(tt.flags, func(k string) (string, bool) {
				if strings.Contains(k, "MMAP") {
					return "1", true
				}
				return "", false
			})
			if err != nil {
				t.Fatal(err)
			}
			m, err := New(Options{Bootstrap: values, BootstrapSources: sources})
			if tt.wantErr {
				if err == nil {
					t.Fatal("mmap weights with tensor parallelism accepted")
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			if got := m.Snapshot().Model.MMapWeights; got != tt.want {
				t.Fatalf("MMapWeights = %t, want %t", got, tt.want)
			}
		})
	}
}

func TestPDRolesValues(t *testing.T) {
	for _, tt := range []struct {
		value string
		ok    bool
	}{{"off", true}, {"mixed2", true}, {"split", true}, {"dynamic", true}, {"1p1d", false}} {
		_, err := New(Options{Bootstrap: map[string]any{"serve.pd_roles": tt.value}})
		if (err == nil) != tt.ok {
			t.Errorf("serve.pd_roles=%q: error %v, want ok %v", tt.value, err, tt.ok)
		}
	}
}

func TestPrefixEvictionValues(t *testing.T) {
	for _, tt := range []struct {
		value string
		ok    bool
	}{{"lru", true}, {"branch-lru", true}, {"predicted-return", true}, {"mru", false}} {
		m, err := New(Options{Bootstrap: map[string]any{"kv.prefix_eviction": tt.value}})
		if (err == nil) != tt.ok {
			t.Errorf("kv.prefix_eviction=%q: error %v, want ok %v", tt.value, err, tt.ok)
		}
		if err == nil && m.Snapshot().Model.PrefixEviction != tt.value {
			t.Errorf("kv.prefix_eviction=%q: snapshot has %q", tt.value, m.Snapshot().Model.PrefixEviction)
		}
	}
}
