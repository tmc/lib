package servebenchcmd

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"testing"

	"github.com/tmc/lib/nvidia/x/cmd/internal/cmdwork"
	"time"

	"rsc.io/script"
	"rsc.io/script/scripttest"
)

func TestScript(t *testing.T) {
	bin := t.TempDir()
	parentBin := filepath.Join(bin, "cudaprof-parent")
	build := exec.Command("go", "build", "-o", parentBin, "../..")
	build.Env = cmdwork.Env(t, os.Environ())
	if out, err := build.CombinedOutput(); err != nil {
		t.Fatalf("build cudaprof: %v\n%s", err, out)
	}
	wrapper := "#!/bin/sh\nexec \"" + parentBin + "\" servebench \"$@\"\n"
	if err := os.WriteFile(filepath.Join(bin, "servebench"), []byte(wrapper), 0o755); err != nil {
		t.Fatal(err)
	}
	engine, env := scriptEngine(t, bin)
	scripttest.Test(t, context.Background(), engine, env, "testdata/script/*.txt")
}

// scriptEngine returns a script engine with the within command and an
// environment holding PATH, FAKE, the URL of a fake server, and MOCK, the
// URL of servebench mock servers.
func scriptEngine(t *testing.T, bin string) (*script.Engine, []string) {
	srv := httptest.NewServer(fakeServer())
	t.Cleanup(srv.Close)
	mock := httptest.NewServer(mockServers())
	t.Cleanup(mock.Close)
	cmds := scripttest.DefaultCmds()
	cmds["within"] = withinCmd()
	cmds["samples"] = samplesCmd()
	engine := &script.Engine{Cmds: cmds, Conds: scripttest.DefaultConds()}
	env := []string{
		"PATH=" + bin + string(os.PathListSeparator) + os.Getenv("PATH"),
		"FAKE=" + srv.URL,
		"MOCK=" + mock.URL,
	}
	return engine, env
}

// withinCmd checks that a number in a JSON file lies in a range:
//
//	within file.json points.0.summary.ttft.p50 0.18 0.30
func withinCmd() script.Cmd {
	return script.Command(
		script.CmdUsage{Summary: "check a JSON number is within [lo, hi]", Args: "file path lo hi"},
		func(s *script.State, args ...string) (script.WaitFunc, error) {
			if len(args) != 4 {
				return nil, script.ErrUsage
			}
			data, err := os.ReadFile(s.Path(args[0]))
			if err != nil {
				return nil, err
			}
			var v any
			if err := json.Unmarshal(data, &v); err != nil {
				return nil, err
			}
			for key := range strings.SplitSeq(args[1], ".") {
				switch x := v.(type) {
				case map[string]any:
					v = x[key]
				case []any:
					i, err := strconv.Atoi(key)
					if err != nil || i >= len(x) {
						return nil, fmt.Errorf("%s: bad index %q", args[1], key)
					}
					v = x[i]
				default:
					return nil, fmt.Errorf("%s: %q is not in an object or array", args[1], key)
				}
			}
			n, ok := v.(float64)
			if !ok {
				return nil, fmt.Errorf("%s = %v, not a number", args[1], v)
			}
			lo, err1 := strconv.ParseFloat(args[2], 64)
			hi, err2 := strconv.ParseFloat(args[3], 64)
			if err1 != nil || err2 != nil {
				return nil, script.ErrUsage
			}
			if n < lo || n > hi {
				return nil, fmt.Errorf("%s = %g, want within [%g, %g]", args[1], n, lo, hi)
			}
			s.Logf("%s = %g\n", args[1], n)
			return nil, nil
		})
}

// samplesCmd checks the GPU samples in a record. With -during it checks that
// at least one "during" sample fell inside a point's [Start, End] window.
// Otherwise args[1:] are the expected When labels, no sample may fall inside
// any point's [Start, End] window, and each point k must lie between samples
// 2*k ("before") and 2*k+1 ("after"):
//
//	samples file.json before after before after
//	samples file.json -during
func samplesCmd() script.Cmd {
	return script.Command(
		script.CmdUsage{Summary: "check GPU sample placement around point windows", Args: "file (-during | when...)"},
		func(s *script.State, args ...string) (script.WaitFunc, error) {
			if len(args) < 2 {
				return nil, script.ErrUsage
			}
			r, err := readRecord(s.Path(args[0]))
			if err != nil {
				return nil, err
			}
			if len(args) == 2 && args[1] == "-during" {
				for _, sm := range r.GPUSamples {
					if sm.When != "during" {
						continue
					}
					for _, p := range r.Points {
						if !sm.Time.Before(p.Start) && !sm.Time.After(p.End) {
							return nil, nil
						}
					}
				}
				return nil, fmt.Errorf("%s: no during sample inside a point window", args[0])
			}
			want := args[1:]
			var got []string
			for _, sm := range r.GPUSamples {
				got = append(got, sm.When)
			}
			if strings.Join(got, " ") != strings.Join(want, " ") {
				return nil, fmt.Errorf("%s: samples = %v, want %v", args[0], got, want)
			}
			for i, sm := range r.GPUSamples {
				for k, p := range r.Points {
					if !sm.Time.Before(p.Start) && !sm.Time.After(p.End) {
						return nil, fmt.Errorf("%s: sample %d (%s at %s) falls inside point %d window [%s, %s]",
							args[0], i, sm.When, sm.Time.Format(time.RFC3339Nano),
							k, p.Start.Format(time.RFC3339Nano), p.End.Format(time.RFC3339Nano))
					}
				}
			}
			if len(r.GPUSamples) == 2*len(r.Points) {
				for k, p := range r.Points {
					before, after := r.GPUSamples[2*k], r.GPUSamples[2*k+1]
					if !before.Time.Before(p.Start) {
						return nil, fmt.Errorf("%s: point %d before sample (%s) is not before start (%s)",
							args[0], k, before.Time.Format(time.RFC3339Nano), p.Start.Format(time.RFC3339Nano))
					}
					if !after.Time.After(p.End) {
						return nil, fmt.Errorf("%s: point %d after sample (%s) is not after end (%s)",
							args[0], k, after.Time.Format(time.RFC3339Nano), p.End.Format(time.RFC3339Nano))
					}
				}
			}
			return nil, nil
		})
}

// fakeServer serves /s/{spec}/v1/completions and /s/{spec}/v1/chat/completions.
// The spec is comma-separated key=value settings:
//
//	ttft=D    delay before the first text chunk (default 100ms)
//	itl=D     delay between text chunks (default 10ms)
//	role=1    send a role-only chunk immediately, as chat servers do
//	usage=N   report usage completion_tokens N (0: chunks sent; -1: omit)
//	short=N   stop N tokens before max_tokens
//	fail=K    answer every K'th request with 500
//	empty=1   send an empty-text chunk between text chunks
//	cache=P   serve vLLM prefix-cache counters at /s/{spec}/metrics, with
//	          P percent of each request's 100 queried tokens hit
//	metrics=A:B  serve testdata/metrics/A.txt at the odd scrapes of
//	          /s/{spec}/metrics and B.txt at the even ones, so that the
//	          scrapes around a point read A, then B
//	owned=X   serve /s/{spec}/v1/models with owned_by X
//
// Without cache or metrics, /s/{spec}/metrics is not found; without
// owned, /s/{spec}/v1/models is not found.
func fakeServer() http.Handler {
	var count atomic.Int64
	var (
		mu      sync.Mutex
		hits    = map[string]*[2]int{} // spec -> hits, queries
		scrapes = map[string]int{}     // spec -> /metrics requests
	)
	mux := http.NewServeMux()
	h := func(w http.ResponseWriter, r *http.Request) {
		spec := map[string]string{}
		for kv := range strings.SplitSeq(r.PathValue("spec"), ",") {
			k, v, _ := strings.Cut(kv, "=")
			spec[k] = v
		}
		dur := func(k string, def time.Duration) time.Duration {
			if d, err := time.ParseDuration(spec[k]); err == nil {
				return d
			}
			return def
		}
		num := func(k string) int {
			n, _ := strconv.Atoi(spec[k])
			return n
		}
		var req struct {
			MaxTokens int `json:"max_tokens"`
			Stream    bool
		}
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil || !req.Stream || req.MaxTokens <= 0 {
			http.Error(w, "bad request", http.StatusBadRequest)
			return
		}
		if k := num("fail"); k > 0 && count.Add(1)%int64(k) == 0 {
			http.Error(w, "injected failure", http.StatusInternalServerError)
			return
		}
		if pct, ok := spec["cache"]; ok {
			p, _ := strconv.Atoi(pct)
			mu.Lock()
			c := hits[r.PathValue("spec")]
			if c == nil {
				c = new([2]int)
				hits[r.PathValue("spec")] = c
			}
			c[0] += p
			c[1] += 100
			mu.Unlock()
		}
		chat := strings.HasSuffix(r.URL.Path, "/chat/completions")
		w.Header().Set("Content-Type", "text/event-stream")
		fl := w.(http.Flusher)
		send := func(v any) {
			b, _ := json.Marshal(v)
			fmt.Fprintf(w, "data: %s\n\n", b)
			fl.Flush()
		}
		text := func(s string) any {
			if chat {
				return map[string]any{"choices": []any{map[string]any{"delta": map[string]string{"content": s}}}}
			}
			return map[string]any{"choices": []any{map[string]any{"text": s}}}
		}
		if spec["role"] == "1" {
			send(map[string]any{"choices": []any{map[string]any{"delta": map[string]string{"role": "assistant"}}}})
		}
		n := req.MaxTokens - num("short")
		for i := range n {
			if i == 0 {
				time.Sleep(dur("ttft", 100*time.Millisecond))
			} else {
				time.Sleep(dur("itl", 10*time.Millisecond))
			}
			if spec["empty"] == "1" && i > 0 {
				send(text(""))
			}
			send(text(" tok"))
		}
		usage := n
		if u := num("usage"); u != 0 {
			usage = u
		}
		if usage >= 0 {
			send(map[string]any{"choices": []any{}, "usage": map[string]int{"prompt_tokens": 7, "completion_tokens": usage}})
		}
		fmt.Fprintf(w, "data: [DONE]\n\n")
		fl.Flush()
	}
	mux.HandleFunc("POST /s/{spec}/v1/completions", h)
	mux.HandleFunc("POST /s/{spec}/v1/chat/completions", h)
	mux.HandleFunc("GET /s/{spec}/version", func(w http.ResponseWriter, r *http.Request) {
		fmt.Fprintln(w, `{"version":"fake-1"}`)
	})
	mux.HandleFunc("GET /s/{spec}/metrics", func(w http.ResponseWriter, r *http.Request) {
		spec := r.PathValue("spec")
		settings := map[string]string{}
		for kv := range strings.SplitSeq(spec, ",") {
			k, v, _ := strings.Cut(kv, "=")
			settings[k] = v
		}
		mu.Lock()
		scrapes[spec]++
		odd := scrapes[spec]%2 == 1
		var c [2]int
		if p := hits[spec]; p != nil {
			c = *p
		}
		mu.Unlock()
		if files, ok := settings["metrics"]; ok {
			a, b, _ := strings.Cut(files, ":")
			name := b
			if odd {
				name = a
			}
			data, err := os.ReadFile(filepath.Join("testdata", "metrics", name+".txt"))
			if err != nil {
				http.Error(w, err.Error(), http.StatusInternalServerError)
				return
			}
			w.Write(data)
			return
		}
		if _, ok := settings["cache"]; !ok {
			http.NotFound(w, r)
			return
		}
		fmt.Fprintf(w, "# HELP vllm:prefix_cache_hits_total Prefix cache hits, in terms of number of cached tokens.\n")
		fmt.Fprintf(w, "# TYPE vllm:prefix_cache_hits_total counter\n")
		fmt.Fprintf(w, "vllm:prefix_cache_hits_total{engine=\"0\",model_name=\"m\"} %d\n", c[0])
		fmt.Fprintf(w, "vllm:prefix_cache_hits_created{engine=\"0\",model_name=\"m\"} 1.7e+09\n")
		fmt.Fprintf(w, "vllm:prefix_cache_queries_total{engine=\"0\",model_name=\"m\"} %d\n", c[1])
	})
	mux.HandleFunc("GET /s/{spec}/v1/models", func(w http.ResponseWriter, r *http.Request) {
		_, owner, ok := strings.Cut(r.PathValue("spec"), "owned=")
		if !ok {
			http.NotFound(w, r)
			return
		}
		owner, _, _ = strings.Cut(owner, ",")
		fmt.Fprintf(w, `{"object":"list","data":[{"id":"m","object":"model","owned_by":%q}]}`+"\n", owner)
	})
	return mux
}

// mockServers serves /m/{flags}/... from a servebench mock server started
// with the comma-separated flags, one server per distinct flags.
func mockServers() http.Handler {
	var (
		mu      sync.Mutex
		servers = map[string]http.Handler{}
	)
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		flags, rest, ok := strings.Cut(strings.TrimPrefix(r.URL.Path, "/m/"), "/")
		if !ok || !strings.HasPrefix(r.URL.Path, "/m/") {
			http.NotFound(w, r)
			return
		}
		mu.Lock()
		h := servers[flags]
		if h == nil {
			var args []string
			if flags != "-" {
				args = strings.Split(flags, ",")
			}
			c, err := parseMockFlags(args, io.Discard)
			if err != nil {
				mu.Unlock()
				http.Error(w, err.Error(), http.StatusInternalServerError)
				return
			}
			h = newMockServer(c)
			servers[flags] = h
		}
		mu.Unlock()
		r2 := r.Clone(r.Context())
		r2.URL.Path = "/" + rest
		h.ServeHTTP(w, r2)
	})
}
