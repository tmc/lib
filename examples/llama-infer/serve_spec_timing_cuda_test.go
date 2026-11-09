//go:build linux && !tpu

package main

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/tmc/lib/examples/internal/continuousbatch"
	"github.com/tmc/lib/examples/internal/servesettings"
)

type specTimingCounts struct{ Drafted, Accepted, DecodeTokens, RequestSteps int }
type specTimingBackend struct {
	*serveBackend
	counts specTimingCounts
}

func (b *specTimingBackend) DecodeBatch(ctx context.Context, states []*continuousbatch.State) []continuousbatch.Result {
	drafted := 0
	if len(states) == 1 && b.step.runtimeSnapshot.Model.SpecNgram > 0 {
		b.mu.Lock()
		eligible := len(b.pending) == 0 && b.live == 1
		b.mu.Unlock()
		if seq, ok := states[0].KV.(serveSequence); ok && seq.spec != nil && eligible {
			drafted = len(seq.spec.draft(b.step.runtimeSnapshot.Model.SpecNgram, states[0].Position, b.step.cfg.MaxSeqLen, states[0].Limit-states[0].Generated))
		}
	}
	results := b.serveBackend.DecodeBatch(ctx, states)
	for _, r := range results {
		if r.Err != nil {
			continue
		}
		emitted := max(1, len(r.Tokens))
		b.counts.DecodeTokens += emitted
		b.counts.RequestSteps++
		if len(r.Tokens) > 0 {
			b.counts.Drafted += drafted
			b.counts.Accepted += len(r.Tokens) - 1
		}
	}
	return results
}

type specTimingRequest struct {
	Tokens  []int32
	Arrival []time.Time
}
type specTimingSample struct {
	Concurrency, K, Block, Order int
	Phase                        string
	Started, Ended               time.Time
	GPUStart, GPUEnd             string
	Requests                     []specTimingRequest
	MeanTPOTNS, TokensPerSecond  float64
	Counts                       specTimingCounts
}

func specTimingGPUState() (string, error) {
	state, err := exec.Command("nvidia-smi", "--query-gpu=index,uuid,memory.used,utilization.gpu,clocks.sm", "--format=csv").CombinedOutput()
	if err != nil {
		return string(state), err
	}
	owned := make(map[string]bool)
	for _, gpu := range []string{"0", "1"} {
		processes, err := exec.Command("nvidia-smi", "-i", gpu, "--query-compute-apps=pid", "--format=csv,noheader,nounits").CombinedOutput()
		if err != nil {
			return string(state), err
		}
		for _, line := range strings.Split(strings.TrimSpace(string(processes)), "\n") {
			if line == "" {
				continue
			}
			owned[gpu] = true
			pid, err := strconv.Atoi(strings.TrimSpace(line))
			if err != nil || gpu == "0" || pid != os.Getpid() {
				return string(state), fmt.Errorf("unexpected GPU%s compute process %q", gpu, line)
			}
		}
	}
	for _, line := range strings.Split(strings.TrimSpace(string(state)), "\n")[1:] {
		fields := strings.Split(line, ",")
		if len(fields) != 5 {
			return string(state), fmt.Errorf("malformed GPU state %q", line)
		}
		gpu := strings.TrimSpace(fields[0])
		util, err := strconv.ParseFloat(strings.TrimSpace(strings.TrimSuffix(strings.TrimSpace(fields[3]), "%")), 64)
		if err != nil || util > 5 && !owned[gpu] {
			return string(state), fmt.Errorf("unexplained GPU%s utilization %q", gpu, fields[3])
		}
	}
	return string(state), nil
}

func TestServeSpecTiming(t *testing.T) {
	if os.Getenv("LIB_CUDA_HARDWARE_TEST") != "1" || os.Getenv("LANE09_TIMING") != "1" {
		t.Skip("explicit dual-lock native timing")
	}
	if os.Getenv("LANE09_GPU1_HELD") == "" {
		t.Fatal("outer GPU1 lock receipt required")
	}
	output := os.Getenv("LANE09_TIMING_OUTPUT")
	if output == "" {
		t.Fatal("output path required")
	}
	cfg := Llama3_2_1BConfig(os.Getenv("LLAMA_MODEL_PATH"))
	cfg.Precision = "bf16"
	cfg.MaxSeqLen = 2048
	engine, err := GetOrCompileEngine(cfg)
	if err != nil {
		t.Fatal(err)
	}
	prompts := []string{
		"Summarize these sentences: The red fox walks home. The red fox walks home again. The red fox walks home every evening. Summary:",
		"Edit this code to add error checks. Keep unchanged lines verbatim:\nfunc copyAll(dst io.Writer, src io.Reader) error {\n _, err := io.Copy(dst, src)\n return err\n}\nEdited code:\n",
		"User: Repeat the phrase 'the small blue boat' ten times.\nAssistant: the small blue boat",
	}
	var samples []specTimingSample
	var snapshots []*servesettings.Snapshot
	save := func() {
		data, err := json.MarshalIndent(samples, "", "  ")
		if err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(output, data, 0600); err != nil {
			t.Fatal(err)
		}
		settings, err := json.MarshalIndent(snapshots, "", "  ")
		if err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(output+".settings.json", settings, 0600); err != nil {
			t.Fatal(err)
		}
	}
	for _, c := range []int{1, 4, 16} {
		backends := make(map[int]*specTimingBackend)
		schedulers := make(map[int]*continuousbatch.Scheduler)
		for _, k := range []int{0, 3} {
			manager, err := servesettings.New(servesettings.Options{Bootstrap: map[string]any{"serve.spec_ngram": k, "serve.weight_dtype": "bf16", "serve.cublaslt_autotune": false, "serve.max_active": c, "serve.prefix_cache": false}})
			if err != nil {
				t.Fatal(err)
			}
			snapshots = append(snapshots, manager.Snapshot())
			serverCfg := cfg
			serverCfg.Settings = manager
			raw, err := newServeBackend(engine, serverCfg, c)
			if err != nil {
				t.Fatal(err)
			}
			t.Cleanup(raw.Close)
			if err := raw.setSettings(manager); err != nil {
				t.Fatal(err)
			}
			observed := &specTimingBackend{serveBackend: raw}
			scheduler, err := continuousbatch.New(observed, continuousbatch.Config{MaxActive: c, MaxBatch: c, MaxQueue: c, TokenBuffer: 256, PrefillWorkers: c, BatchWait: time.Millisecond})
			if err != nil {
				t.Fatal(err)
			}
			t.Cleanup(func() { scheduler.Close() })
			backends[k] = observed
			schedulers[k] = scheduler
		}
		run := func(k, block, order int, phase string) {
			scheduler := schedulers[k]
			backend := backends[k]
			before := backend.counts
			sample := specTimingSample{Concurrency: c, K: k, Block: block, Order: order, Phase: phase, Requests: make([]specTimingRequest, c)}
			ctx, cancel := context.WithTimeout(context.Background(), 2*time.Minute)
			defer cancel()
			sample.GPUStart, err = specTimingGPUState()
			if err != nil {
				t.Fatal(err)
			}
			sample.Started = time.Now().Round(0)
			responses := make([]*continuousbatch.Response, c)
			for i := range c {
				response, err := scheduler.Submit(ctx, continuousbatch.Request{ID: fmt.Sprintf("%s-%d-%d-%d", phase, block, order, i), Prompt: prompts[(i+max(0, block))%len(prompts)], MaxTokens: 96, MinTokens: 96})
				if err != nil {
					t.Fatal(err)
				}
				responses[i] = response
			}
			var wg sync.WaitGroup
			errs := make(chan error, c)
			for i, response := range responses {
				wg.Add(1)
				go func() {
					defer wg.Done()
					for tok := range response.Tokens {
						sample.Requests[i].Tokens = append(sample.Requests[i].Tokens, tok.ID)
						sample.Requests[i].Arrival = append(sample.Requests[i].Arrival, time.Now().Round(0))
					}
					if err := <-response.Done; err != nil {
						errs <- err
					}
				}()
			}
			wg.Wait()
			sample.Ended = time.Now().Round(0)
			close(errs)
			for err := range errs {
				t.Fatal(err)
			}
			for _, r := range sample.Requests {
				if len(r.Tokens) != 96 {
					t.Fatalf("generated %d tokens, want96", len(r.Tokens))
				}
				sample.MeanTPOTNS += float64(r.Arrival[95].Sub(r.Arrival[0])) / 95 / float64(c)
			}
			sample.TokensPerSecond = float64(96*c) / sample.Ended.Sub(sample.Started).Seconds()
			sample.GPUEnd, err = specTimingGPUState()
			if err != nil {
				t.Fatal(err)
			}
			sample.Counts = specTimingCounts{Drafted: backend.counts.Drafted - before.Drafted, Accepted: backend.counts.Accepted - before.Accepted, DecodeTokens: backend.counts.DecodeTokens - before.DecodeTokens, RequestSteps: backend.counts.RequestSteps - before.RequestSteps}
			samples = append(samples, sample)
			save()
		}
		for warm := 0; warm < 3; warm++ {
			run(0, warm, 0, "warmup")
			run(3, warm, 1, "warmup")
		}
		// A/A and B/B establish same-arm repeatability before paired ABBA blocks.
		run(0, -1, 0, "aa")
		run(0, -1, 1, "aa")
		run(3, -1, 2, "aa")
		run(3, -1, 3, "aa")
		for block := 0; block < 20; block++ {
			for order, k := range []int{0, 3, 3, 0} {
				run(k, block, order, "abba")
			}
		}
		for _, k := range []int{0, 3} {
			if schedulers[k].Metrics().BatchSizes[c] == 0 {
				t.Fatalf("K=%d never reached decode batch %d", k, c)
			}
			if err := schedulers[k].Close(); err != nil {
				t.Fatal(err)
			}
			backends[k].Close()
		}
	}
	t.Logf("timing samples=%d; mean TPOT uses first-to-last arrival, not within-block gaps", len(samples))
}
