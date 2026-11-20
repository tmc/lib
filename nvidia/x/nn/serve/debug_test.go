package serve_test

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/compile/hotswap"
	"github.com/tmc/lib/nvidia/x/compile/hotswap/httpapi"
	"github.com/tmc/lib/nvidia/x/host/receipt"
	"github.com/tmc/lib/nvidia/x/nn/serve"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/limiter"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/stallmap"
	"github.com/tmc/lib/nvidia/x/obs/diag/kernelcheck"
	"github.com/tmc/lib/nvidia/x/obs/iket"
)

type debugSwapService struct {
	httpapi.Service
	active atomic.Pointer[hotswap.State]
	cubin  []byte
}

func (s *debugSwapService) Err() error { return nil }

func (s *debugSwapService) PushWithAdmission(ctx context.Context, name string, source hotswap.Source, label string, admit hotswap.CandidateAdmission) (*hotswap.PushResult, error) {
	old := s.active.Load()
	image := s.cubin
	if source.Code == "damaged" {
		image = []byte("invalid ELF")
	}
	hash, err := admit(ctx, hotswap.AdmissionCandidate{Baseline: *old, Entry: source.Entry, CUBIN: image})
	if err != nil {
		return nil, fmt.Errorf("%w: %w", hotswap.ErrAdmission, err)
	}
	next := *old
	next.Name, next.Label, next.Entry = name, label, source.Entry
	next.Generation++
	next.Version++
	next.CUBINSHA256, next.ReceiptSHA256 = receipt.DigestBytes(image), hash
	if !s.active.CompareAndSwap(old, &next) {
		return nil, errors.New("active generation changed")
	}
	return &hotswap.PushResult{Report: hotswap.Report{Outcome: hotswap.OutcomeOK, Generation: next.Generation}}, nil
}

type debugGenerationEngine struct {
	state   *atomic.Pointer[hotswap.State]
	started chan<- struct{}
	resume  <-chan struct{}
}

func (e debugGenerationEngine) Generate(ctx context.Context, _ serve.ChatCompletionRequest, out chan<- string) error {
	version := e.state.Load().Generation
	if e.started != nil {
		select {
		case e.started <- struct{}{}:
		default:
		}
		select {
		case <-e.resume:
		case <-ctx.Done():
			return ctx.Err()
		}
	}
	select {
	case out <- "generation-" + strconv.FormatUint(version, 10):
		return nil
	case <-ctx.Done():
		return ctx.Err()
	}
}

func TestDebugRoutesOptIn(t *testing.T) {
	s := serve.New(nil, "test")
	request := func(mux http.Handler, method, path string) int {
		w := httptest.NewRecorder()
		mux.ServeHTTP(w, httptest.NewRequest(method, path, nil))
		return w.Code
	}
	for _, tc := range []struct{ method, path string }{
		{"GET", "/debug/gpuvis"}, {"POST", "/debug/hotswap"},
	} {
		if got := request(s.Handler(), tc.method, tc.path); got != http.StatusNotFound {
			t.Fatalf("disabled %s = %d", tc.path, got)
		}
	}
	legacy, err := httpapi.New(&debugSwapService{}, httpapi.Resources{})
	if err != nil {
		t.Fatal(err)
	}
	s.SetDebugHandlers(serve.DebugHandlers{
		GPUVis:  func(context.Context) (*serve.DebugSnapshot, error) { return nil, nil },
		HotSwap: legacy,
	})
	mux := s.Handler()
	if got := request(mux, "POST", "/debug/hotswap"); got != http.StatusNotFound {
		t.Fatalf("unguarded hot-swap = %d", got)
	}
	if got := request(mux, "GET", "/debug/gpuvis"); got != http.StatusServiceUnavailable {
		t.Fatalf("missing snapshot = %d", got)
	}
	if got := request(mux, "POST", "/debug/gpuvis"); got != http.StatusMethodNotAllowed {
		t.Fatalf("GPUVis POST = %d", got)
	}
}

func TestDebugServingAdmission(t *testing.T) {
	dir := filepath.Join("..", "..", "isa", "sass", "testdata", "roundtrip")
	cubin, err := kernelcheck.ReadCubin(filepath.Join(dir, "sm121a-roundtrip.cubin.hex"))
	if err != nil {
		t.Fatal(err)
	}
	listing, err := os.ReadFile(filepath.Join(dir, "sm121a-roundtrip.sass"))
	if err != nil {
		t.Fatal(err)
	}
	baseHash := receipt.DigestBytes([]byte("host test baseline image"))
	candHash := receipt.DigestBytes(cubin)
	good := makeDebugReceipt(t, baseHash, candHash, 1.25, receipt.Pass)
	regression := makeDebugReceipt(t, baseHash, candHash, 0.95, receipt.Fail)
	trusted := map[string]bool{receipt.DigestBytes(good): true, receipt.DigestBytes(regression): true}
	svc := &debugSwapService{cubin: cubin}
	svc.active.Store(&hotswap.State{Name: "add", Entry: "addk", Generation: 1, Version: 1, CUBINSHA256: baseHash})

	swap, err := httpapi.New(svc, httpapi.Resources{AdmissionGate: &httpapi.AdmissionGate{
		LaunchContract: func(_ context.Context, active hotswap.State) (receipt.LaunchContract, error) {
			if active.CUBINSHA256 != baseHash {
				return receipt.LaunchContract{}, errors.New("unexpected active CUBIN")
			}
			return kernelcheck.DefaultLaunchParams().LaunchContract(), nil
		},
		Authorize: func(_ context.Context, hash string) error {
			if trusted[hash] {
				return nil
			}
			return errors.New("receipt is not approved")
		},
		SASS: func(hash string) string {
			if hash == candHash {
				return string(listing)
			}
			return ""
		},
	}})
	if err != nil {
		t.Fatal(err)
	}

	started, resume := make(chan struct{}, 1), make(chan struct{})
	t.Cleanup(func() {
		select {
		case <-resume:
		default:
			close(resume)
		}
	})
	server := serve.New(debugGenerationEngine{state: &svc.active, started: started, resume: resume}, "test")
	server.SetDebugHandlers(serve.DebugHandlers{
		GPUVis: func(context.Context) (*serve.DebugSnapshot, error) {
			return &serve.DebugSnapshot{Active: svc.active.Load(), Timeline: &iket.GPUVisTimeline{},
				Limiter:  &limiter.Verdict{Kernel: "addk", Limiter: limiter.Issue},
				Stallmap: &stallmap.Map{Schema: stallmap.Schema, Kernel: "addk"}}, nil
		},
		HotSwap: swap,
	})
	mux := server.Handler()
	invoke := func(method, path, body string) *httptest.ResponseRecorder {
		w := httptest.NewRecorder()
		mux.ServeHTTP(w, httptest.NewRequest(method, path, strings.NewReader(body)))
		return w
	}
	infer := func() *httptest.ResponseRecorder {
		return invoke("POST", "/v1/chat/completions", `{"messages":[{"role":"user","content":"hello"}]}`)
	}

	result := make(chan *httptest.ResponseRecorder, 1)
	go func() { result <- infer() }()
	select {
	case <-started:
	case <-time.After(5 * time.Second):
		t.Fatal("in-flight request did not enter the engine")
	}

	for _, tc := range []struct {
		name, code string
		receipt    json.RawMessage
	}{
		{"missing", "valid", nil},
		{"bad image", "damaged", good},
		{"regression", "valid", regression},
		{"valid", "valid", good},
	} {
		t.Run(tc.name, func(t *testing.T) {
			body, err := json.Marshal(httpapi.Request{Name: "add", Label: tc.name, Source: hotswap.Source{Code: tc.code, Entry: "addk"}, Receipt: tc.receipt})
			if err != nil {
				t.Fatal(err)
			}
			w := invoke("POST", "/debug/hotswap", string(body))
			status, generation, sha := http.StatusUnprocessableEntity, uint64(1), ""
			if tc.name == "valid" {
				status, generation, sha = http.StatusOK, 2, receipt.DigestBytes(good)
			}
			var response httpapi.Response
			if err := json.Unmarshal(w.Body.Bytes(), &response); err != nil {
				t.Fatalf("hot-swap response %d %s: %v", w.Code, w.Body, err)
			}
			if w.Code != status || (response.Failure != nil) != (status != http.StatusOK) ||
				(response.Failure != nil && response.Failure.Code != "admission_rejected") {
				t.Fatalf("hot-swap response = %d %s, want %d", w.Code, w.Body, status)
			}

			w = invoke("GET", "/debug/gpuvis", "")
			var snapshot serve.DebugSnapshot
			if err := json.Unmarshal(w.Body.Bytes(), &snapshot); w.Code != http.StatusOK || err != nil {
				t.Fatalf("GPUVis response %d %s: %v", w.Code, w.Body, err)
			}
			if snapshot.Active == nil || snapshot.Active.Generation != generation || snapshot.Active.ReceiptSHA256 != sha ||
				snapshot.Timeline == nil || snapshot.Limiter == nil || snapshot.Stallmap == nil {
				t.Fatalf("GPUVis state = %+v, want generation %d receipt %s and diagnostics", snapshot.Active, generation, sha)
			}
		})
	}

	close(resume)
	first, second := <-result, infer()
	for i, w := range []*httptest.ResponseRecorder{first, second} {
		want := "generation-" + strconv.Itoa(i+1)
		if w.Code != http.StatusOK || !strings.Contains(w.Body.String(), want) {
			t.Errorf("request %d: got %d %s, want 200 and %s", i, w.Code, w.Body, want)
		}
	}
}

func makeDebugReceipt(t *testing.T, base, candidate string, speedup float64, v receipt.Verdict) []byte {
	t.Helper()
	launch := kernelcheck.DefaultLaunchParams().LaunchContract()
	correct := &receipt.Correctness{
		Workload: "vector_add_f32", Reference: "ieee754_float32_sum",
		Input:     receipt.InputSpec{Generator: "modular_linear_f32_v1", Seed: 1, N: 1024, DType: "f32"},
		Tolerance: receipt.Tolerance{Mode: receipt.ToleranceBitExact}, Verdict: receipt.Pass,
	}
	timing := &receipt.Timing{
		PersistenceReset: true, PostParity: &receipt.PostParity{Checked: 20, Passed: 20},
		N: 1024, Warmup: 10, Rounds: 20, Seed: 1, OrderRandomization: receipt.OrderInterleavedPCG64,
		BootstrapResamples: receipt.DefaultBootstrapResamples, BaselineMedianUs: 10, CandidateMedianUs: 10 / speedup,
		MedianSpeedup: speedup, CI95: [2]float64{speedup - .001, speedup + .001}, Threshold: 1.02,
		DeviceName: "test device", DriverVersion: "test driver", Verdict: v,
	}
	tool := receipt.DigestBytes([]byte("host test tool"))
	r := &receipt.Receipt{
		Format: receipt.FormatVersion, CreatedAt: "2026-11-26T00:00:00Z", Verdict: v, Scope: receipt.ScopeIsolatedKernel,
		Baseline:    receipt.KernelArtifact{SHA256: base, Kernel: "addk", Launch: launch},
		Candidate:   receipt.KernelArtifact{SHA256: candidate, Kernel: "addk", Launch: launch},
		Correctness: correct, Timing: timing,
		Checks: []receipt.Check{
			{Name: receipt.CheckStaticContract, DefinitionDigest: receipt.StaticContractGateDigest(), Tool: "test", ToolSHA256: tool, Verdict: receipt.Pass},
			{Name: receipt.CheckDeviceParity, DefinitionDigest: receipt.DeviceParityGateDigest(*correct), Tool: "test", ToolSHA256: tool, Verdict: receipt.Pass},
			{Name: receipt.CheckPairedTiming, DefinitionDigest: receipt.PairedTimingGateDigest(*timing), Tool: "test", ToolSHA256: tool, Verdict: v},
		},
	}
	data, err := r.MarshalIndent()
	if err != nil {
		t.Fatal(err)
	}
	return data
}

type unusedSGLangEngine struct{ serve.SGLangEngine }

func TestSGLangDebugSnapshot(t *testing.T) {
	s, err := serve.NewSGLangServer(unusedSGLangEngine{}, serve.SGLangConfig{
		ModelPath: "test", ContextLength: 8,
		Debug: serve.DebugHandlers{GPUVis: func(context.Context) (*serve.DebugSnapshot, error) {
			return &serve.DebugSnapshot{Timeline: &iket.GPUVisTimeline{}}, nil
		}},
	})
	if err != nil {
		t.Fatal(err)
	}
	w := httptest.NewRecorder()
	s.HTTP().ServeHTTP(w, httptest.NewRequest("GET", "/debug/gpuvis", nil))
	if w.Code != http.StatusOK || !strings.Contains(w.Body.String(), `"timeline"`) {
		t.Fatalf("debug response %d %s", w.Code, w.Body)
	}
}

func ExampleServer_SetDebugHandlers() {
	s := serve.New(nil, "example")
	s.SetDebugHandlers(serve.DebugHandlers{
		GPUVis: func(context.Context) (*serve.DebugSnapshot, error) {
			return &serve.DebugSnapshot{Timeline: &iket.GPUVisTimeline{}}, nil
		},
	})
	w := httptest.NewRecorder()
	s.Handler().ServeHTTP(w, httptest.NewRequest("GET", "/debug/gpuvis", nil))
	fmt.Println(w.Code)
	// Output: 200
}
