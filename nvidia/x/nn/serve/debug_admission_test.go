package serve_test

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"github.com/tmc/lib/nvidia/x/nn/serve"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/compile/hotswap"
	"github.com/tmc/lib/nvidia/x/compile/hotswap/httpapi"
	"github.com/tmc/lib/nvidia/x/host/receipt"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/limiter"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/stallmap"
	"github.com/tmc/lib/nvidia/x/obs/diag/kernelcheck"
	"github.com/tmc/lib/nvidia/x/obs/iket"
)

func TestDebugRoutesOptInWithAuthorization(t *testing.T) {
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
	if h, err := s.HandlerWithDebug(serve.DebugRoutes{
		Authorize: func(*http.Request) bool { return true },
		Admission: legacy,
	}); h != nil || err == nil {
		t.Fatal("unguarded hot-swap mounted")
	}
	mux, err := s.HandlerWithDebug(serve.DebugRoutes{
		Authorize: func(*http.Request) bool { return true },
		Snapshot:  func(context.Context) (*serve.DebugSnapshot, error) { return nil, nil },
	})
	if err != nil {
		t.Fatal(err)
	}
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

func TestDebugServingAdmissionWithAuthorization(t *testing.T) {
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

	stageRoutes, err := httpapi.New(svc, httpapi.Resources{QualifiedStagesOnly: true})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := serve.New(nil, "test").HandlerWithDebug(serve.DebugRoutes{
		Authorize: func(*http.Request) bool { return true },
		Admission: swap,
		Hotswap: http.HandlerFunc(func(http.ResponseWriter, *http.Request) {
			t.Fatal("unqualified legacy handler was called")
		}),
	}); err == nil {
		t.Fatal("unqualified legacy handler mounted beside guarded admission")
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
	mux, err := server.HandlerWithDebug(serve.DebugRoutes{
		Authorize: func(*http.Request) bool { return true },
		Snapshot: func(context.Context) (*serve.DebugSnapshot, error) {
			return &serve.DebugSnapshot{Active: svc.active.Load(), Timeline: &iket.GPUVisTimeline{},
				Limiter:  &limiter.Verdict{Kernel: "addk", Limiter: limiter.Issue},
				Stallmap: &stallmap.Map{Schema: stallmap.Schema, Kernel: "addk"}}, nil
		},
		Admission: swap,
		Hotswap:   stageRoutes,
	})
	if err != nil {
		t.Fatal(err)
	}
	invoke := func(method, path, body string) *httptest.ResponseRecorder {
		w := httptest.NewRecorder()
		mux.ServeHTTP(w, httptest.NewRequest(method, path, strings.NewReader(body)))
		return w
	}
	if w := invoke("POST", "/debug/hotswap/v1/err", "{}"); w.Code != http.StatusOK {
		t.Fatalf("qualified-stage status route returned %d", w.Code)
	}
	if w := invoke("POST", "/debug/hotswap/v1/push", "{}"); w.Code != http.StatusNotFound {
		t.Fatalf("qualified-stage subtree exposed kernel push: %d", w.Code)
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

func TestSGLangDebugSnapshotWithAuthorization(t *testing.T) {
	s, err := serve.NewSGLangServer(unusedSGLangEngine{}, serve.SGLangConfig{
		ModelPath: "test", ContextLength: 8,
		DebugRoutes: serve.DebugRoutes{Authorize: func(*http.Request) bool { return true }, Snapshot: func(context.Context) (*serve.DebugSnapshot, error) {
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

func ExampleDebugRoutes() {
	s := serve.New(nil, "example")
	h, err := s.HandlerWithDebug(serve.DebugRoutes{
		Authorize: func(*http.Request) bool { return true },
		Snapshot: func(context.Context) (*serve.DebugSnapshot, error) {
			return &serve.DebugSnapshot{Timeline: &iket.GPUVisTimeline{}}, nil
		},
	})
	if err != nil {
		panic(err)
	}
	w := httptest.NewRecorder()
	h.ServeHTTP(w, httptest.NewRequest("GET", "/debug/gpuvis", nil))
	fmt.Println(w.Code)
	// Output: 200
}
