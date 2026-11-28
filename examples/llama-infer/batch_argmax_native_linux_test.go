//go:build linux && native && !tpu

package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"reflect"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/tmc/lib/examples/internal/continuousbatch"
	"github.com/tmc/lib/examples/internal/inferbench"
	"github.com/tmc/lib/nvidia/x/compile/hotswap"
	"github.com/tmc/lib/nvidia/x/cuda/cudatest"
	"github.com/tmc/lib/nvidia/x/cuda/lock"
	"github.com/tmc/lib/nvidia/x/host/receipt"
)

type nativeArgmaxStep struct {
	RequestID  string                      `json:"request_id"`
	Position   int                         `json:"position"`
	Prior      int32                       `json:"prior"`
	Token      int32                       `json:"token"`
	CacheOwner uint64                      `json:"kv_owner,omitempty"`
	Generation uint64                      `json:"kv_generation"`
	Identity   hotswap.StageLaunchIdentity `json:"identity"`
	cache      *SequenceKVCache
}

type nativeArgmaxTrace struct {
	*cudaServingBackend
	mu        sync.Mutex
	completed []hotswap.StageLaunchIdentity
	owners    nativeArgmaxOwners
	steps     []nativeArgmaxStep
	released  chan string
}

// nativeArgmaxOwners retains pointer keys for the life of one trace. The
// packet exposes only observations' ordinal identities.
type nativeArgmaxOwners map[*SequenceKVCache]uint64

func (owners *nativeArgmaxOwners) observe(cache *SequenceKVCache) uint64 {
	if *owners == nil {
		*owners = make(nativeArgmaxOwners)
	}
	id := (*owners)[cache]
	if id == 0 {
		id = uint64(len(*owners)) + 1
		(*owners)[cache] = id
	}
	return id
}

func (b *nativeArgmaxTrace) observe(id hotswap.StageLaunchIdentity) {
	b.mu.Lock()
	defer b.mu.Unlock()
	b.completed = append(b.completed, id)
}

func (b *nativeArgmaxTrace) DecodeBatch(ctx context.Context, states []*continuousbatch.State) []continuousbatch.Result {
	if len(states) != 1 {
		return batchError(make([]continuousbatch.Result, len(states)), errors.New("native Argmax control requires eager width one"))
	}
	s := states[0]
	row, ok := s.KV.(cudaSequenceState)
	if !ok || row.cache == nil || row.generation == 0 {
		return []continuousbatch.Result{{Err: errors.New("native Argmax request has no live CUDA KV row")}}
	}
	b.mu.Lock()
	before := len(b.completed)
	b.mu.Unlock()
	result := b.cudaServingBackend.DecodeBatch(ctx, states)
	if len(result) != 1 || result[0].Err != nil {
		return result
	}
	b.mu.Lock()
	defer b.mu.Unlock()
	if len(b.completed) != before+1 {
		return []continuousbatch.Result{{Err: errors.New("decode did not complete exactly one qualified stage invocation")}}
	}
	var owner uint64
	if b.owners != nil {
		owner = b.owners.observe(row.cache)
	}
	b.steps = append(b.steps, nativeArgmaxStep{CacheOwner: owner, RequestID: s.ID, Position: s.Position, Prior: s.Current,
		Token: result[0].Token.ID, Generation: row.generation, Identity: b.completed[before], cache: row.cache})
	return result
}

func (b *nativeArgmaxTrace) Release(s *continuousbatch.State) {
	b.cudaServingBackend.Release(s)
	b.released <- s.ID
}

// TestNativeBatchArgmaxServingContinuity runs only as a reviewed
// `go test -tags native -run '^TestNativeBatchArgmaxServingContinuity$'`
// dispatch under the inherited gpu-lock. The manifest, compiler input,
// reviewed receipt, checkpoint and independently supplied pin are operator
// inputs. The emitted evidence records observations from this invocation.
func TestNativeBatchArgmaxServingContinuity(t *testing.T) {
	runNativeBatchArgmaxServingContinuity(t, false)
}

// TestNativeBatchArgmaxOptimizerServingContinuity exercises the actual v2
// startup admission with independently pinned, signed deployment authority.
func TestNativeBatchArgmaxOptimizerServingContinuity(t *testing.T) {
	if os.Getenv("LLAMA_BATCH_ARGMAX_OPTIMIZER_NATIVE") != "1" {
		t.Skip("native optimizer qualification requires LLAMA_BATCH_ARGMAX_OPTIMIZER_NATIVE=1")
	}
	runNativeBatchArgmaxServingContinuity(t, true)
}

func runNativeBatchArgmaxServingContinuity(t *testing.T, optimizer bool) {
	t.Helper()
	if os.Getenv("HOTSWAP_PUBLIC_NATIVE") != "1" || os.Getenv("LLAMA_BATCH_ARGMAX_NATIVE") != "1" {
		t.Skip("native qualification not run: reviewed HOTSWAP_PUBLIC_NATIVE=1 and LLAMA_BATCH_ARGMAX_NATIVE=1 dispatch required")
	}
	model, manifest := os.Getenv("LLAMA_MODEL_PATH"), os.Getenv("LLAMA_BATCH_ARGMAX_MANIFEST")
	pin, root := os.Getenv("LLAMA_BATCH_ARGMAX_MANIFEST_SHA256"), os.Getenv("HOTSWAP_PUBLIC_ARTIFACTS")
	if model == "" || manifest == "" || pin == "" || root == "" {
		t.Skip("native qualification not run: external model, reviewed manifest, trusted manifest pin and retained artifact directory are required")
	}
	for _, path := range []string{model, manifest, root} {
		if !filepath.IsAbs(path) {
			t.Fatal("native BatchArgmax model, manifest and artifact paths must be absolute")
		}
	}
	if _, err := os.Stat(model); errors.Is(err, os.ErrNotExist) {
		t.Skip("native qualification not run: externally supplied model is unavailable")
	} else if err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(manifest); errors.Is(err, os.ErrNotExist) {
		t.Skip("native qualification not run: reviewed deployment manifest is unavailable")
	} else if err != nil {
		t.Fatal(err)
	}
	deployment, err := readBatchArgmaxDeployment(manifest, pin)
	if err != nil {
		t.Fatal(err)
	}
	for _, asset := range []struct{ name, path string }{
		{"host stage compiler", deployment.Compiler},
		{"CUDA toolkit headers", filepath.Join(deployment.Toolkit, "include", "cuda.h")},
		{"CUDA driver link stub", filepath.Join(deployment.Toolkit, "lib64", "stubs", "libcuda.so")},
	} {
		if _, err := os.Stat(asset.path); errors.Is(err, os.ErrNotExist) {
			t.Skipf("native qualification not run: %s is unavailable", asset.name)
		} else if err != nil {
			t.Fatal(err)
		}
	}

	modelPin := os.Getenv("LLAMA_BATCH_ARGMAX_CHECKPOINT_SHA256")
	sourcePin := os.Getenv("LLAMA_BATCH_ARGMAX_SOURCE_REVISION")
	devicePin := os.Getenv("LLAMA_BATCH_ARGMAX_DEVICE_UUID")
	if modelPin == "" || sourcePin == "" || devicePin == "" {
		t.Skip("native qualification not run: external checkpoint, source revision and assigned CUDA UUID pins are required")
	}
	source, err := exec.CommandContext(t.Context(), "git", "rev-parse", "HEAD").Output()
	if err != nil || strings.TrimSpace(string(source)) != sourcePin {
		t.Fatalf("source checkout does not match reviewed revision %s: %q (%v)", sourcePin, source, err)
	}
	dirty, err := exec.CommandContext(t.Context(), "git", "status", "--porcelain", "--untracked-files=no").Output()
	if err != nil || len(dirty) != 0 {
		t.Fatalf("source checkout must have clean tracked files: %q (%v)", dirty, err)
	}
	checkpoint, err := inferbench.HashPath(model)
	if err != nil || checkpoint != modelPin {
		t.Fatalf("checkpoint digest differs from reviewed pin: got %s, want %s (%v)", checkpoint, modelPin, err)
	}
	var executableSHA string
	if optimizer {
		executableSHA, err = checkNativeBatchArgmaxExecutable(os.Getenv("LLAMA_BATCH_ARGMAX_OPTIMIZER_EXECUTABLE_SHA256"), batchArgmaxExecutableDigest)
		if err != nil {
			t.Fatal(err)
		}
	} else {
		executable, err := os.Executable()
		if err != nil {
			t.Fatal(err)
		}
		executableSHA, err = inferbench.HashFile(executable)
		if err != nil {
			t.Fatal(err)
		}
	}

	owner := cudatest.RequireInheritedLock(t)
	ensureLease := func() {
		t.Helper()
		if got := cudatest.RequireInheritedLock(t); got.String() != owner.String() {
			t.Fatalf("inherited GPU lease changed: %v -> %v", owner, got)
		}
	}
	if err := os.MkdirAll(root, 0700); err != nil {
		t.Fatal(err)
	}
	dir, err := os.MkdirTemp(root, "llama-batch-argmax-")
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("native BatchArgmax evidence directory %s", dir)
	ctx, cancel := context.WithTimeout(t.Context(), 2*time.Minute)
	defer cancel()

	var authorization *nativeBatchArgmaxAuthorization
	var optimizerOptions batchArgmaxOptimizerOptions
	if optimizer {
		authorization, optimizerOptions = prepareNativeBatchArgmaxAuthorization(t, dir, deployment, devicePin)
		ensureLease()
	}
	cfg := Llama3_2_1BConfig(model)
	cfg.ServeMode, cfg.ServeSlots, cfg.HTTPAddr = true, 1, "127.0.0.1:0"
	cfg.Precision, cfg.MaxSeqLen = "f32", 256
	cfg.AdminToken = "batch-argmax-loopback-native-test"
	cfg.batchArgmaxManifest, cfg.batchArgmaxManifestSHA = manifest, pin
	cfg.batchArgmaxOptimizer = optimizerOptions
	cfg.Settings, err = newRuntimeSettings(cfg)
	if err != nil {
		t.Fatal(err)
	}
	eng, err := GetOrCompileCudaEngine(cfg)
	if err != nil {
		t.Fatal(err)
	}
	engineClosed := false
	t.Cleanup(func() {
		if !engineClosed {
			if err := closeCUDAEngine(cfg); err != nil {
				t.Error(err)
			}
		}
	})
	uuid, err := eng.dev.Raw().Uuid()
	if err != nil {
		t.Fatalf("read active CUDA device UUID: %v", err)
	}
	b := uuid.Bytes
	deviceUUID := fmt.Sprintf("GPU-%x-%x-%x-%x-%x", b[:4], b[4:6], b[6:8], b[8:10], b[10:])
	if !strings.EqualFold(deviceUUID, devicePin) {
		t.Fatalf("active CUDA device UUID %s differs from assigned UUID %s", deviceUUID, devicePin)
	}
	control, err := startBatchArgmax(ctx, eng, cfg)
	if err != nil {
		t.Fatal(err)
	}
	if authorization != nil && control.kernels[1].ReceiptSHA256 != authorization.ReceiptSHA256 {
		t.Fatal("prepared kernel differs from the independently pinned receipt")
	}
	cfg.BatchArgmaxStage, cfg.batchArgmaxControl = control.binding, control
	trace := &nativeArgmaxTrace{released: make(chan string, 2)}
	if optimizer {
		trace.owners = make(nativeArgmaxOwners)
	}
	record := control.binding.Observe
	control.binding.Observe = func(id hotswap.StageLaunchIdentity) {
		record(id)
		trace.observe(id)
	}
	var pause atomic.Bool
	held, resume := make(chan *hotswap.PendingStage, 1), make(chan struct{})
	run := control.binding.Run
	control.binding.Run = func(launchCtx context.Context, launch hotswap.StageLaunch) (*hotswap.PendingStage, error) {
		p, err := run(launchCtx, launch)
		if err == nil && p != nil && pause.CompareAndSwap(true, false) {
			held <- p
			select {
			case <-resume:
			case <-ctx.Done():
				return p, ctx.Err() // The production caller still drains the owner.
			case <-launchCtx.Done():
				return p, launchCtx.Err()
			}
		}
		return p, err
	}
	srv := NewTelemetryServer(eng, cfg)
	serverClosed := false
	t.Cleanup(func() {
		if !serverClosed {
			if err := srv.Close(); err != nil {
				t.Error(err)
			}
		}
	})
	if srv.continuousInitErr != nil {
		t.Fatal(srv.continuousInitErr)
	}
	var ok bool
	trace.cudaServingBackend, ok = srv.continuousEngine.(*cudaServingBackend)
	if !ok || srv.continuous == nil {
		t.Fatal("configured native test did not start the real generic CUDA serving backend")
	}
	// The wrapper inspects the actual scheduler state before and after the
	// same real CUDA backend call. It performs no decoding of its own.
	if err := srv.continuous.Close(); err != nil {
		t.Fatal(err)
	}
	scheduler, err := newServingScheduler(trace, continuousbatch.Config{
		Settings: srv.settings, MaxActive: 1, MaxQueue: 4, MaxBatch: 1, TokenBuffer: 1024, PrefillWorkers: 1,
	})
	if err != nil {
		t.Fatal(err)
	}
	srv.continuous, srv.continuousEngine = scheduler, trace
	httpServer := httptest.NewServer(srv)
	t.Cleanup(httpServer.Close)
	t.Cleanup(cancel)
	client := httpServer.Client()

	route := func(method string, selected int) {
		t.Helper()
		req, err := http.NewRequestWithContext(ctx, method, httpServer.URL+"/debug/batch-argmax", nil)
		if err != nil {
			t.Fatal(err)
		}
		req.Header.Set("X-Llama-Admin-Token", cfg.AdminToken)
		res, err := client.Do(req)
		if err != nil {
			t.Fatal(err)
		}
		defer res.Body.Close()
		var state struct {
			Stage  hotswap.State `json:"stage"`
			Kernel hotswap.State `json:"kernel"`
		}
		if res.StatusCode != http.StatusOK || json.NewDecoder(res.Body).Decode(&state) != nil ||
			state.Stage != control.stages[selected] || state.Kernel != control.kernels[selected] {
			t.Fatalf("%s selected prepared pair %d: status %s, state %+v", method, selected, res.Status, state)
		}
	}
	type response struct {
		ID      string `json:"id"`
		Choices []struct {
			Message ChatMessage `json:"message"`
		} `json:"choices"`
	}
	type result struct {
		response
		err error
	}
	request, err := json.Marshal(ChatCompletionRequest{
		Model: cfg.Name, Messages: []ChatMessage{{Role: "user", Content: "Write a short sentence about a river."}},
		MaxCompletionTokens: 4, IgnoreEOS: true,
	})
	if err != nil {
		t.Fatal(err)
	}
	send := func() <-chan result {
		done := make(chan result, 1)
		go func() {
			var out result
			defer func() { done <- out }()
			req, err := http.NewRequestWithContext(ctx, http.MethodPost, httpServer.URL+"/v1/chat/completions", bytes.NewReader(request))
			if err != nil {
				out.err = err
				return
			}
			req.Header.Set("Content-Type", "application/json")
			res, err := client.Do(req)
			if err != nil {
				out.err = err
				return
			}
			defer res.Body.Close()
			if res.StatusCode != http.StatusOK {
				body, _ := io.ReadAll(io.LimitReader(res.Body, 4096))
				out.err = fmt.Errorf("completion status %s: %s", res.Status, body)
				return
			}
			out.err = json.NewDecoder(res.Body).Decode(&out.response)
		}()
		return done
	}
	finish := func(done <-chan result) response {
		t.Helper()
		select {
		case out := <-done:
			if out.err != nil || len(out.Choices) != 1 || out.ID == "" {
				t.Fatalf("invalid native completion: %+v", out)
			}
			select {
			case released := <-trace.released:
				if released != out.ID {
					t.Fatalf("released request %q, want %q", released, out.ID)
				}
			case <-ctx.Done():
				t.Fatal(ctx.Err())
			}
			trace.cudaServingBackend.mu.Lock()
			liveRows := len(trace.cudaServingBackend.live)
			trace.cudaServingBackend.mu.Unlock()
			if liveRows != 0 {
				t.Fatalf("completion retained %d CUDA KV rows", liveRows)
			}
			return out.response
		case <-ctx.Done():
			t.Fatal(ctx.Err())
			return response{}
		}
	}
	route(http.MethodGet, 0)
	base := finish(send())
	ensureLease()
	pause.Store(true)
	done := send()
	var old *hotswap.PendingStage
	select {
	case old = <-held:
	case out := <-done:
		t.Fatalf("live request ended before acquiring an old stage owner: %+v", out)
	case <-ctx.Done():
		t.Fatal(ctx.Err())
	}
	oldID, ok := old.Identity()
	if !ok {
		t.Fatal("old CUDA stage did not retain a launch identity")
	}
	assertNativeArgmaxIdentity(t, oldID, control.stages[0], control.kernels[0])
	route(http.MethodPut, 1)
	if got, ok := old.Identity(); !ok || !reflect.DeepEqual(got, oldID) {
		t.Fatal("active switch changed the request's retained old owner")
	}
	close(resume)
	swapped := finish(done)
	route(http.MethodDelete, 0)
	ensureLease()
	trace.mu.Lock()
	steps := append([]nativeArgmaxStep(nil), trace.steps...)
	trace.mu.Unlock()
	if len(steps) != 6 || base.ID == swapped.ID || base.Choices[0].Message.Content != swapped.Choices[0].Message.Content {
		t.Fatalf("expected two distinct four-token requests with identical output and six decode steps, got %d steps", len(steps))
	}
	if authorization != nil {
		if !reflect.DeepEqual(oldID, steps[3].Identity) {
			t.Fatal("completed request did not report the launch identity held during selection")
		}
		if !validNativeArgmaxOwners(steps) {
			t.Fatal("request KV owners changed or overlapped")
		}
		authorization.HeldIdentity = oldID
	}
	for arm, want := range []response{base, swapped} {
		run := steps[arm*3 : arm*3+3]
		for i, s := range run {
			selected := 0
			if arm == 1 && i > 0 {
				selected = 1
			}
			assertNativeArgmaxIdentity(t, s.Identity, control.stages[selected], control.kernels[selected])
			if s.RequestID != want.ID || s.cache != run[0].cache || s.Generation != run[0].Generation ||
				s.Position != run[0].Position+i || s.Position != steps[i].Position || s.Token != steps[i].Token || s.Prior != steps[i].Prior {
				t.Fatalf("request %s decode %d lost continuity or token parity: %+v", want.ID, i, s)
			}
		}
	}

	// A successful receipt requires confirmed serving and engine cleanup
	// while the same reviewed external lease is still held.
	httpServer.Close()
	if err := srv.Close(); err != nil {
		t.Fatal(err)
	}
	serverClosed = true
	if err := closeCUDAEngine(cfg); err != nil {
		t.Fatal(err)
	}
	engineClosed = true

	checkpointAfter, err := inferbench.HashPath(model)
	if err != nil || checkpointAfter != checkpoint {
		t.Fatalf("checkpoint changed during qualification: got %s, want %s (%v)", checkpointAfter, checkpoint, err)
	}

	ensureLease()
	filename := "native-batch-argmax-continuity.json"
	schema := "llama-batch-argmax-continuity/v1"
	scope := "greedy width-one eager serving continuity and exact token parity with a pinned launch owner across selection. Timing, device overlap, and executable build provenance require separate evidence"
	if authorization != nil {
		filename = "native-batch-argmax-optimizer-continuity.json"
		schema = "llama-batch-argmax-continuity/v3"
		scope += ". Independent process closure and lease release require external evidence"
	}
	f, err := os.OpenFile(filepath.Join(dir, filename), os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0600)
	if err != nil {
		t.Fatal(err)
	}
	evidence := struct {
		Schema                 string                          `json:"schema"`
		CheckpointSHA256       string                          `json:"checkpoint_sha256"`
		SourceCheckoutRevision string                          `json:"source_checkout_revision"`
		CandidateSourceSHA256  string                          `json:"candidate_source_sha256"`
		ExecutableSHA256       string                          `json:"executable_sha256"`
		DeviceUUID             string                          `json:"device_uuid"`
		ManifestSHA256         string                          `json:"manifest_sha256"`
		ReceiptSHA256          string                          `json:"kernel_receipt_sha256"`
		ProcessPID             int                             `json:"process_pid"`
		Owner                  lock.Owner                      `json:"inherited_lease_owner"`
		Steps                  []nativeArgmaxStep              `json:"steps"`
		Scope                  string                          `json:"scope"`
		Authorization          *nativeBatchArgmaxAuthorization `json:"optimizer_authorization,omitempty"`
	}{
		Schema:                 schema,
		Authorization:          authorization,
		CheckpointSHA256:       checkpoint,
		SourceCheckoutRevision: sourcePin,
		CandidateSourceSHA256:  receipt.DigestBytes([]byte(deployment.CandidateSource)),
		ExecutableSHA256:       executableSHA,
		DeviceUUID:             deviceUUID,
		ManifestSHA256:         pin,
		ReceiptSHA256:          control.kernels[1].ReceiptSHA256,
		ProcessPID:             os.Getpid(),
		Owner:                  owner,
		Steps:                  steps,
		Scope:                  scope,
	}
	if err := errors.Join(json.NewEncoder(f).Encode(evidence), f.Close()); err != nil {
		t.Fatal(err)
	}
}

func assertNativeArgmaxIdentity(t *testing.T, got hotswap.StageLaunchIdentity, stage, kernel hotswap.State) {
	t.Helper()
	if got.Stage != stage || got.ArtifactSHA256 != stage.ArtifactSHA256 || len(got.Functions) != 1 {
		t.Fatalf("loaded stage differs from reviewed stage: %+v, expected %+v", got, stage)
	}
	fn := got.Functions[0]
	if fn.Kernel != kernel.Name || fn.Entry != kernel.Entry || fn.Version != kernel.Version ||
		fn.CUBINSHA256 != strings.TrimPrefix(kernel.CUBINSHA256, "sha256:") {
		t.Fatalf("loaded kernel pin differs from reviewed pair: %+v, expected %+v", fn, kernel)
	}
}

func validNativeArgmaxOwners(steps []nativeArgmaxStep) bool {
	if len(steps) != 6 || steps[0].CacheOwner == 0 || steps[3].CacheOwner == 0 ||
		steps[0].CacheOwner == steps[3].CacheOwner {
		return false
	}
	for i, step := range steps {
		if step.CacheOwner != steps[i/3*3].CacheOwner {
			return false
		}
	}
	return true
}
