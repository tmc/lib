package traysup

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"
)

type memExporter struct {
	mu       sync.Mutex
	receipts []Receipt
	cells    []ProbeCellEvent
}

func (m *memExporter) ExportReceipt(_ context.Context, r Receipt) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.receipts = append(m.receipts, r)
	return nil
}

func (m *memExporter) ExportProbeCell(_ context.Context, e ProbeCellEvent) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.cells = append(m.cells, e)
	return nil
}

func TestLoopbackBindFailClosedAndTokenFile0600(t *testing.T) {
	if _, err := New(Config{ListenAddr: "0.0.0.0:8080"}); err == nil {
		t.Fatal("expected non-loopback listen addr 0.0.0.0:8080 to fail closed")
	}

	tokPath := filepath.Join(t.TempDir(), "token")
	sup, err := New(Config{
		ListenAddr: "127.0.0.1:0",
		TokenFile:  tokPath,
	})
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	defer sup.Shutdown()

	fi, err := os.Stat(tokPath)
	if err != nil {
		t.Fatalf("stat token file: %v", err)
	}
	if perm := fi.Mode().Perm(); perm != 0o600 {
		t.Fatalf("token file perm=%o, want 0600", perm)
	}
	raw, err := os.ReadFile(tokPath)
	if err != nil {
		t.Fatal(err)
	}
	if strings.TrimSpace(string(raw)) != sup.Token() {
		t.Fatal("token file content mismatch")
	}
}

func TestWorkerEnvIsolationAndGenerationStamping(t *testing.T) {
	stateDir := t.TempDir()
	compatRoot := t.TempDir()
	compatDir := filepath.Join(compatRoot, "13.4")
	if err := os.MkdirAll(compatDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(compatDir, "libcuda.so.1"), []byte("stub"), 0o644); err != nil {
		t.Fatal(err)
	}

	mapsFile := filepath.Join(t.TempDir(), "maps")
	if err := os.WriteFile(mapsFile, []byte("7f00-7f01 r-xp 0000 08:01 1 "+filepath.Join(compatDir, "libcuda.so.1")+"\n"), 0o644); err != nil {
		t.Fatal(err)
	}

	origLD := os.Getenv("LD_LIBRARY_PATH")

	sup := newTestSupervisor(t, Config{
		Tier:            TierKernel,
		StateDir:        stateDir,
		CUDACompatRoots: []string{compatRoot},
		BaseEnv: []string{
			"PATH=/usr/bin:/bin",
			"TRAYSUP_TOKEN=secret-token",
			"TRAYSUP_EXPORTER_API_KEY=secret-exporter-key",
			"OTEL_EXPORTER_OTLP_HEADERS=Authorization=Bearer secret",
		},
		MapsPathFunc: func(int) string { return mapsFile },
	})

	spec, code, err := sup.resolveSpec(WorkerRequest{CUDACompat: CUDACompat134})
	if err != nil || code != http.StatusOK {
		t.Fatalf("resolveSpec: code=%d err=%v", code, err)
	}
	env := sup.buildWorkerEnv(spec, 7)
	joined := strings.Join(env, "\n")

	for _, forbidden := range []string{"TRAYSUP_TOKEN", "TRAYSUP_EXPORTER_API_KEY", "OTEL_EXPORTER_OTLP_HEADERS", sup.Token()} {
		if strings.Contains(joined, forbidden) {
			t.Fatalf("worker env leaked %q: %s", forbidden, joined)
		}
	}
	if !strings.Contains(joined, "TRAYSUP_RUN_ID="+sup.RunID()) {
		t.Fatalf("worker env missing TRAYSUP_RUN_ID: %s", joined)
	}
	if !strings.Contains(joined, "TRAYSUP_GENERATION_ID=7") {
		t.Fatalf("worker env missing TRAYSUP_GENERATION_ID: %s", joined)
	}
	if !strings.Contains(joined, "LD_LIBRARY_PATH="+compatDir) {
		t.Fatalf("worker env missing scoped LD_LIBRARY_PATH: %s", joined)
	}
	if os.Getenv("LD_LIBRARY_PATH") != origLD {
		t.Fatal("supervisor process LD_LIBRARY_PATH was mutated")
	}

	// Verify start + hot-patch both write generation.json stamp.
	if _, err := sup.Start(context.Background(), WorkerRequest{CUDACompat: CUDACompat134}); err != nil {
		t.Fatalf("Start: %v", err)
	}
	stamp1, err := os.ReadFile(filepath.Join(stateDir, "generation.json"))
	if err != nil || !strings.Contains(string(stamp1), `"generation_id":1`) {
		t.Fatalf("start generation stamp mismatch: err=%v body=%s", err, stamp1)
	}

	if _, _, err := sup.ApplyPatch(context.Background(), PatchRequest{OverlayDir: "/tmp/overlay"}); err != nil {
		t.Fatalf("ApplyPatch: %v", err)
	}
	stamp2, err := os.ReadFile(filepath.Join(stateDir, "generation.json"))
	if err != nil || !strings.Contains(string(stamp2), `"generation_id":2`) {
		t.Fatalf("patch generation stamp mismatch: err=%v body=%s", err, stamp2)
	}
}

func TestWatchdogTimeoutKillsWorkerAndRollsBack(t *testing.T) {
	hang := false
	sup := newTestSupervisor(t, Config{
		Tier:            TierKernel,
		WatchdogTimeout: 150 * time.Millisecond,
		StopGracePeriod: 200 * time.Millisecond,
		ReadinessCheck: func(ctx context.Context, _ int64) error {
			if !hang {
				return nil
			}
			<-ctx.Done()
			return ctx.Err()
		},
	})

	if _, err := sup.Start(context.Background(), WorkerRequest{}); err != nil {
		t.Fatalf("initial start: %v", err)
	}
	hang = true
	rcpt, err := sup.Restart(context.Background(), WorkerRequest{})
	if err == nil {
		t.Fatal("expected watchdog timeout error")
	}
	if rcpt.Result != "rolled_back" || rcpt.Rollback == nil || rcpt.Rollback.Restored != 1 {
		t.Fatalf("expected rollback to gen 1 on watchdog timeout, got %+v", rcpt)
	}
	if st := sup.Status(); st.ServingGenerationID != 1 || st.GenerationID != 2 {
		t.Fatalf("unexpected status after rollback: %+v", st)
	}
}

func TestProbeCellDeduplicationLogBufferAndExporter(t *testing.T) {
	exp := &memExporter{}
	sup := newTestSupervisor(t, Config{
		Tier:        TierKernel,
		MaxLogBytes: 32,
		Exporter:    exp,
	})

	// Log buffer bounds and drop counters.
	for i := 0; i < 10; i++ {
		sup.logs.Append("0123456789") // 10 bytes each -> >32 bytes total
	}
	stats := sup.logs.Stats()
	if stats.DroppedSpans == 0 || stats.DroppedBytes == 0 || stats.BufferedBytes > 32 {
		t.Fatalf("unexpected log stats: %+v", stats)
	}

	// Probe cell deduplication by event_id.
	ev := ProbeCellEvent{
		TestStep:          FormatTestStep(1, 32, 1),
		StartGenerationID: 1,
		EndGenerationID:   1,
		ParityOK:          true,
		Denominator:       128,
		Warm:              true,
		SampleCount:       50,
	}
	rec1, isNew1, err := sup.RecordProbeCellEvent(context.Background(), ev)
	if err != nil || !isNew1 || rec1.RunKind != RunKindDevloop || !rec1.Eligible {
		t.Fatalf("first record: ev=%+v new=%t err=%v", rec1, isNew1, err)
	}
	_, isNew2, err := sup.RecordProbeCellEvent(context.Background(), ev)
	if err != nil || isNew2 {
		t.Fatalf("duplicate record should be deduplicated: new=%t err=%v", isNew2, err)
	}
	if len(exp.cells) != 1 {
		t.Fatalf("exporter received %d cells, want 1", len(exp.cells))
	}
}

func TestPullValidArtifactAtomicSuccess(t *testing.T) {
	allowDir := t.TempDir()
	payload := []byte("verified-kernel-binary")
	sum := sha256.Sum256(payload)
	hexSum := hex.EncodeToString(sum[:])

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		_, _ = w.Write(payload)
	}))
	defer srv.Close()

	sup := newTestSupervisor(t, Config{
		Tier:          TierKernel,
		AllowPullDirs: []string{allowDir},
		HTTPClient:    srv.Client(),
	})
	h := sup.Handler()

	body, _ := json.Marshal(PullRequest{
		URL:        srv.URL + "/kernel.cubin",
		Dest:       "kernels/k1.cubin",
		SHA256:     hexSum,
		Executable: true,
	})
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, authedReq(http.MethodPost, "/pull", sup.Token(), body))
	if rec.Code != http.StatusOK {
		t.Fatalf("POST /pull: got %d body=%s", rec.Code, rec.Body.String())
	}
	got, err := os.ReadFile(filepath.Join(allowDir, "kernels/k1.cubin"))
	if err != nil || string(got) != string(payload) {
		t.Fatalf("pulled artifact mismatch: err=%v got=%q", err, got)
	}
}

func TestTierConfigFlagAllowlistAndTierCodeEmptyBinary(t *testing.T) {
	supCfg := newTestSupervisor(t, Config{Tier: TierConfig})
	hCfg := supCfg.Handler()

	// Disallowed flag rejected at TierConfig.
	badFlag, _ := json.Marshal(WorkerRequest{Flags: []string{"--evil-flag=1"}})
	recBad := httptest.NewRecorder()
	hCfg.ServeHTTP(recBad, authedReq(http.MethodPost, "/start", supCfg.Token(), badFlag))
	if recBad.Code != http.StatusForbidden {
		t.Fatalf("disallowed flag at TierConfig: got %d, want 403", recBad.Code)
	}

	// TierCode still rejects empty binary.
	if err := ValidateArgv(TierCode, []string{""}); err == nil {
		t.Fatal("expected TierCode to reject empty binary in argv")
	}
}

func TestRBACPortForwardExecBoundary(t *testing.T) {
	pfOnly := RBACCheck{
		Namespace:          "default",
		Pod:                "gpu-dev-0",
		PortForwardChecked: true,
		PortForwardAllowed: true,
		ExecChecked:        true,
		ExecAllowed:        false,
	}
	if pfOnly.EquivalentToExec() {
		t.Fatal("portforward without exec must not be exec-equivalent")
	}
	if !errors.Is(VerifyPortForwardExecBoundary(pfOnly), ErrRBACNotExecEquivalent) {
		t.Fatal("expected ErrRBACNotExecEquivalent for portforward-only")
	}

	both := pfOnly
	both.ExecAllowed = true
	if err := VerifyPortForwardExecBoundary(both); err != nil {
		t.Fatalf("expected both allowed to pass: %v", err)
	}
}
