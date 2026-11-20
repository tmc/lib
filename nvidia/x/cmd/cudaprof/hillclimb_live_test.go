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
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/compile/hotswap"
	"github.com/tmc/lib/nvidia/x/compile/hotswap/httpapi"
	"github.com/tmc/lib/nvidia/x/host/receipt"
	"github.com/tmc/lib/nvidia/x/host/timing"
	"github.com/tmc/lib/nvidia/x/nn/serve"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/limiter"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/stallmap"
	"github.com/tmc/lib/nvidia/x/obs/diag/kernelcheck"
	"github.com/tmc/lib/nvidia/x/obs/iket"
	"github.com/tmc/lib/nvidia/x/tile/layout"
)

const liveWellSyncAddkPTX = `
.version 8.8
.target sm_90a
.address_size 64

.visible .entry addk()
.reqntid 96, 1, 1
{
	.reg .pred %p<8>;
	.reg .b32 %r<8>;
	.reg .b64 %rd<4>;
	.shared .align 8 .b64 bar;

	mov.u32 %r1, %tid.x;
	setp.ne.u32 %p1, %r1, 0;
	@%p1 bra $L_init_done;
	mbarrier.init.shared::cta.b64 [bar], 1;
$L_init_done:
	bar.sync 0;
	setp.lt.u32 %p1, %r1, 32;
	@%p1 bra $L_done;
	setp.eq.u32 %p2, %r1, 32;
	setp.eq.u32 %p3, %r1, 64;
	@!%p2 bra $L_sync;
	mbarrier.arrive.shared::cta.b64 %rd1, [bar];
$L_wait:
	mbarrier.try_wait.shared::cta.b64 %p4, [bar], %rd1;
	@!%p4 bra $L_wait;
$L_sync:
	bar.sync 1, 64;
	@!%p3 bra $L_done;
	mbarrier.arrive.shared::cta.b64 _, [bar];
$L_done:
	ret;
}
`

const liveUnsyncAddkPTX = `
.version 8.8
.target sm_90a
.address_size 64

.visible .entry addk()
.reqntid 96, 1, 1
{
	.reg .pred %p<8>;
	.reg .b32 %r<8>;
	.shared .align 8 .b64 bar;

	mov.u32 %r1, %tid.x;
	setp.ne.u32 %p1, %r1, 0;
	@%p1 bra $L_init_done;
	mbarrier.init.shared::cta.b64 [bar], 1;
$L_init_done:
	setp.ne.u32 %p2, %r1, 32;
	@%p2 bra $L_done;
	mbarrier.arrive.shared::cta.b64 _, [bar];
$L_done:
	ret;
}
`

type liveTestSwapService struct {
	httpapi.Service
	active atomic.Pointer[hotswap.State]
	cubin  []byte
	loads  atomic.Int64
}

func (s *liveTestSwapService) Err() error { return nil }

func (s *liveTestSwapService) PushWithAdmission(ctx context.Context, name string, source hotswap.Source, label string, admit hotswap.CandidateAdmission) (*hotswap.PushResult, error) {
	old := s.active.Load()
	hash, err := admit(ctx, hotswap.AdmissionCandidate{
		Baseline: *old,
		Entry:    source.Entry,
		CUBIN:    s.cubin,
	})
	if err != nil {
		return nil, fmt.Errorf("%w: %w", hotswap.ErrAdmission, err)
	}
	s.loads.Add(1)
	next := *old
	next.Name, next.Label, next.Entry = name, label, source.Entry
	next.Generation++
	next.Version++
	next.CUBINSHA256 = receipt.DigestBytes(s.cubin)
	next.ReceiptSHA256 = hash
	if !s.active.CompareAndSwap(old, &next) {
		return nil, errors.New("active generation changed")
	}
	return &hotswap.PushResult{
		State:     next,
		Selected:  next,
		Published: true,
		Report:    hotswap.Report{Outcome: hotswap.OutcomeOK, Generation: next.Generation},
	}, nil
}

type liveTestEngine struct {
	state   *atomic.Pointer[hotswap.State]
	started chan<- struct{}
	resume  <-chan struct{}
}

func (e liveTestEngine) Generate(ctx context.Context, _ serve.ChatCompletionRequest, out chan<- string) error {
	gen := e.state.Load().Generation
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
	case out <- "generation-" + strconv.FormatUint(gen, 10):
		return nil
	case <-ctx.Done():
		return ctx.Err()
	}
}

func TestHillclimbLiveClosedLoopHost(t *testing.T) {
	fixtureDir := filepath.Join("..", "..", "isa", "sass", "testdata", "roundtrip")
	candCUBIN, err := kernelcheck.ReadCubin(filepath.Join(fixtureDir, "sm121a-roundtrip.cubin.hex"))
	if err != nil {
		t.Fatal(err)
	}
	candSASSBytes, err := os.ReadFile(filepath.Join(fixtureDir, "sm121a-roundtrip.sass"))
	if err != nil {
		t.Fatal(err)
	}
	candSASS := string(candSASSBytes)

	// Make a distinct baseline CUBIN with identical ELF/ABI metadata by appending
	// a harmless trailing comment byte outside the ELF sections so SHA-256 differs
	// while kernelcheck.CheckStatic still validates the exact same addk ABI.
	baseCUBIN := append(bytes.Clone(candCUBIN), 0x00)
	baseDigest := receipt.DigestBytes(baseCUBIN)
	candDigest := receipt.DigestBytes(candCUBIN)
	if baseDigest == candDigest {
		t.Fatal("baseline and candidate digests unexpectedly match")
	}

	launch := kernelcheck.DefaultLaunchParams().LaunchContract()
	syncLaunch := &layout.SyncLaunch{Block: [3]int{96, 1, 1}}
	evidence, receiptDigest := makeLiveHillclimbEvidence(t, "sm_121a", "addk", baseDigest, candDigest, launch)

	newTestServer := func(t *testing.T, holdInFlight int) (*httptest.Server, *liveTestSwapService, chan struct{}, chan struct{}) {
		t.Helper()
		svc := &liveTestSwapService{cubin: candCUBIN}
		svc.active.Store(&hotswap.State{
			Name:        "add",
			Entry:       "addk",
			Generation:  1,
			Version:     1,
			CUBINSHA256: baseDigest,
		})
		swapHandler, err := httpapi.New(svc, httpapi.Resources{
			AdmissionGate: &httpapi.AdmissionGate{
				Authorize: func(_ context.Context, d string) error {
					if d == receiptDigest {
						return nil
					}
					return errors.New("untrusted receipt")
				},
				LaunchContract: func(_ context.Context, active hotswap.State) (receipt.LaunchContract, error) {
					if active.CUBINSHA256 != baseDigest {
						return receipt.LaunchContract{}, errors.New("unexpected baseline CUBIN")
					}
					return launch, nil
				},
				SyncLaunch: func(context.Context, hotswap.State, receipt.LaunchContract) (layout.SyncLaunch, error) {
					return *syncLaunch, nil
				},
				SASS: func(hash string) string {
					if hash == candDigest {
						return candSASS
					}
					return ""
				},
			},
		})
		if err != nil {
			t.Fatal(err)
		}

		var started, resume chan struct{}
		if holdInFlight > 0 {
			started = make(chan struct{}, holdInFlight)
			resume = make(chan struct{})
			t.Cleanup(func() {
				select {
				case <-resume:
				default:
					close(resume)
				}
			})
		}

		srv := serve.New(liveTestEngine{state: &svc.active, started: started, resume: resume}, "hillclimb-test")
		srv.SetDebugHandlers(serve.DebugHandlers{
			GPUVis: func(context.Context) (*serve.DebugSnapshot, error) {
				active := svc.active.Load()
				if active.Generation == 1 {
					return &serve.DebugSnapshot{
						Active:   active,
						Timeline: &iket.GPUVisTimeline{},
						Limiter:  evidence.Base.Verdicts[0],
						Stallmap: evidence.Base.Stallmap,
					}, nil
				}
				return &serve.DebugSnapshot{
					Active:   active,
					Timeline: &iket.GPUVisTimeline{},
					Limiter:  evidence.Target.Verdicts[0],
					Stallmap: evidence.Target.Stallmap,
				}, nil
			},
			HotSwap: swapHandler,
		})
		ts := httptest.NewServer(srv.Handler())
		t.Cleanup(ts.Close)
		return ts, svc, started, resume
	}

	t.Run("positive_closed_loop_with_inflight_requests", func(t *testing.T) {
		const inFlightCount = 4
		ts, svc, started, resume := newTestServer(t, inFlightCount)

		// Launch concurrent in-flight chat completion requests and hold them
		// inside the serving engine across the live hotswap.
		type reqOutcome struct {
			status int
			body   string
			err    error
		}
		outcomes := make([]reqOutcome, inFlightCount)
		var wg sync.WaitGroup
		for i := range inFlightCount {
			wg.Add(1)
			go func(idx int) {
				defer wg.Done()
				resp, err := ts.Client().Post(
					ts.URL+"/v1/chat/completions",
					"application/json",
					strings.NewReader(`{"messages":[{"role":"user","content":"hello"}]}`),
				)
				if err != nil {
					outcomes[idx] = reqOutcome{err: err}
					return
				}
				defer resp.Body.Close()
				b, err := io.ReadAll(resp.Body)
				outcomes[idx] = reqOutcome{status: resp.StatusCode, body: string(b), err: err}
			}(i)
		}
		for i := range inFlightCount {
			select {
			case <-started:
			case <-time.After(5 * time.Second):
				t.Fatalf("in-flight request %d did not enter serving engine", i)
			}
		}

		ledgerPath := filepath.Join(t.TempDir(), "sm_121a.jsonl")
		res, err := runHillclimbLive(context.Background(), hillclimbLiveConfig{
			Endpoint:       ts.URL,
			Client:         ts.Client(),
			Cohort:         "sm_121a",
			Name:           "add",
			Label:          "cand-v2",
			Kernel:         "addk",
			Launch:         launch,
			SyncLaunch:     syncLaunch,
			BaseCUBIN:      baseCUBIN,
			BaseSASS:       candSASS,
			CandidateCUBIN: candCUBIN,
			CandidateSASS:  candSASS,
			CandidatePTX:   liveWellSyncAddkPTX,
			Source:         hotswap.Source{Code: "candidate", Entry: "addk"},
			Evidence:       evidence,
			LedgerPath:     ledgerPath,
		})
		if err != nil {
			t.Fatalf("runHillclimbLive failed: %v", err)
		}
		if res.SyncVerdict != layout.SyncAccepted {
			t.Fatalf("SyncVerdict = %q, want %q", res.SyncVerdict, layout.SyncAccepted)
		}
		if !res.SwapAttempted || res.SwapHTTPStatus != http.StatusOK || res.SwapResponse == nil || res.SwapResponse.Failure != nil {
			t.Fatalf("unexpected swap result: attempted=%v status=%d resp=%+v", res.SwapAttempted, res.SwapHTTPStatus, res.SwapResponse)
		}
		if !res.Entry.Promoted || res.Entry.ReceiptSHA256 != receiptDigest || res.Entry.Speedup <= 1 {
			t.Fatalf("expected canonical ABBA promote with receipt %s, got %+v", receiptDigest, res.Entry)
		}
		if res.PostSwapSnapshot == nil || res.PostSwapSnapshot.Active == nil ||
			res.PostSwapSnapshot.Active.Generation != 2 || res.PostSwapSnapshot.Active.ReceiptSHA256 != receiptDigest {
			t.Fatalf("post-swap snapshot = %+v, want generation 2 and receipt %s", res.PostSwapSnapshot, receiptDigest)
		}
		if svc.loads.Load() != 1 {
			t.Fatalf("loads = %d, want 1", svc.loads.Load())
		}

		// Release held in-flight requests and verify zero dropped requests.
		close(resume)
		wg.Wait()
		for i, o := range outcomes {
			if o.err != nil || o.status != http.StatusOK || !strings.Contains(o.body, "generation-1") {
				t.Fatalf("in-flight request %d failed: status=%d err=%v body=%s", i, o.status, o.err, o.body)
			}
		}

		// Post-swap requests must run on generation-2 with zero drops.
		for i := range inFlightCount {
			resp, err := ts.Client().Post(
				ts.URL+"/v1/chat/completions",
				"application/json",
				strings.NewReader(`{"messages":[{"role":"user","content":"after-swap"}]}`),
			)
			if err != nil {
				t.Fatalf("post-swap request %d error: %v", i, err)
			}
			b, _ := io.ReadAll(resp.Body)
			resp.Body.Close()
			if resp.StatusCode != http.StatusOK || !strings.Contains(string(b), "generation-2") {
				t.Fatalf("post-swap request %d: status=%d body=%s", i, resp.StatusCode, b)
			}
		}

		// Verify ledger JSONL persisted the promoted entry.
		ledgerBytes, err := os.ReadFile(ledgerPath)
		if err != nil {
			t.Fatalf("read ledger: %v", err)
		}
		var saved struct {
			Promoted      bool   `json:"promoted"`
			ReceiptSHA256 string `json:"receipt_sha256"`
			Stage         int    `json:"stage"`
		}
		if err := json.Unmarshal(bytes.TrimSpace(ledgerBytes), &saved); err != nil {
			t.Fatalf("decode ledger: %v", err)
		}
		if !saved.Promoted || saved.Stage != 2 || saved.ReceiptSHA256 != receiptDigest {
			t.Fatalf("saved ledger entry = %+v", saved)
		}
	})

	t.Run("negative_noop_0_of_2_promotes", func(t *testing.T) {
		ts, svc, _, _ := newTestServer(t, 0)
		promotes := 0

		// No-op #1: byte-identical candidate.
		res1, err := runHillclimbLive(context.Background(), hillclimbLiveConfig{
			Endpoint:       ts.URL,
			Client:         ts.Client(),
			Cohort:         "sm_121a",
			Name:           "add",
			Label:          "noop-identical",
			Kernel:         "addk",
			Launch:         launch,
			SyncLaunch:     syncLaunch,
			BaseCUBIN:      candCUBIN,
			BaseSASS:       candSASS,
			CandidateCUBIN: candCUBIN,
			CandidateSASS:  candSASS,
			CandidatePTX:   liveWellSyncAddkPTX,
			Evidence:       evidence,
		})
		if err != nil {
			t.Fatalf("noop identical err: %v", err)
		}
		if res1.Entry.Promoted {
			promotes++
		}
		if res1.Entry.DeadEnd != "identical_cubin" || res1.SwapAttempted || res1.Entry.GPUSeconds != 0 {
			t.Fatalf("noop identical = %+v", res1)
		}

		// No-op #2: A/A equal wall-time blocks.
		noopEvidence := evidence
		noopEvidence.AB = append([]timing.Block(nil), evidence.AA...)
		res2, err := runHillclimbLive(context.Background(), hillclimbLiveConfig{
			Endpoint:       ts.URL,
			Client:         ts.Client(),
			Cohort:         "sm_121a",
			Name:           "add",
			Label:          "noop-aa",
			Kernel:         "addk",
			Launch:         launch,
			SyncLaunch:     syncLaunch,
			BaseCUBIN:      baseCUBIN,
			BaseSASS:       candSASS,
			CandidateCUBIN: candCUBIN,
			CandidateSASS:  candSASS,
			CandidatePTX:   liveWellSyncAddkPTX,
			Evidence:       noopEvidence,
		})
		if err != nil {
			t.Fatalf("noop aa err: %v", err)
		}
		if res2.Entry.Promoted {
			promotes++
		}
		if res2.Entry.DeadEnd != "wall_time_not_improved" || res2.SwapAttempted || res2.Entry.GPUSeconds != 0 {
			t.Fatalf("noop aa = %+v", res2)
		}
		if promotes != 0 || svc.loads.Load() != 0 {
			t.Fatalf("no-op controls promoted %d/2 with %d loads, want 0/2 and 0 loads", promotes, svc.loads.Load())
		}
	})

	t.Run("negative_planted_checksync_rejected_http_422", func(t *testing.T) {
		ts, svc, _, _ := newTestServer(t, 0)

		// Client precheck rejects at 0 GPU-sec before any HTTP swap.
		pre, err := runHillclimbLive(context.Background(), hillclimbLiveConfig{
			Endpoint:       ts.URL,
			Client:         ts.Client(),
			Cohort:         "sm_121a",
			Name:           "add",
			Label:          "planted-checksync-pre",
			Kernel:         "addk",
			Launch:         launch,
			SyncLaunch:     syncLaunch,
			BaseCUBIN:      baseCUBIN,
			BaseSASS:       candSASS,
			CandidateCUBIN: candCUBIN,
			CandidateSASS:  candSASS,
			CandidatePTX:   liveUnsyncAddkPTX,
			Evidence:       evidence,
		})
		if err != nil {
			t.Fatalf("planted checksync precheck err: %v", err)
		}
		if pre.Entry.Promoted || pre.Entry.DeadEnd != "checksync_rejected" || pre.SwapAttempted || pre.Entry.GPUSeconds != 0 || pre.SyncVerdict != layout.SyncRejected {
			t.Fatalf("unexpected precheck result: %+v", pre)
		}

		// Bypass client precheck and prove server /debug/hotswap rejects with HTTP 422 before swap.
		srvRes, err := runHillclimbLive(context.Background(), hillclimbLiveConfig{
			Endpoint:           ts.URL,
			Client:             ts.Client(),
			Cohort:             "sm_121a",
			Name:               "add",
			Label:              "planted-checksync-422",
			Kernel:             "addk",
			Launch:             launch,
			SyncLaunch:         syncLaunch,
			BaseCUBIN:          baseCUBIN,
			BaseSASS:           candSASS,
			CandidateCUBIN:     candCUBIN,
			CandidateSASS:      candSASS,
			CandidatePTX:       liveUnsyncAddkPTX,
			Source:             hotswap.Source{Code: "candidate", Entry: "addk"},
			Evidence:           evidence,
			SkipClientPrecheck: true,
		})
		if err != nil {
			t.Fatalf("planted checksync server call err: %v", err)
		}
		if !srvRes.SwapAttempted || srvRes.SwapHTTPStatus != http.StatusUnprocessableEntity ||
			srvRes.SwapResponse == nil || srvRes.SwapResponse.Failure == nil ||
			srvRes.SwapResponse.Failure.Code != "admission_rejected" ||
			!strings.Contains(srvRes.SwapResponse.Failure.Message, "checksync") {
			t.Fatalf("expected HTTP 422 checksync admission_rejected, got status=%d resp=%+v", srvRes.SwapHTTPStatus, srvRes.SwapResponse)
		}
		if svc.loads.Load() != 0 || svc.active.Load().Generation != 1 {
			t.Fatalf("planted checksync acquired lease or swapped: loads=%d gen=%d", svc.loads.Load(), svc.active.Load().Generation)
		}
	})

	t.Run("negative_planted_abi_failure_0_gpu_sec", func(t *testing.T) {
		ts, svc, _, _ := newTestServer(t, 0)
		plantPath := filepath.Join("..", "cudavet", "testdata", "kernels", "plant.sm_121a.cubin.hex")
		plantSASS, err := os.ReadFile(filepath.Join("..", "cudavet", "testdata", "kernels", "plant.sm_121a.sass"))
		if err != nil {
			t.Fatal(err)
		}
		plantLaunch := receipt.LaunchContract{Grid: receipt.FixedGrid(1, 1, 1), Block: [3]uint32{512, 1, 1}}
		res, err := runHillclimbLive(context.Background(), hillclimbLiveConfig{
			Endpoint:           ts.URL,
			Client:             ts.Client(),
			Cohort:             "sm_121a",
			Name:               "add",
			Label:              "planted-abi",
			Kernel:             "smem_ok",
			Launch:             plantLaunch,
			BaseCUBIN:          baseCUBIN,
			CandidateCUBINPath: plantPath,
			CandidateSASS:      string(plantSASS),
			Evidence:           evidence,
		})
		if err != nil {
			t.Fatalf("planted ABI err: %v", err)
		}
		if res.Entry.Stage != 1 || res.Entry.GPUSeconds != 0 || res.Entry.Promoted ||
			res.Entry.DeadEnd != "candidate_static_rejected" ||
			!strings.Contains(res.Entry.Details, "exceeds EIATTR_MAX_THREADS") ||
			res.SwapAttempted || svc.loads.Load() != 0 {
			t.Fatalf("planted ABI result = %+v, loads=%d", res, svc.loads.Load())
		}
	})
}

func makeLiveHillclimbEvidence(t *testing.T, cohort, kernel, baseDigest, candDigest string, launch receipt.LaunchContract) (hillclimbEvidence, string) {
	t.Helper()
	correctness := &receipt.Correctness{
		Workload: "vector_add_f32", Reference: "ieee754_float32_sum",
		Input:     receipt.InputSpec{Generator: "modular_linear_f32_v1", Seed: 1, N: 1024, DType: "f32"},
		Tolerance: receipt.Tolerance{Mode: receipt.ToleranceBitExact}, Verdict: receipt.Pass,
	}
	paired := &receipt.Timing{
		PersistenceReset: true, PostParity: &receipt.PostParity{Checked: 20, Passed: 20},
		N: 1024, Warmup: 10, Rounds: 20, Seed: 1, OrderRandomization: receipt.OrderInterleavedPCG64,
		BootstrapResamples: receipt.DefaultBootstrapResamples, BaselineMedianUs: 20, CandidateMedianUs: 12,
		MedianSpeedup: 1.66, CI95: [2]float64{1.60, 1.72}, Threshold: 1.05,
		DeviceName: "host-fixture-gpu", DriverVersion: "host-fixture-driver", Verdict: receipt.Pass,
	}
	r := &receipt.Receipt{
		Format: receipt.FormatVersion, CreatedAt: "2026-11-27T00:00:00Z", Verdict: receipt.Pass, Scope: receipt.ScopeIsolatedKernel,
		Baseline:    receipt.KernelArtifact{SHA256: baseDigest, Kernel: kernel, Launch: launch},
		Candidate:   receipt.KernelArtifact{SHA256: candDigest, Kernel: kernel, Launch: launch},
		Correctness: correctness, Timing: paired,
		Checks: []receipt.Check{
			{Name: receipt.CheckStaticContract, DefinitionDigest: receipt.StaticContractGateDigest(), Tool: "cudaprof-live-test", ToolSHA256: receipt.DigestBytes([]byte("test-tool")), Verdict: receipt.Pass},
			{Name: receipt.CheckDeviceParity, DefinitionDigest: receipt.DeviceParityGateDigest(*correctness), Tool: "cudaprof-live-test", ToolSHA256: receipt.DigestBytes([]byte("test-tool")), Verdict: receipt.Pass},
			{Name: receipt.CheckPairedTiming, DefinitionDigest: receipt.PairedTimingGateDigest(*paired), Tool: "cudaprof-live-test", ToolSHA256: receipt.DigestBytes([]byte("test-tool")), Verdict: receipt.Pass},
		},
	}
	canonical, err := r.MarshalIndent()
	if err != nil {
		t.Fatal(err)
	}
	mkProfile := func(digest string, kind limiter.Limiter, latScore, barScore float64, stalls uint64) hillclimbProfile {
		return hillclimbProfile{
			CubinSHA256: digest,
			Verdicts: []*limiter.Verdict{
				{
					Kernel: kernel, Limiter: kind, Confidence: 0.92,
					Actions: []limiter.Action{{ID: "hide-latency", Relieves: limiter.Latency}},
					Scores:  []limiter.Score{{Limiter: limiter.Latency, Score: latScore}, {Limiter: limiter.Barrier, Score: barScore}},
				},
				{
					Kernel: kernel, Limiter: kind, Confidence: 0.91,
					Scores: []limiter.Score{{Limiter: limiter.Latency, Score: latScore - 0.01}, {Limiter: limiter.Barrier, Score: barScore - 0.01}},
				},
			},
			Stallmap: &stallmap.Map{
				Schema: stallmap.Schema, Kernel: kernel, Arch: cohort, Device: "host-fixture-gpu",
				CubinSHA256: strings.TrimPrefix(digest, "sha256:"), TotalSamples: 100,
				PCs: []stallmap.PC{{Offset: 16, Opcode: "LDG.E", Samples: 100, Stalls: map[string]uint64{"long_scoreboard": stalls, "selected": 100 - stalls}}},
			},
		}
	}
	e := hillclimbEvidence{
		Schema:  hillclimbEvidenceVersion,
		Cohort:  cohort,
		Receipt: canonical,
		Base:    mkProfile(baseDigest, limiter.Latency, 0.82, 0.20, 72),
		Target:  mkProfile(candDigest, limiter.Barrier, 0.28, 0.58, 14),
	}
	for i := range 6 {
		off := float64(i)
		e.AB = append(e.AB, timing.Block{A1: 220 + off, B1: 110 + off, B2: 112 + off, A2: 222 + off})
		e.AA = append(e.AA, timing.Block{A1: 220 + off, B1: 221 + off, B2: 220 + off, A2: 221 + off})
	}
	return e, receipt.DigestBytes(canonical)
}
