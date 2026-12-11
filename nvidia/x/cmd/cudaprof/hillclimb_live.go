package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"strings"
	"time"

	"github.com/tmc/lib/nvidia/x/compile/hotswap"
	"github.com/tmc/lib/nvidia/x/compile/hotswap/httpapi"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/host/receipt"
	"github.com/tmc/lib/nvidia/x/isa/ptx"
	"github.com/tmc/lib/nvidia/x/nn/serve"
	"github.com/tmc/lib/nvidia/x/obs/diag/kernelcheck"
	"github.com/tmc/lib/nvidia/x/tile/layout"
)

// hillclimbLiveConfig configures one closed-loop hill-climb iteration against
// a live nn/serve endpoint exposing GET /debug/gpuvis and POST /debug/hotswap.
type hillclimbLiveConfig struct {
	Endpoint string
	Client   *http.Client

	Cohort string
	Name   string
	Label  string
	Kernel string

	Launch     receipt.LaunchContract
	SyncLaunch *layout.SyncLaunch

	BaseCUBINPath      string
	BaseCUBIN          []byte
	BaseSASS           string
	CandidateCUBINPath string
	CandidateCUBIN     []byte
	CandidateSASS      string
	CandidatePTX       string
	Source             hotswap.Source

	Evidence   hillclimbEvidence
	LedgerPath string

	// SkipClientPrecheck forwards the candidate directly to POST /debug/hotswap
	// so tests can exercise the server's HTTP 422 admission gate directly.
	SkipClientPrecheck bool
}

// hillclimbLiveResult captures the full observation, pre-admission, live swap,
// and canonical ABBA ledger outcome of a single closed-loop iteration.
type hillclimbLiveResult struct {
	BaselineSnapshot *serve.DebugSnapshot `json:"baseline_snapshot,omitempty"`
	PostSwapSnapshot *serve.DebugSnapshot `json:"post_swap_snapshot,omitempty"`
	SyncVerdict      layout.SyncVerdict   `json:"sync_verdict,omitempty"`
	SwapAttempted    bool                 `json:"swap_attempted"`
	SwapHTTPStatus   int                  `json:"swap_http_status,omitempty"`
	SwapResponse     *httpapi.Response    `json:"swap_response,omitempty"`
	Entry            hillclimbEntry       `json:"entry"`
}

func runHillclimbLive(ctx context.Context, cfg hillclimbLiveConfig) (*hillclimbLiveResult, error) {
	if ctx == nil {
		return nil, errors.New("hillclimb live: nil context")
	}
	endpoint := strings.TrimRight(cfg.Endpoint, "/")
	if endpoint == "" {
		return nil, errors.New("hillclimb live: endpoint is required")
	}
	sm, err := cuda.ParseSM(cfg.Cohort)
	if err != nil {
		return nil, fmt.Errorf("hillclimb live: unsupported cohort %q: %w", cfg.Cohort, err)
	}
	cfg.Cohort = sm.Target()
	if cfg.Name == "" || cfg.Kernel == "" {
		return nil, errors.New("hillclimb live: kernel registration name and entry are required")
	}
	if err := cfg.Launch.Validate(); err != nil {
		return nil, fmt.Errorf("hillclimb live: launch contract: %w", err)
	}
	client := cfg.Client
	if client == nil {
		client = &http.Client{Timeout: 30 * time.Second}
	}

	res := &hillclimbLiveResult{
		Entry: hillclimbEntry{
			Schema:     "cudaprof-hillclimb-step/v1",
			Cohort:     cfg.Cohort,
			Kernel:     cfg.Kernel,
			Stage:      1,
			Provenance: "live host closed-loop harness",
		},
	}

	// Step 1: capture baseline serving snapshot (active generation, limiter, stallmap).
	baseSnap, err := fetchDebugSnapshot(ctx, client, endpoint)
	if err != nil {
		return nil, fmt.Errorf("hillclimb live: baseline gpuvis: %w", err)
	}
	if baseSnap.Active == nil || baseSnap.Limiter == nil || baseSnap.Stallmap == nil {
		return nil, errors.New("hillclimb live: baseline gpuvis snapshot missing active state, limiter, or stallmap")
	}
	res.BaselineSnapshot = baseSnap

	baseCUBIN, err := loadHillclimbCUBIN(cfg.BaseCUBINPath, cfg.BaseCUBIN)
	if err != nil {
		return nil, fmt.Errorf("hillclimb live: load baseline cubin: %w", err)
	}
	candCUBIN, err := loadHillclimbCUBIN(cfg.CandidateCUBINPath, cfg.CandidateCUBIN)
	if err != nil {
		return nil, fmt.Errorf("hillclimb live: load candidate cubin: %w", err)
	}

	staticCheck := func(path, _, kernel string, launch receipt.LaunchContract) ([]byte, *kernelcheck.StaticResult, error) {
		var cubin []byte
		var sass string
		switch path {
		case "candidate":
			cubin, sass = candCUBIN, cfg.CandidateSASS
		case "base":
			cubin, sass = baseCUBIN, cfg.BaseSASS
		default:
			return checkHillclimbCubin(path, "", kernel, launch)
		}
		if len(cubin) == 0 {
			return nil, nil, fmt.Errorf("empty %s cubin", path)
		}
		sr, err := kernelcheck.CheckStatic(cubin, sass, kernel, launch)
		return cubin, sr, err
	}

	// Step 2: client-side Stage 1 + CheckSync + Stage 2 ABBA pre-admission gates (0 GPU-sec on rejection).
	if !cfg.SkipClientPrecheck {
		if cfg.CandidatePTX != "" {
			verdict, syncErr := checkHillclimbPTXSync(cfg.CandidatePTX, cfg.Kernel, cfg.Launch, cfg.SyncLaunch)
			res.SyncVerdict = verdict
			if syncErr != nil {
				res.Entry.CandidateSHA256 = receipt.DigestBytes(candCUBIN)
				res.Entry.BaseSHA256 = receipt.DigestBytes(baseCUBIN)
				res.Entry.DeadEnd = "checksync_rejected"
				res.Entry.Details = syncErr.Error()
				if err := maybeAppendLiveLedger(cfg, res.Entry); err != nil {
					return res, err
				}
				return res, nil
			}
		}

		evalOpts := hillclimbOptions{
			cohort:    cfg.Cohort,
			kernel:    cfg.Kernel,
			base:      "base",
			candidate: "candidate",
			ledger:    cfg.LedgerPath,
		}
		entry := evaluateHillclimb(evalOpts, cfg.Launch, staticCheck, func() (hillclimbEvidence, []byte, error) {
			raw, err := json.Marshal(cfg.Evidence)
			return cfg.Evidence, raw, err
		})
		res.Entry = entry
		if !entry.Promoted {
			if err := maybeAppendLiveLedger(cfg, res.Entry); err != nil {
				return res, err
			}
			return res, nil
		}
	}

	// Step 3: live swap via POST /debug/hotswap.
	src := cfg.Source
	if src.Entry == "" {
		src.Entry = cfg.Kernel
	}
	label := cfg.Label
	if label == "" {
		label = "hillclimb-candidate"
	}
	req := httpapi.Request{
		Name:    cfg.Name,
		Label:   label,
		Source:  src,
		PTX:     cfg.CandidatePTX,
		Receipt: cfg.Evidence.Receipt,
	}
	status, swapResp, err := postDebugHotSwap(ctx, client, endpoint, req)
	if err != nil {
		return res, fmt.Errorf("hillclimb live: hotswap request: %w", err)
	}
	res.SwapAttempted = true
	res.SwapHTTPStatus = status
	res.SwapResponse = swapResp
	if status != http.StatusOK || (swapResp != nil && swapResp.Failure != nil) {
		res.Entry.Promoted = false
		res.Entry.DeadEnd = "hotswap_rejected"
		if swapResp != nil && swapResp.Failure != nil {
			res.Entry.Details = swapResp.Failure.Message
		} else {
			res.Entry.Details = fmt.Sprintf("http status %d", status)
		}
		if err := maybeAppendLiveLedger(cfg, res.Entry); err != nil {
			return res, err
		}
		return res, nil
	}

	// Step 4: verify post-swap serving generation and receipt digest on GET /debug/gpuvis.
	postSnap, err := fetchDebugSnapshot(ctx, client, endpoint)
	if err != nil {
		return res, fmt.Errorf("hillclimb live: post-swap gpuvis: %w", err)
	}
	res.PostSwapSnapshot = postSnap
	if postSnap.Active == nil {
		return res, errors.New("hillclimb live: post-swap gpuvis missing active state")
	}
	if postSnap.Active.Generation != baseSnap.Active.Generation+1 {
		return res, fmt.Errorf("hillclimb live: active generation = %d, want %d", postSnap.Active.Generation, baseSnap.Active.Generation+1)
	}
	if res.Entry.ReceiptSHA256 != "" && postSnap.Active.ReceiptSHA256 != res.Entry.ReceiptSHA256 {
		return res, fmt.Errorf("hillclimb live: post-swap receipt digest = %q, want %q", postSnap.Active.ReceiptSHA256, res.Entry.ReceiptSHA256)
	}
	if candDigest := receipt.DigestBytes(candCUBIN); len(candCUBIN) > 0 && postSnap.Active.CUBINSHA256 != candDigest {
		return res, fmt.Errorf("hillclimb live: post-swap CUBIN digest = %q, want %q", postSnap.Active.CUBINSHA256, candDigest)
	}

	if err := maybeAppendLiveLedger(cfg, res.Entry); err != nil {
		return res, err
	}
	return res, nil
}

func checkHillclimbPTXSync(candPTX, entry string, launch receipt.LaunchContract, override *layout.SyncLaunch) (layout.SyncVerdict, error) {
	if candPTX == "" {
		return "", nil
	}
	mod, err := ptx.ParseBytes([]byte(candPTX))
	if err != nil {
		return "", fmt.Errorf("checksync: parse PTX: %w", err)
	}
	var kernel *ptx.Kernel
	for _, k := range mod.Kernels {
		if k.Name == entry {
			kernel = k
			break
		}
	}
	if kernel == nil {
		return "", fmt.Errorf("checksync: kernel %q not found in PTX", entry)
	}
	var syncLaunch layout.SyncLaunch
	if override != nil {
		syncLaunch = *override
	} else {
		syncLaunch = layout.SyncLaunch{
			Block: [3]int{int(launch.Block[0]), int(launch.Block[1]), int(launch.Block[2])},
		}
		if launch.Grid.Mode == receipt.GridFixed {
			syncLaunch.Grid = [3]int{int(launch.Grid.Dims[0]), int(launch.Grid.Dims[1]), int(launch.Grid.Dims[2])}
		}
	}
	res, err := layout.CheckSync(kernel, syncLaunch)
	if err != nil {
		return "", fmt.Errorf("checksync: %w", err)
	}
	switch res.Verdict {
	case layout.SyncAccepted, layout.SyncNoBarriers:
		return res.Verdict, nil
	case layout.SyncRejected:
		if res.Witness != nil {
			return res.Verdict, fmt.Errorf("checksync rejected (%s lines %v): %s", res.Witness.Check, res.Witness.Lines, res.Witness.Message)
		}
		return res.Verdict, errors.New("checksync rejected candidate")
	case layout.SyncUnsupported:
		if strings.Contains(candPTX, "mbarrier") {
			if res.Witness != nil {
				return res.Verdict, fmt.Errorf("checksync unsupported (%s lines %v): %s", res.Witness.Check, res.Witness.Lines, res.Witness.Message)
			}
			return res.Verdict, errors.New("checksync unsupported for mbarrier candidate")
		}
		return res.Verdict, nil
	default:
		return res.Verdict, fmt.Errorf("checksync unexpected verdict %q", res.Verdict)
	}
}

func loadHillclimbCUBIN(path string, inline []byte) ([]byte, error) {
	if len(inline) > 0 {
		return bytes.Clone(inline), nil
	}
	if path == "" {
		return nil, nil
	}
	return kernelcheck.ReadCubin(path)
}

func fetchDebugSnapshot(ctx context.Context, client *http.Client, endpoint string) (*serve.DebugSnapshot, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, endpoint+"/debug/gpuvis", nil)
	if err != nil {
		return nil, err
	}
	resp, err := client.Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	body, err := io.ReadAll(io.LimitReader(resp.Body, 16<<20))
	if err != nil {
		return nil, err
	}
	if resp.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("GET /debug/gpuvis: status %d: %s", resp.StatusCode, strings.TrimSpace(string(body)))
	}
	var snap serve.DebugSnapshot
	if err := json.Unmarshal(body, &snap); err != nil {
		return nil, fmt.Errorf("decode /debug/gpuvis: %w", err)
	}
	return &snap, nil
}

func postDebugHotSwap(ctx context.Context, client *http.Client, endpoint string, q httpapi.Request) (int, *httpapi.Response, error) {
	payload, err := json.Marshal(q)
	if err != nil {
		return 0, nil, err
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, endpoint+"/debug/hotswap", bytes.NewReader(payload))
	if err != nil {
		return 0, nil, err
	}
	req.Header.Set("Content-Type", "application/json")
	resp, err := client.Do(req)
	if err != nil {
		return 0, nil, err
	}
	defer resp.Body.Close()
	body, err := io.ReadAll(io.LimitReader(resp.Body, 4<<20))
	if err != nil {
		return resp.StatusCode, nil, err
	}
	var out httpapi.Response
	if err := json.Unmarshal(body, &out); err != nil {
		return resp.StatusCode, nil, fmt.Errorf("decode /debug/hotswap (%d): %w", resp.StatusCode, err)
	}
	return resp.StatusCode, &out, nil
}

func maybeAppendLiveLedger(cfg hillclimbLiveConfig, entry hillclimbEntry) error {
	if cfg.LedgerPath == "" {
		return nil
	}
	opts := hillclimbOptions{
		base:      cfg.BaseCUBINPath,
		candidate: cfg.CandidateCUBINPath,
		ledger:    cfg.LedgerPath,
	}
	if err := appendHillclimb(opts, entry); err != nil {
		return fmt.Errorf("hillclimb live: ledger: %w", err)
	}
	return nil
}

// loadLiveFileOrEmpty reads a UTF-8 text file if path is non-empty.
func loadLiveFileOrEmpty(path string) (string, error) {
	if path == "" {
		return "", nil
	}
	b, err := os.ReadFile(path)
	if err != nil {
		return "", err
	}
	return string(b), nil
}
