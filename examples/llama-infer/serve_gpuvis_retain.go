package main

import (
	"context"
	"crypto/sha256"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"mime"
	"net"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/tmc/lib/nvidia/x/obs/cuptix"
)

type retainTPGPUVisOptions struct {
	endpoint, mode, producer, metrics, out string
	session, device, cubin                 string
	pid, generation                        uint64
	timeout                                time.Duration
}

type retainedTPGPUVisReceipt struct {
	Schema         string              `json:"schema"`
	Mode           string              `json:"mode"`
	Launch         serveTPGPUVisLaunch `json:"launch"`
	Timeline       string              `json:"timeline"`
	TimelineSHA256 string              `json:"timeline_sha256"`
	JournalDir     string              `json:"journal_dir"`
	MetricsDir     string              `json:"metrics_dir,omitempty"`
	Files          map[string]string   `json:"files"`
}

func runRetainTPGPUVis(ctx context.Context, args []string, out io.Writer) error {
	fs := flag.NewFlagSet("retain-tp-gpuvis", flag.ContinueOnError)
	fs.Usage = func() {
		fmt.Fprintln(fs.Output(), "Retain one finalized rank-0 GPUVis acquisition after the serving request and CUPTI finalization.")
		fmt.Fprintln(fs.Output(), "Supply LLAMA_GPUVIS_TOKEN in the environment. Use each receipt's exact timeline SHA-256 with pair-tp-gpuvis.")
		fmt.Fprintln(fs.Output(), "Counters require a prepared collection plan and the collecting CUPTI version. An incomplete directory has no receipt. Preserve it for review and use a new destination for a retry.")
		fs.PrintDefaults()
	}
	var opts retainTPGPUVisOptions
	fs.StringVar(&opts.endpoint, "server", "", "serving origin, HTTPS or loopback HTTP")
	fs.StringVar(&opts.mode, "mode", "", "expected acquisition mode: pc or counters")
	fs.StringVar(&opts.producer, "producer-dir", "", "owned publisher directory with the finalized journal and modules")
	fs.StringVar(&opts.metrics, "metrics-dir", "", "native counter metrics directory, required in counters mode")
	fs.StringVar(&opts.out, "out-dir", "", "new private archive directory")
	fs.StringVar(&opts.session, "session", "", "expected 16-byte lowercase injector session")
	fs.StringVar(&opts.device, "device", "", "expected rank-0 CUDA device UUID as cuda: plus lowercase hexadecimal")
	fs.StringVar(&opts.cubin, "cubin-sha256", "", "expected loaded ServeEmbed CUBIN SHA-256")
	fs.Uint64Var(&opts.pid, "pid", 0, "expected live serving worker PID")
	fs.Uint64Var(&opts.generation, "generation", 0, "expected live serving worker generation from its handshake")
	fs.DurationVar(&opts.timeout, "timeout", 15*time.Second, "deadline for the authenticated snapshot request")
	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return nil
		}
		return err
	}
	if fs.NArg() != 0 {
		return errors.New("retain-tp-gpuvis accepts flags only")
	}
	receipt, err := retainTPGPUVis(ctx, opts, os.Getenv("LLAMA_GPUVIS_TOKEN"), cuptix.IdentifyCubin, (&serveTPGPUVisSource{}).evaluateTPGPUVisCounterImage)
	if err != nil {
		return err
	}
	return json.NewEncoder(out).Encode(receipt)
}

func retainTPGPUVis(ctx context.Context, opts retainTPGPUVisOptions, token string, identify func([]byte, int) (cuptix.CubinIdentity, error), evaluate tpGPUVisCounterEvaluator) (retainedTPGPUVisReceipt, error) {
	var receipt retainedTPGPUVisReceipt
	if opts.producer == "" || opts.out == "" || opts.pid == 0 || opts.generation == 0 || opts.timeout <= 0 ||
		!tpPublisherHex(opts.session, 16) || !strings.HasPrefix(opts.device, "cuda:") ||
		!tpPublisherHex(strings.TrimPrefix(opts.device, "cuda:"), 16) || !tpPublisherHex(opts.cubin, 32) {
		return receipt, errors.New("retention requires producer and output directories, positive timeout and pinned PID, generation, session, device UUID and CUBIN")
	}
	if (opts.mode != "pc" && opts.mode != "counters") || (opts.mode == "counters") != (opts.metrics != "") {
		return receipt, errors.New("use pc mode without a metrics directory or counters mode with one")
	}
	if _, err := os.Lstat(opts.out); !errors.Is(err, os.ErrNotExist) {
		return receipt, errors.New("retention requires an unused output directory")
	}
	timeline, err := fetchTPGPUVisTimeline(ctx, opts.endpoint, token, opts.timeout)
	if err != nil {
		return receipt, err
	}
	if err := os.Mkdir(opts.out, 0700); err != nil {
		return receipt, err
	}
	// The receipt marks publication. Leave incomplete data for review and
	// never re-resolve the operator's destination for recursive deletion.
	receipt = retainedTPGPUVisReceipt{
		Schema: "llama-infer-tp-gpuvis-retention/v1", Mode: opts.mode, Timeline: "timeline.json",
		JournalDir: "producer", Files: make(map[string]string),
	}
	write := func(rel string, data []byte) error {
		f, err := os.OpenFile(filepath.Join(opts.out, rel), os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0600)
		if err != nil {
			return err
		}
		_, writeErr := f.Write(data)
		if err := errors.Join(writeErr, f.Sync(), f.Close()); err != nil {
			return err
		}
		receipt.Files[rel] = fmt.Sprintf("%x", sha256.Sum256(data))
		return nil
	}
	if err := write(receipt.Timeline, timeline); err != nil {
		return receipt, err
	}
	receipt.TimelineSHA256 = receipt.Files[receipt.Timeline]
	timelinePath := filepath.Join(opts.out, receipt.Timeline)
	verified, err := readPairedTPGPUVisRun(timelinePath, receipt.TimelineSHA256, opts.producer, opts.metrics, identify, evaluate)
	if err != nil {
		return receipt, fmt.Errorf("verify live rank-0 GPUVis: %w", err)
	}
	id := verified.Launch
	if id.Session != opts.session || id.Process != opts.pid || id.ProcessGeneration != opts.generation || id.Device != opts.device || id.CubinSHA256 != opts.cubin {
		return receipt, errors.New("live GPUVis launch does not match the pinned serving worker or artifact")
	}
	receipt.Launch = id
	copyFile := func(dir, src, dst string) error {
		data, err := readTPProfileFile(filepath.Join(dir, src))
		if err != nil {
			return err
		}
		return write(dst, data)
	}
	producer := filepath.Join(opts.out, receipt.JournalDir)
	if err := os.MkdirAll(filepath.Join(producer, "modules"), 0700); err != nil {
		return receipt, err
	}
	for _, name := range []string{"capture.journal", filepath.Join("modules", verified.moduleFile)} {
		if err := copyFile(opts.producer, name, filepath.Join(receipt.JournalDir, name)); err != nil {
			return receipt, err
		}
	}
	var metrics string
	if opts.mode == "pc" {
		const name = "acquisition.json"
		if err := copyFile(opts.producer, name, filepath.Join(receipt.JournalDir, name)); err != nil {
			return receipt, err
		}
	} else {
		receipt.MetricsDir = "metrics"
		metrics = filepath.Join(opts.out, receipt.MetricsDir)
		if err := os.Mkdir(metrics, 0700); err != nil {
			return receipt, err
		}
		base := fmt.Sprintf("metrics-%d-%d", id.Process, id.ProcessGeneration)
		names := []string{base + ".json", fmt.Sprintf("%s-%d.cdi", base, *verified.counterImage)}
		plan, err := readTPGPUVisRangePlan(opts.metrics, id.Session)
		if err != nil {
			return receipt, err
		}
		if plan != nil {
			if err := os.Mkdir(filepath.Join(metrics, plan.Chip), 0700); err != nil {
				return receipt, err
			}
			names = append(names, "plan.json", "request.txt", filepath.Join(plan.Chip, "request.txt"),
				filepath.Join(plan.Chip, "config.bin"), filepath.Join(plan.Chip, "names.txt"))
		}
		for _, name := range names {
			if err := copyFile(opts.metrics, name, filepath.Join(receipt.MetricsDir, name)); err != nil {
				return receipt, err
			}
		}
	}
	archived, err := readPairedTPGPUVisRun(timelinePath, receipt.TimelineSHA256, producer, metrics, identify, evaluate)
	if err != nil {
		return receipt, fmt.Errorf("verify archived rank-0 GPUVis: %w", err)
	}
	if archived.Launch != verified.Launch {
		return receipt, errors.New("archived GPUVis launch changed during retention")
	}
	if err := writeTPGPUVisJSON(opts.out, "receipt.json", receipt); err != nil {
		return receipt, err
	}
	return receipt, nil
}

func fetchTPGPUVisTimeline(ctx context.Context, origin, token string, timeout time.Duration) ([]byte, error) {
	if token == "" {
		return nil, errors.New("LLAMA_GPUVIS_TOKEN is required")
	}
	endpoint, err := url.Parse(origin)
	if err != nil || endpoint.Host == "" || endpoint.User != nil || endpoint.RawQuery != "" || endpoint.Fragment != "" ||
		(endpoint.Path != "" && endpoint.Path != "/") {
		return nil, errors.New("invalid serving origin")
	}
	if endpoint.Scheme != "https" && (endpoint.Scheme != "http" || !net.ParseIP(endpoint.Hostname()).IsLoopback()) {
		return nil, errors.New("GPUVis origin requires HTTPS or a loopback IP for HTTP")
	}
	endpoint.Path, endpoint.RawQuery = serveGPUVisPath, "rank=0"
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, endpoint.String(), nil)
	if err != nil {
		return nil, err
	}
	req.Header.Set("Authorization", "Bearer "+token)
	req.Header.Set("Accept", "application/json")
	transport := &http.Transport{DisableCompression: true}
	defer transport.CloseIdleConnections()
	client := &http.Client{
		Transport: transport, Timeout: timeout,
		CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse },
	}
	res, err := client.Do(req)
	if err != nil {
		return nil, err
	}
	defer res.Body.Close()
	if res.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("GPUVis rank-0 snapshot returned HTTP %d", res.StatusCode)
	}
	mediaType, _, err := mime.ParseMediaType(res.Header.Get("Content-Type"))
	if err != nil || mediaType != "application/json" || res.Header.Get("Cache-Control") != "no-store" ||
		res.Header.Get("Content-Encoding") != "" {
		return nil, errors.New("GPUVis rank-0 snapshot is not an unencoded, no-store JSON response")
	}
	data, err := io.ReadAll(io.LimitReader(res.Body, tpProfileFileLimit+1))
	if err != nil {
		return nil, err
	}
	if len(data) > tpProfileFileLimit {
		return nil, errors.New("GPUVis rank-0 snapshot exceeds the retention limit")
	}
	return data, nil
}
