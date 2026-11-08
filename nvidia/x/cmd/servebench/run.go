package main

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"math/rand/v2"
	"net/http"
	"os"
	"runtime"
	"runtime/debug"
	"slices"
	"strconv"
	"strings"
	"sync"
	"time"
)

func runCmd(args []string, stdout, stderr io.Writer) error {
	fs := flag.NewFlagSet("run", flag.ContinueOnError)
	fs.SetOutput(stderr)
	var (
		url           = fs.String("url", "", "server base `URL`, without /v1")
		api           = fs.String("api", "completions", "endpoint: completions or chat")
		engine        = fs.String("engine", "", "engine `name` (required)")
		engVersion    = fs.String("engine-version", "", "engine version")
		engCommit     = fs.String("engine-commit", "", "engine source commit")
		engPIDs       = fs.String("engine-pid", "", "comma-separated `pids` of the engine; their descendants count as the engine")
		model         = fs.String("model", "", "model `id`, such as a Hugging Face repo (required)")
		revision      = fs.String("model-revision", "", "model revision")
		dtype         = fs.String("dtype", "", "weight dtype served (required)")
		served        = fs.String("served-model", "", "model name sent in requests (default -model)")
		seed          = fs.Uint64("seed", 1, "workload seed")
		repeat        = fs.Int("repeat", 0, "repeat `index`; each repeat draws its own prompts")
		allowHits     = fs.Bool("allow-prefix-hits", false, "keep points whose prefix-cache hit rate exceeds 1% valid")
		allowMiss     = fs.Bool("allow-missing-prefix-metrics", false, "keep vLLM and SGLang points valid without prefix-cache metrics")
		n             = fs.Int("n", 100, "measured requests per load point")
		warmup        = fs.Int("warmup", 4, "unmeasured requests before each load point")
		plen          = fs.String("prompt-len", "uniform:200:400", "prompt length in words: N, uniform:LO:HI or normal:MEAN:SD")
		olen          = fs.String("output-len", "128", "output length in tokens (max_tokens), same forms")
		dataset       = fs.String("dataset", "", "JSON Lines `file` of {\"prompt\", \"max_tokens\"}; overrides -prompt-len, -output-len, -n")
		temp          = fs.Float64("temperature", 0, "sampling temperature")
		ignoreEOS     = fs.Bool("ignore-eos", true, "ask the server to generate exactly max_tokens")
		conc          = fs.String("concurrency", "1", "comma-separated concurrency `levels`")
		rate          = fs.Float64("rate", 0, "Poisson request rate per second, capped by concurrency; 0 for closed loop")
		sloTTFT       = fs.Duration("slo-ttft", time.Second, "goodput limit on time to first token")
		sloTPOT       = fs.Duration("slo-tpot", 100*time.Millisecond, "goodput limit on time per output token")
		timeout       = fs.Duration("timeout", 10*time.Minute, "per-request timeout")
		gpuIndex      = fs.Int("gpu", 0, "measured GPU `index`")
		smiPath       = fs.String("nvidia-smi", "nvidia-smi", "nvidia-smi `path`")
		every         = fs.Duration("sample-every", 0, "in-window GPU process sampling interval (0 to sample only between points)")
		procRoot      = fs.String("proc-root", "", "procfs `root` for mid-run contention timeline (defaults to /proc with default -nvidia-smi)")
		timelineEvery = fs.Duration("timeline-every", 25*time.Millisecond, "mid-run /proc contention timeline interval (0 to disable)")
		unifiedMem    = fs.Bool("unified-memory", false, "check host-CPU contention on unified-memory GPUs (enabled on GB10)")
		recordProfile = fs.String("record-profile", "", "write privacy-preserving traffic profile JSON to `file`")
		replayProfile = fs.String("replay-profile", "", "replay synthetic prompts from traffic profile `file` or preset")
		out           = fs.String("o", "", "write the record to `file` (default stdout)")
		dryRun        = fs.Bool("dry-run", false, "print the workload and first request body; send nothing")
	)
	if err := fs.Parse(args); err != nil {
		return err
	}
	if fs.NArg() != 0 {
		return fmt.Errorf("run: unexpected arguments %q", fs.Args())
	}
	if *url == "" || *engine == "" || *model == "" || *dtype == "" {
		return errors.New("run: -url, -engine, -model and -dtype are required")
	}
	if *n <= 0 && *dataset == "" {
		return fmt.Errorf("run: bad -n %d", *n)
	}
	if *repeat < 0 {
		return fmt.Errorf("run: bad -repeat %d", *repeat)
	}
	if *api != "chat" && *api != "completions" {
		return fmt.Errorf("run: bad -api %q", *api)
	}
	levels, err := parseInts(*conc)
	if err != nil {
		return fmt.Errorf("run: -concurrency: %w", err)
	}
	pids, err := parseInts(*engPIDs)
	if err != nil && *engPIDs != "" {
		return fmt.Errorf("run: -engine-pid: %w", err)
	}
	if *served == "" {
		*served = *model
	}

	w := &Workload{
		API: *api, Seed: *seed, Repeat: *repeat, N: *n, Warmup: *warmup, PromptLen: *plen, OutputLen: *olen,
		Temperature: *temp, IgnoreEOS: *ignoreEOS, Concurrency: levels, Rate: *rate,
		SLOTTFT: sloTTFT.Seconds(), SLOTPOT: sloTPOT.Seconds(),
	}
	var sets, sets0 []promptSet
	var replayedProf *TrafficProfile
	if *replayProfile != "" {
		prof, err := ReadTrafficProfile(*replayProfile)
		if err != nil {
			if preset, pErr := PresetTrafficProfile(*replayProfile); pErr == nil {
				prof = preset
			} else {
				return fmt.Errorf("run: -replay-profile: %w", err)
			}
		}
		replayedProf = prof
		if !flagPassed(fs, "n") && prof.N > 0 {
			*n = prof.N
			w.N = prof.N
		}
		if !flagPassed(fs, "warmup") && prof.Warmup >= 0 {
			*warmup = prof.Warmup
			w.Warmup = prof.Warmup
		}
		if !flagPassed(fs, "concurrency") && len(prof.Concurrency) > 0 {
			levels = slices.Clone(prof.Concurrency)
			w.Concurrency = levels
		}
		if !flagPassed(fs, "rate") && prof.Rate > 0 {
			*rate = prof.Rate
			w.Rate = prof.Rate
		}
		sets, err = ReplayTrafficProfile(prof, *seed, *repeat, len(levels), *warmup, *n)
		if err != nil {
			return fmt.Errorf("run: -replay-profile: %w", err)
		}
		sets0 = sets
		if *repeat != 0 {
			sets0, err = ReplayTrafficProfile(prof, *seed, 0, len(levels), *warmup, *n)
			if err != nil {
				return fmt.Errorf("run: -replay-profile: %w", err)
			}
		}
	} else if *dataset != "" {
		ps, sum, err := readDataset(*dataset)
		if err != nil {
			return fmt.Errorf("run: %w", err)
		}
		sets, err = datasetSets(ps, len(levels), *warmup)
		if err != nil {
			return fmt.Errorf("run: %w", err)
		}
		sets0 = sets
		w.Dataset, w.DatasetHash, w.N, w.PromptLen, w.OutputLen = *dataset, sum, len(sets[0].measured), "", ""
	} else {
		pd, err := parseDist(*plen)
		if err != nil {
			return fmt.Errorf("run: -prompt-len: %w", err)
		}
		od, err := parseDist(*olen)
		if err != nil {
			return fmt.Errorf("run: -output-len: %w", err)
		}
		sets = syntheticSets(*seed, *repeat, len(levels), *warmup, *n, pd, od)
		if err := distinctSets(sets); err != nil {
			return fmt.Errorf("run: prompts repeat: %w", err)
		}
		sets0 = sets
		if *repeat != 0 {
			sets0 = syntheticSets(*seed, 0, len(levels), *warmup, *n, pd, od)
		}
	}
	w.hash(sets0)
	_ = replayedProf

	base := strings.TrimSuffix(*url, "/")
	endpoint := base + "/v1/completions"
	if *api == "chat" {
		endpoint = base + "/v1/chat/completions"
	}
	if *dryRun {
		if *recordProfile != "" {
			prof := BuildTrafficProfile("", w, sets, nil)
			if err := WriteTrafficProfile(*recordProfile, prof); err != nil {
				return fmt.Errorf("run: -record-profile: %w", err)
			}
		}
		return printDryRun(stdout, w, endpoint, *served, sets)
	}
	maxConc := 1
	for _, c := range levels {
		maxConc = max(maxConc, c)
	}
	client := &http.Client{Transport: &http.Transport{
		MaxIdleConns:        maxConc,
		MaxIdleConnsPerHost: maxConc,
		DisableCompression:  true,
	}}

	s := smi{path: *smiPath}
	gpu := s.gpu(*gpuIndex)
	s.unified = gpu.unified()
	toolkit, cublasltVer, nvrtcVer, cudaLibs := s.probeCUDALibs(pids)
	host, _ := os.Hostname()
	rec := &Record{
		Schema:          schema,
		Engine:          Engine{Name: *engine, Version: *engVersion, Commit: *engCommit, URL: base, PIDs: pids, Reported: probe(client, base)},
		Model:           Model{ID: *model, Revision: *revision, DType: *dtype, Served: *served},
		GPU:             gpu,
		Host:            host,
		Tool:            toolVersion(),
		CUDAToolkit:     toolkit,
		CuBLASLtVersion: cublasltVer,
		NVRTCVersion:    nvrtcVer,
		CUDALibs:        cudaLibs,

		AllowPrefixHits:           *allowHits,
		AllowMissingPrefixMetrics: *allowMiss,
	}
	rec.Workload = *w

	var mu sync.Mutex
	sample := func(when string) {
		sm := s.sample(when, pids)
		mu.Lock()
		rec.GPUSamples = append(rec.GPUSamples, sm)
		mu.Unlock()
	}
	rec.Start = time.Now().UTC()
	var tlScanner *ContentionTimelineScanner
	effectiveProc := *procRoot
	if effectiveProc == "" && *smiPath == "nvidia-smi" {
		if info, err := os.Stat("/proc"); err == nil && info.IsDir() {
			effectiveProc = "/proc"
		}
	}
	if *timelineEvery > 0 && effectiveProc != "" {
		tlScanner = NewContentionTimelineScanner(ContentionTimelineConfig{
			ProcRoot:      effectiveProc,
			GPUIndex:      *gpuIndex,
			EnginePIDs:    pids,
			Interval:      *timelineEvery,
			UnifiedMemory: *unifiedMem || isUnifiedMemoryGPU(rec.GPU),
		})
		tlScanner.Start()
	}
	stop := make(chan struct{})
	var sampler sync.WaitGroup
	if *every > 0 {
		sampler.Go(func() {
			t := time.NewTicker(*every)
			defer t.Stop()
			for {
				select {
				case <-stop:
					return
				case <-t.C:
					sample("during")
				}
			}
		})
	}

	ctx := context.Background()
	for k, c := range levels {
		set := sets[k]
		if len(set.warm) > 0 {
			runPoint(ctx, client, endpoint, w, *served, set.warm, c, 0, *seed, *timeout)
		}
		sample("before")
		before, errBefore := scrapeMetrics(client, base)
		p := runPoint(ctx, client, endpoint, w, *served, set.measured, c, *rate, *seed, *timeout)
		after, errAfter := scrapeMetrics(client, base)
		sample("after")
		p.PromptSet = w.setHash(set.measured)
		for _, pr := range set.measured {
			p.PromptWords += pr.words
			p.MaxTokens += pr.MaxTokens
		}
		p.PrefixCache = prefixCache(before, after, errBefore, errAfter)
		p.PrefixCache.RequiredBy = cacheEngine(*engine, rec.Engine.Reported["/v1/models"], before, after)
		p.PrefixCache.Required = p.PrefixCache.RequiredBy != ""
		p.checkPrefixCache(*allowHits, *allowMiss)
		rec.Points = append(rec.Points, *p)
		fmt.Fprintln(stderr, pointLine(p))
	}

	close(stop)
	sampler.Wait()
	rec.End = time.Now().UTC()
	if tlScanner != nil {
		rec.ContentionTimeline = tlScanner.Stop()
		if len(rec.ContentionTimeline.LoadedLibraries) > 0 {
			rec.Engine.LoadedLibraries = rec.ContentionTimeline.LoadedLibraries
		}
	}
	rec.contention()
	rec.SystemInfo = buildRecordSystemInfo(rec, *gpuIndex, s)
	if *recordProfile != "" {
		prof := BuildTrafficProfile("", w, sets, rec.Points)
		if err := WriteTrafficProfile(*recordProfile, prof); err != nil {
			return fmt.Errorf("run: -record-profile: %w", err)
		}
	}

	data, err := json.MarshalIndent(rec, "", "  ")
	if err != nil {
		return err
	}
	data = append(data, '\n')
	if *out == "" {
		_, err = stdout.Write(data)
	} else if err = os.WriteFile(*out, data, 0o666); err == nil {
		err = printSummary(stdout, rec)
	}
	if err != nil {
		return err
	}
	bad := 0
	for _, p := range rec.Points {
		if !p.Valid {
			bad++
		}
	}
	if bad > 0 {
		return fmt.Errorf("run: %d of %d load points invalid; record written", bad, len(rec.Points))
	}
	return nil
}

// runPoint sends prompts with at most conc in flight. With rate > 0,
// request i is not sent before the i'th arrival of a seeded Poisson
// process; otherwise each worker sends its next request as soon as its
// previous one ends.
func runPoint(ctx context.Context, client *http.Client, endpoint string, w *Workload, model string, prompts []prompt, conc int, rate float64, seed uint64, timeout time.Duration) *Point {
	p := &Point{Concurrency: conc, Rate: rate, Requests: make([]Request, len(prompts))}
	arrivals := make([]time.Duration, len(prompts))
	if rate > 0 {
		r := rand.New(rand.NewPCG(seed, 0xa441a1))
		var t float64
		for i := range arrivals {
			arrivals[i] = time.Duration(t * float64(time.Second))
			t += r.ExpFloat64() / rate
		}
	}
	next := make(chan int)
	var wg sync.WaitGroup
	p.Start = time.Now()
	for range conc {
		wg.Go(func() {
			for i := range next {
				if d := time.Until(p.Start.Add(arrivals[i])); d > 0 {
					time.Sleep(d)
				}
				r := &p.Requests[i]
				r.Index, r.PromptWords, r.MaxTokens = i, prompts[i].words, prompts[i].MaxTokens
				r.StartOffset = time.Since(p.Start).Seconds()
				rctx, cancel := context.WithTimeout(ctx, timeout)
				do(rctx, client, endpoint, w.body(model, prompts[i]), r)
				cancel()
			}
		})
	}
	for i := range prompts {
		next <- i
	}
	close(next)
	wg.Wait()
	p.End = time.Now()
	// UTC strips the monotonic reading, so take the duration first.
	p.Summary, p.Invalid = summarize(p.Requests, p.End.Sub(p.Start).Seconds(), w)
	p.Valid = p.Summary != nil
	p.Start, p.End = p.Start.UTC(), p.End.UTC()
	return p
}

// printDryRun prints what a run would send: the workload, the endpoint,
// each point's prompt-set hash and the first request body.
func printDryRun(stdout io.Writer, w *Workload, endpoint, model string, sets []promptSet) error {
	data, err := json.MarshalIndent(w, "", "  ")
	if err != nil {
		return err
	}
	fmt.Fprintf(stdout, "dry run: %d requests per point to %s\n", len(sets[0].measured), endpoint)
	fmt.Fprintf(stdout, "workload %s\n", data)
	for k, s := range sets {
		fmt.Fprintf(stdout, "point %d concurrency %d prompt_set_sha256 %s\n", k, w.Concurrency[k], w.setHash(s.measured))
	}
	fmt.Fprintf(stdout, "first request %s\n", w.body(model, sets[0].measured[0]))
	return nil
}

// probe records what the server says about itself.
func probe(client *http.Client, base string) map[string]json.RawMessage {
	m := map[string]json.RawMessage{}
	for _, path := range []string{"/version", "/v1/models"} {
		ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
		req, _ := http.NewRequestWithContext(ctx, "GET", base+path, nil)
		resp, err := client.Do(req)
		if err == nil {
			data, _ := io.ReadAll(io.LimitReader(resp.Body, 64<<10))
			resp.Body.Close()
			if resp.StatusCode == http.StatusOK && json.Valid(data) {
				m[path] = data
			}
		}
		cancel()
	}
	return m
}

func toolVersion() string {
	bi, ok := debug.ReadBuildInfo()
	if !ok {
		return "servebench"
	}
	v := "servebench " + bi.Main.Version
	for _, s := range bi.Settings {
		if s.Key == "vcs.revision" || s.Key == "vcs.modified" && s.Value == "true" {
			v += " " + s.Key + "=" + s.Value
		}
	}
	return v
}

func parseInts(s string) ([]int, error) {
	var xs []int
	for f := range strings.SplitSeq(s, ",") {
		x, err := strconv.Atoi(strings.TrimSpace(f))
		if err != nil || x <= 0 {
			return nil, fmt.Errorf("bad value %q", f)
		}
		xs = append(xs, x)
	}
	return xs, nil
}

func flagPassed(fs *flag.FlagSet, name string) bool {
	found := false
	fs.Visit(func(f *flag.Flag) {
		if f.Name == name {
			found = true
		}
	})
	return found
}

func buildRecordSystemInfo(rec *Record, gpuIndex int, s smi) *SystemInfo {
	info := &SystemInfo{
		Host:               rec.Host,
		OS:                 runtime.GOOS,
		Arch:               runtime.GOARCH,
		GPUIndex:           gpuIndex,
		CUDAToolkitVersion: rec.CUDAToolkit,
		CuBLASLtVersion:    rec.CuBLASLtVersion,
		NVRTCVersion:       rec.NVRTCVersion,
		CUDALibs:           rec.CUDALibs,
		EngineName:         rec.Engine.Name,
		GitCommit:          rec.Engine.Commit,
	}
	if rec.GPU != nil {
		info.GPUName = rec.GPU.Name
		info.UUID = rec.GPU.UUID
		info.DriverVersion = rec.GPU.Driver
		if v, err := strconv.ParseUint(rec.GPU.ClockSMMHz, 10, 32); err == nil {
			info.StartSMClockMHz = uint32(v)
			info.EndSMClockMHz = uint32(v)
		}
		if v, err := strconv.ParseUint(rec.GPU.MaxSMMHz, 10, 32); err == nil {
			info.MaxSMClockMHz = uint32(v)
		}
		if f, err := strconv.ParseFloat(rec.GPU.PowerLimitW, 64); err == nil {
			info.PowerLimitMW = uint32(f*1000.0 + 0.5)
		}
	}
	if endGPU := s.gpu(gpuIndex); endGPU != nil {
		if v, err := strconv.ParseUint(endGPU.ClockSMMHz, 10, 32); err == nil && v > 0 {
			info.EndSMClockMHz = uint32(v)
		}
	}
	parseLoadAvg := func(s string) ([3]float64, bool) {
		var out [3]float64
		f := strings.Fields(s)
		if len(f) < 3 {
			return out, false
		}
		for i := range 3 {
			v, err := strconv.ParseFloat(f[i], 64)
			if err != nil {
				return out, false
			}
			out[i] = v
		}
		return out, true
	}
	var haveStartLoad bool
	for _, sm := range rec.GPUSamples {
		if la, ok := parseLoadAvg(sm.LoadAvg); ok {
			if !haveStartLoad {
				info.HostLoadAvgStart = la
				haveStartLoad = true
			}
			info.HostLoadAvgEnd = la
		}
		for _, a := range sm.HostApps {
			info.HostTopCPUProcs = append(info.HostTopCPUProcs, fmt.Sprintf("%d:%s(%s)", a.PID, a.Name, a.MemMiB))
			if !a.Engine && s.unified {
				info.HostCPUContended = true
			}
		}
	}
	if tl := rec.ContentionTimeline; tl != nil && len(tl.CPUIntervals) > 0 {
		info.HostCPUContended = true
	}
	return info
}
