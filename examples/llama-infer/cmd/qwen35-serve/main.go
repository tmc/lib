// Command qwen35-serve runs pure-Go CUDA inference for Qwen3.5 / Qwen3.8
// hybrid Gated DeltaNet + full-attention checkpoints (such as
// Qwen/Qwen3.8-27B-FP8 and RadixArk/Qwen3.8-27B-NVFP4) in either CLI -parity
// mode or OpenAI-compatible continuous-batching -serve HTTP mode.
//
// Use -exact-replay to opt into the one-token reference path. It fixes the
// reduction order across batch sizes at a substantial throughput cost.
package main

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"log"
	"net/http"
	"os"
	"os/signal"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"syscall"
	"time"
	"unicode/utf8"

	"github.com/tmc/lib/examples/llama-infer/internal/qwen35"
)

type topLogit struct {
	TokenID int32   `json:"token_id"`
	Token   string  `json:"token"`
	Logit   float32 `json:"logit"`
}

type parityOutput struct {
	Model           string     `json:"model"`
	Prompt          string     `json:"prompt"`
	PromptTokens    []int32    `json:"prompt_tokens"`
	GeneratedTokens []int32    `json:"generated_tokens"`
	Text            string     `json:"text"`
	Top5Logits      []topLogit `json:"top5_logits"`
	PrefillMS       float64    `json:"prefill_ms"`
	PrefillTokS     float64    `json:"prefill_tok_s"`
	DecodeMS        float64    `json:"decode_ms"`
	DecodeTokS      float64    `json:"decode_tok_s"`
	GPUWeightBytes  int64      `json:"gpu_weight_bytes"`
	CUDAGraph       bool       `json:"cuda_graph"`
}

func exactReplayFlag(flags *flag.FlagSet) *bool {
	return flags.Bool("exact-replay", false, "Use the slower one-token reference for batch-independent replay")
}

func main() {
	modelDir := flag.String("model", "", "Path to HuggingFace Qwen3.5/Qwen3.8 checkpoint directory")
	modelName := flag.String("model-name", "", "Model name reported by /v1/models (default: basename of -model)")
	parity := flag.Bool("parity", false, "Run single-prompt greedy parity decode and emit JSON")
	serve := flag.Bool("serve", false, "Run OpenAI-compatible HTTP server")
	addr := flag.String("addr", ":8080", "HTTP listen address for -serve")
	prompt := flag.String("prompt", "The capital of France is", "Prompt for -parity mode")
	maxTokens := flag.Int("max-tokens", 32, "Max tokens to generate in -parity mode")
	kvQuant := flag.String("kv-quant", "bf16", "KV cache format: bf16, nvfp4, or mxfp4 (FP4 prefill advances one token per slot at a time)")
	maxBatch := flag.Int("max-batch", 8, "Max concurrent slots (1..8, or 1..16 with FP4 KV; groups of at most 8)")
	maxSeq := flag.Int("max-seq", 4096, "Max sequence length per slot")
	device := flag.Int("device", 0, "CUDA device ordinal")
	useGraph := flag.Bool("graph", true, "Enable CUDA Graph capture/replay for decode")
	selfOptAdvice := flag.String("self-opt-advice", "", "Timed cudaprof advise JSON for experimental GB10 B=1 block-FP8 graph tuning")
	exactReplay := exactReplayFlag(flag.CommandLine)
	batchInvariant := flag.Bool("batch-invariant", false, "Use batch-invariant tensor-core reductions for block-FP8 and NVFP4")
	cooperativeFencedOutputCubin := flag.String("prefill-fp8-cooperative-fenced-output-cubin", "", "Path to the GB10 cooperative DeltaNet and attention output projection cubin")
	cooperativeFencedInputCubin := flag.String("prefill-fp8-cooperative-fenced-input-cubin", "", "Path to the GB10 cooperative Q/K/V and DeltaNet Z cubin")
	cooperativeFencedQKVCubin := flag.String("prefill-fp8-cooperative-fenced-deltanet-qkv-cubin", "", "Path to the GB10 cooperative DeltaNet QKV cubin with explicit shared-slot proxy fences")
	cooperativeQKVCubin := flag.String("prefill-fp8-cooperative-deltanet-qkv-cubin", "", "Path to the qualified GB10 cooperative DeltaNet QKV cubin")
	cooperativeFencedDownCubin := flag.String("prefill-fp8-cooperative-fenced-down-cubin", "", "Path to the GB10 cooperative Down cubin with explicit shared-slot proxy fences")
	cooperativeDownCubin := flag.String("prefill-fp8-cooperative-down-cubin", "", "Path to the qualified GB10 cooperative down-projection cubin")
	cooperativeFencedGateCubin := flag.String("prefill-fp8-cooperative-fenced-gate-cubin", "", "Path to the GB10 cooperative Gate/Up cubin with explicit shared-slot proxy fences")
	cooperativePrefillCubin := flag.String("prefill-fp8-cooperative-cubin", "", "Path to the qualified GB10 cooperative block-FP8 prefill cubin")
	prefillTileFP8Wide := flag.Bool("prefill-fp8-tile-wide", false, "Use staged TMA prefill with wider tiles for the validated 17408-column projection on GB10")
	prefillTileFP8Overlap := flag.Bool("prefill-fp8-tile-overlap", false, "Use experimental staged TMA Tile IR for validated packed block-FP8 shapes on GB10")
	prefillTileFP8Panel := flag.Bool("prefill-fp8-tile-panel", false, "Use experimental TMA Tile IR for validated packed block-FP8 shapes on GB10")
	prefillTileFP8 := flag.Bool("prefill-fp8-tile", false, "Use Tile IR for large packed block-FP8 projections on GB10")
	prefillFP8MMA := flag.Bool("prefill-fp8-mma", false, "Use dynamic FP8 activations for large packed prefill projections")
	prefillFP8Fuse := flag.Bool("prefill-fp8-fuse", false, "Fuse and reuse activation quantization for dense M277 FP8 prefill")
	prefillFP8RegisterRecurrenceCubin := flag.String("prefill-fp8-register-recurrence-cubin", "", "Path to the GB10 M277 DeltaNet recurrence cubin")
	packedPair := flag.Bool("experimental-m7-pair", false, "Enable experimental dense 27B FP8 paired decode for seven active requests")
	mtp := flag.Bool("mtp", false, "Enable experimental dense MTP-1 with one serving slot")
	mtpPair := flag.Bool("mtp-pair", false, "Enable experimental two-token verification for supported dense FP8 or NVFP4 MTP")
	flag.Parse()
	if *mtpPair && !*mtp {
		fmt.Fprintln(os.Stderr, "qwen35-serve: -mtp-pair requires -mtp")
		os.Exit(2)
	}
	if *mtp && (!*serve || *parity || *maxBatch != 1 || *exactReplay || *batchInvariant) {
		fmt.Fprintln(os.Stderr, "qwen35-serve: -mtp requires -serve -max-batch=1 and both exact modes off")
		os.Exit(2)
	}

	maxSlots := 8
	switch *kvQuant {
	case "nvfp4", "mxfp4":
		maxSlots = 16
	}
	if *maxBatch < 1 || *maxBatch > maxSlots {
		fmt.Fprintf(os.Stderr, "qwen35-serve: -max-batch must be in [1, %d] for -kv-quant=%s\n", maxSlots, *kvQuant)
		os.Exit(2)
	}

	if *modelDir == "" || (!*parity && !*serve) {
		fmt.Fprintln(os.Stderr, "usage: qwen35-serve -model <dir> (-parity [-prompt ...] [-max-tokens 32] | -serve [-addr :8080])")
		os.Exit(2)
	}
	if *packedPair && *kvQuant != "" && *kvQuant != "bf16" {
		log.Fatal("-experimental-m7-pair requires -kv-quant=bf16")
	}
	if *packedPair && (!*serve || *parity || *maxBatch != 8 || *exactReplay || *batchInvariant) {
		log.Fatal("-experimental-m7-pair requires -serve -max-batch=8 with exact modes off")
	}
	if *modelName == "" {
		*modelName = filepath.Base(*modelDir)
	}

	tLoad := time.Now()
	tok, err := qwen35.LoadTokenizer(*modelDir)
	if err != nil {
		log.Fatalf("load tokenizer: %v", err)
	}
	eng, err := qwen35.NewEngine(*modelDir, qwen35.EngineOptions{
		DeviceOrdinal:                          *device,
		KVQuant:                                *kvQuant,
		MaxBatch:                               *maxBatch,
		MaxSeqLen:                              *maxSeq,
		UseCUDAGraph:                           *useGraph,
		SelfOptAdvice:                          *selfOptAdvice,
		ExactReplay:                            *exactReplay,
		BatchInvariant:                         *batchInvariant,
		PrefillFP8MMA:                          *prefillFP8MMA,
		PrefillFP8Fuse:                         *prefillFP8Fuse,
		PrefillFP8RegisterRecurrenceCubin:      *prefillFP8RegisterRecurrenceCubin,
		PrefillTileFP8:                         *prefillTileFP8,
		PrefillTileFP8Panel:                    *prefillTileFP8Panel,
		PrefillTileFP8Overlap:                  *prefillTileFP8Overlap,
		PrefillTileFP8Wide:                     *prefillTileFP8Wide,
		PrefillFP8CooperativeCubin:             *cooperativePrefillCubin,
		PrefillFP8CooperativeFencedGateCubin:   *cooperativeFencedGateCubin,
		PrefillFP8CooperativeDownCubin:         *cooperativeDownCubin,
		PrefillFP8CooperativeFencedDownCubin:   *cooperativeFencedDownCubin,
		PrefillFP8CooperativeQKVCubin:          *cooperativeQKVCubin,
		PrefillFP8CooperativeFencedQKVCubin:    *cooperativeFencedQKVCubin,
		PrefillFP8CooperativeFencedOutputCubin: *cooperativeFencedOutputCubin,
		PrefillFP8CooperativeFencedInputCubin:  *cooperativeFencedInputCubin,
		MTP:                                    *mtp,
		MTPPair:                                *mtpPair,
	})
	if err != nil {
		log.Fatalf("init engine: %v", err)
	}
	var owner qwen35.PackedM7
	var serveErr error
	joined := true
	defer func() {
		// The supervisor owns teardown if the scheduler cannot join.
		if joined {
			if owner == nil {
				eng.Close()
			} else if err := owner.Close(); err == nil {
				eng.Close()
			} else {
				serveErr = errors.Join(serveErr, err)
			}
		}
		if serveErr != nil {
			log.Print(serveErr)
			os.Exit(1)
		}
	}()

	log.Printf("loaded %s in %s (gpu_weights=%.2f GiB, gpu_kv_bytes=%d, kv_format=%s, graph=%v)",
		*modelName, time.Since(tLoad).Round(time.Millisecond),
		float64(eng.GPUWeightBytes())/(1024*1024*1024), eng.GPUKVBytes(), *kvQuant, *useGraph)

	if *parity {
		if err := runParity(eng, tok, *modelName, *prompt, *maxTokens, *useGraph); err != nil {
			serveErr = fmt.Errorf("parity: %w", err)
		}
		return
	}

	var stepper batchStepper = eng
	if *packedPair {
		owner, err = qwen35.NewPackedM7(eng, *modelDir, tok.IsStopToken)
		if err != nil {
			serveErr = fmt.Errorf("init packed paired decoder: %w", err)
			return
		}
		stepper = owner
	}
	srv := newBatchServer(stepper, tok, *modelName, *maxBatch, *maxSeq)
	if owner != nil {
		srv.retireDraft = owner.RetireSlot
		srv.pair = func(tokens, slots, positions []int32, stopOnEOS []bool, permitSecond func() bool) ([]pairedDecodeOutput, bool, error) {
			out, used, err := owner.ForwardPair(tokens, slots, positions, stopOnEOS, permitSecond)
			if !used || err != nil {
				return nil, used, err
			}
			rows := make([]pairedDecodeOutput, len(out))
			accepted := 0
			for i, row := range out {
				rows[i] = pairedDecodeOutput{row.First, row.Second, row.HasSecond}
				if row.HasSecond {
					accepted++
				}
			}
			log.Printf("packed M7 decode width=%d committed_second=%d", len(rows), accepted)
			return rows, true, nil
		}
	}
	if *mtp {
		srv.mtp = eng
	}
	mux := http.NewServeMux()
	mux.HandleFunc("/health", srv.handleHealth)
	mux.HandleFunc("/v1/models", srv.handleModels)
	mux.HandleFunc("/v1/completions", srv.handleCompletions)

	log.Printf("listening on %s (max_batch=%d, max_seq=%d)", *addr, *maxBatch, *maxSeq)
	ctx, cancel := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer cancel()
	server := &http.Server{Addr: *addr, Handler: mux}
	joined = false
	go srv.loop()
	listened := make(chan error, 1)
	go func() { listened <- server.ListenAndServe() }()
	select {
	case <-ctx.Done():
	case err := <-listened:
		if !errors.Is(err, http.ErrServerClosed) {
			serveErr = fmt.Errorf("http server: %w", err)
		}
	}
	srv.stopLoop()
	drain, stop := context.WithTimeout(context.Background(), 10*time.Second)
	defer stop()
	if err := server.Shutdown(drain); err != nil {
		serveErr = errors.Join(serveErr, fmt.Errorf("http shutdown: %w", err))
		_ = server.Close()
	}
	if err := srv.waitStopped(drain); err != nil {
		serveErr = errors.Join(serveErr, err)
		return
	}
	joined = true
}

func runParity(eng *qwen35.Engine, tok *qwen35.Tokenizer, modelName, prompt string, maxTokens int, useGraph bool) error {
	promptTokens := tok.Encode(prompt)
	if len(promptTokens) == 0 {
		return fmt.Errorf("prompt encoded to 0 tokens")
	}

	t0 := time.Now()
	firstTok, firstLogits, err := eng.Prefill(0, promptTokens, true)
	if err != nil {
		return err
	}
	prefillDur := time.Since(t0)

	top5 := extractTopK(firstLogits, tok, 5)
	generated := []int32{firstTok}
	pos := int32(len(promptTokens))

	tDec := time.Now()
	curTok := firstTok
	for len(generated) < maxTokens {
		if tok.IsStopToken(curTok) {
			break
		}
		nexts, _, err := eng.ForwardBatch([]int32{curTok}, []int32{0}, []int32{pos}, false)
		if err != nil {
			return err
		}
		curTok = nexts[0]
		generated = append(generated, curTok)
		pos++
	}
	decodeDur := time.Since(tDec)

	decodeSteps := len(generated) - 1
	decodeTokS := 0.0
	if decodeSteps > 0 && decodeDur.Seconds() > 0 {
		decodeTokS = float64(decodeSteps) / decodeDur.Seconds()
	}
	prefillTokS := float64(len(promptTokens)) / prefillDur.Seconds()

	out := parityOutput{
		Model:           modelName,
		Prompt:          prompt,
		PromptTokens:    promptTokens,
		GeneratedTokens: generated,
		Text:            tok.Decode(generated),
		Top5Logits:      top5,
		PrefillMS:       float64(prefillDur.Microseconds()) / 1000.0,
		PrefillTokS:     prefillTokS,
		DecodeMS:        float64(decodeDur.Microseconds()) / 1000.0,
		DecodeTokS:      decodeTokS,
		GPUWeightBytes:  eng.GPUWeightBytes(),
		CUDAGraph:       useGraph,
	}
	enc := json.NewEncoder(os.Stdout)
	enc.SetIndent("", "  ")
	return enc.Encode(out)
}

func extractTopK(logits []float32, tok *qwen35.Tokenizer, k int) []topLogit {
	type pair struct {
		id int32
		v  float32
	}
	top := make([]pair, 0, k+1)
	for i, v := range logits {
		if len(top) < k || v > top[len(top)-1].v {
			top = append(top, pair{id: int32(i), v: v})
			sort.Slice(top, func(a, b int) bool { return top[a].v > top[b].v })
			if len(top) > k {
				top = top[:k]
			}
		}
	}
	res := make([]topLogit, len(top))
	for i, p := range top {
		res[i] = topLogit{
			TokenID: p.id,
			Token:   tok.Decode([]int32{p.id}),
			Logit:   p.v,
		}
	}
	return res
}

// ---------- Continuous-batching OpenAI HTTP server (C=1..8, SSE streaming) ----------

type mtpStepper interface {
	ForwardMTP(token, slot, position int32, allowPair bool) ([]int32, error)
}

type batchStepper interface {
	PrefillBatch(slots []int32, prompts [][]int32) ([]int32, error)
	ForwardBatch(tokens, slots, positions []int32, wantLogits bool) ([]int32, [][]float32, error)
}

type completionRequest struct {
	Model       string          `json:"model"`
	Prompt      json.RawMessage `json:"prompt"`
	MaxTokens   int             `json:"max_tokens"`
	Temperature *float64        `json:"temperature"`
	Stop        json.RawMessage `json:"stop"`
	IgnoreEOS   bool            `json:"ignore_eos"`
	Stream      bool            `json:"stream"`
}

type completionResponse struct {
	ID      string             `json:"id"`
	Object  string             `json:"object"`
	Created int64              `json:"created"`
	Model   string             `json:"model"`
	Choices []completionChoice `json:"choices"`
	Usage   completionUsage    `json:"usage"`
}

type completionChoice struct {
	Text         string  `json:"text"`
	Index        int     `json:"index"`
	FinishReason *string `json:"finish_reason"`
}

type completionUsage struct {
	PromptTokens     int `json:"prompt_tokens"`
	CompletionTokens int `json:"completion_tokens"`
	TotalTokens      int `json:"total_tokens"`
}

type streamChunk struct {
	ID      string             `json:"id"`
	Object  string             `json:"object"`
	Created int64              `json:"created"`
	Model   string             `json:"model"`
	Choices []completionChoice `json:"choices"`
}

type tokenEvent struct {
	delta            string
	finishReason     string
	done             bool
	promptTokens     int
	completionTokens int
	err              error
}

type pendingJob struct {
	serverDone   <-chan struct{}
	done         <-chan struct{}
	promptTokens []int32
	maxTokens    int
	ignoreEOS    bool
	nonGreedy    bool
	stops        []string
	events       chan tokenEvent
}

func (j *pendingJob) cancelled() bool {
	select {
	case <-j.done:
		return true
	case <-j.serverDone:
		return true
	default:
		return false
	}
}

func (j *pendingJob) send(ev tokenEvent) bool {
	if j.cancelled() {
		return false
	}
	select {
	case <-j.done:
		return false
	case <-j.serverDone:
		return false
	case j.events <- ev:
		return true
	}
}

func (j *pendingJob) receive() (tokenEvent, bool) {
	if j.cancelled() {
		return tokenEvent{}, false
	}
	select {
	case <-j.done:
		return tokenEvent{}, false
	case <-j.serverDone:
		return tokenEvent{}, false
	case ev, ok := <-j.events:
		return ev, ok
	}
}

type activeSlot struct {
	slot        int32
	job         *pendingJob
	prefillIdx  int
	pos         int32
	lastTok     int32
	pending     bool
	pendingTok  int32
	generated   []int32
	emittedText string
}

type batchServer struct {
	eng            batchStepper
	pair           pairedDecodeStep
	retireDraft    func(int32)
	mtp            mtpStepper
	tok            *qwen35.Tokenizer
	modelName      string
	maxBatch       int
	maxSeq         int
	coalesceWindow time.Duration

	mu        sync.Mutex
	cond      *sync.Cond
	queue     []*pendingJob
	stopping  bool
	stop      chan struct{}
	stopped   chan struct{}
	admission chan struct{}
}

func newBatchServer(eng batchStepper, tok *qwen35.Tokenizer, modelName string, maxBatch, maxSeq int) *batchServer {
	s := &batchServer{
		eng:            eng,
		tok:            tok,
		modelName:      modelName,
		maxBatch:       maxBatch,
		maxSeq:         maxSeq,
		coalesceWindow: 2 * time.Millisecond,
		stop:           make(chan struct{}),
		stopped:        make(chan struct{}),
		admission:      make(chan struct{}, 1),
	}
	s.releaseAdmission()
	s.cond = sync.NewCond(&s.mu)
	return s
}

func (s *batchServer) reserveAdmission(cancel <-chan struct{}) bool {
	select {
	case <-s.stop:
		return false
	case <-cancel:
		return false
	case <-s.admission:
		return true
	}
}

func (s *batchServer) releaseAdmission() {
	s.admission <- struct{}{}
}

func (s *batchServer) enqueue(job *pendingJob) bool {
	if !s.reserveAdmission(job.done) {
		return false
	}
	defer s.releaseAdmission()
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.stopping || job.cancelled() {
		return false
	}
	job.serverDone = s.stop
	s.queue = append(s.queue, job)
	s.cond.Signal()
	return true
}

func (s *batchServer) stopLoop() {
	s.mu.Lock()
	defer s.mu.Unlock()
	if !s.stopping {
		s.stopping = true
		close(s.stop)
		s.cond.Broadcast()
	}
}

func (s *batchServer) waitStopped(ctx context.Context) error {
	select {
	case <-s.stopped:
		return nil
	default:
	}
	select {
	case <-s.stopped:
		return nil
	case <-ctx.Done():
		return fmt.Errorf("decode scheduler did not stop: %w", ctx.Err())
	}
}

// loop runs unified continuous batching: both prefill and decode steps across
// all active slots execute together in a single ForwardBatch(B) call so weight
// matrices are read once per step for all B=1..maxBatch concurrent requests.
func (s *batchServer) loop() {
	slots := make([]*activeSlot, s.maxBatch)
	defer func() {
		for _, as := range slots {
			if as != nil {
				s.retireSlot(slots, as)
			}
		}
		s.mu.Lock()
		for _, job := range s.queue {
			close(job.events)
		}
		s.queue = nil
		s.mu.Unlock()
		close(s.stopped)
	}()
	for {
		for _, as := range slots {
			if as != nil && as.job.cancelled() {
				s.retireSlot(slots, as)
			}
		}
		s.drainPaired(slots)
		s.mu.Lock()
		for !s.stopping && len(s.queue) == 0 && countActive(slots) == 0 {
			s.cond.Wait()
		}
		// When waking from idle with fewer than maxBatch queued requests,
		// pause briefly so concurrent burst arrivals join the same B=maxBatch step.
		if countActive(slots) == 0 && len(s.queue) > 0 && len(s.queue) < s.maxBatch && s.coalesceWindow > 0 {
			s.mu.Unlock()
			time.Sleep(s.coalesceWindow)
			s.mu.Lock()
		}
		if s.stopping {
			s.mu.Unlock()
			return
		}
		// Sweep all queued requests even when every physical slot is busy.
		live := s.queue[:0]
		for _, job := range s.queue {
			if job.cancelled() {
				close(job.events)
			} else {
				live = append(live, job)
			}
		}
		clear(s.queue[len(live):])
		s.queue = live
		var newlyAdmitted []*activeSlot
		for i := 0; i < s.maxBatch && len(s.queue) > 0; i++ {
			if slots[i] != nil {
				continue
			}
			job := s.queue[0]
			s.queue = s.queue[1:]
			as := &activeSlot{slot: int32(i), job: job}
			slots[i] = as
			newlyAdmitted = append(newlyAdmitted, as)
		}
		s.mu.Unlock()

		// Prefill all newly admitted slots together in one packed cublasLt GEMM pass,
		// emitting each request's first generated token immediately for low C=8 TTFT.
		if len(newlyAdmitted) > 0 {
			newSlots := make([]int32, len(newlyAdmitted))
			newPrompts := make([][]int32, len(newlyAdmitted))
			for i, as := range newlyAdmitted {
				newSlots[i] = as.slot
				newPrompts[i] = as.job.promptTokens
			}
			firstToks, err := s.eng.PrefillBatch(newSlots, newPrompts)
			if err != nil {
				for _, as := range newlyAdmitted {
					as.job.send(tokenEvent{done: true, err: err})
					s.retireSlot(slots, as)
				}
			} else {
				for i, as := range newlyAdmitted {
					as.pos = int32(len(as.job.promptTokens))
					as.lastTok = firstToks[i]
					s.handleGeneratedToken(slots, as, firstToks[i])
				}
			}
		}

		// Gather all active decoding slots into one batched ForwardBatch (MMA B=2..8).
		var batch []*activeSlot
		for _, as := range slots {
			if as != nil {
				batch = append(batch, as)
			}
		}
		if len(batch) == 0 {
			continue
		}

		if s.mtp != nil {
			s.stepMTP(slots, batch[0])
			continue
		}

		toks := make([]int32, len(batch))
		slotIDs := make([]int32, len(batch))
		posIDs := make([]int32, len(batch))
		for i, as := range batch {
			toks[i] = as.lastTok
			slotIDs[i] = as.slot
			posIDs[i] = as.pos
		}

		paired, used, err := s.tryPairedDecode(batch, toks, slotIDs, posIDs)
		if err == nil && used {
			s.emitPaired(slots, batch, paired)
			continue
		}
		var nexts []int32
		if err == nil {
			nexts, _, err = s.eng.ForwardBatch(toks, slotIDs, posIDs, false)
		}
		if err != nil {
			for _, as := range batch {
				as.job.send(tokenEvent{done: true, err: err})
				s.retireSlot(slots, as)
			}
			continue
		}

		for i, as := range batch {
			s.emitDecoded(slots, as, nexts[i])
		}
	}
}

func (s *batchServer) retireSlot(slots []*activeSlot, as *activeSlot) {
	if s.retireDraft != nil {
		s.retireDraft(as.slot)
	}
	as.pending, as.pendingTok = false, 0
	close(as.job.events)
	slots[as.slot] = nil
}

func (s *batchServer) stepMTP(slots []*activeSlot, as *activeSlot) {
	pair := as.job.maxTokens-len(as.generated) > 1 && int(as.pos)+1 < s.maxSeq-1
	tokens, err := s.mtp.ForwardMTP(as.lastTok, as.slot, as.pos, pair)
	limit := 1
	if pair {
		limit = 2
	}
	if err == nil && (len(tokens) == 0 || len(tokens) > limit) {
		err = fmt.Errorf("qwen35: invalid MTP output count %d", len(tokens))
	}
	if err != nil {
		as.job.events <- tokenEvent{done: true, err: err}
		close(as.job.events)
		slots[as.slot] = nil
		return
	}
	for _, tok := range tokens {
		as.pos++
		as.lastTok = tok
		s.handleGeneratedToken(slots, as, tok)
		if slots[as.slot] == nil {
			return
		}
	}
}

func (s *batchServer) handleGeneratedToken(slots []*activeSlot, as *activeSlot, tok int32) {
	if as.job.cancelled() {
		s.retireSlot(slots, as)
		return
	}
	// Stop-token hygiene: never emit <|im_end|> / <|endoftext|> text when stopping on EOS.
	if !as.job.ignoreEOS && s.tok.IsStopToken(tok) {
		as.job.send(tokenEvent{
			done:             true,
			finishReason:     "stop",
			promptTokens:     len(as.job.promptTokens),
			completionTokens: len(as.generated),
		})
		s.retireSlot(slots, as)
		return
	}

	as.generated = append(as.generated, tok)
	fullText := s.tok.Decode(as.generated)
	reason := ""
	done := false

	if len(as.job.stops) > 0 {
		for _, st := range as.job.stops {
			if st != "" {
				if idx := strings.Index(fullText, st); idx >= 0 {
					fullText = fullText[:idx]
					reason = "stop"
					done = true
					break
				}
			}
		}
	}
	if !done && len(as.generated) >= as.job.maxTokens {
		reason = "length"
		done = true
	}
	if !done && int(as.pos) >= s.maxSeq-1 {
		reason = "length"
		done = true
	}

	// Emit valid UTF-8 delta (avoid splitting multi-byte UTF-8 unless done).
	delta := ""
	if len(fullText) > len(as.emittedText) {
		cand := fullText[len(as.emittedText):]
		if done || utf8.ValidString(cand) {
			delta = cand
			as.emittedText = fullText
		}
	}

	if done {
		if delta != "" {
			as.job.send(tokenEvent{delta: delta})
		}
		as.job.send(tokenEvent{
			done:             true,
			finishReason:     reason,
			promptTokens:     len(as.job.promptTokens),
			completionTokens: len(as.generated),
		})
		s.retireSlot(slots, as)
		return
	}
	if delta != "" && !as.job.send(tokenEvent{delta: delta}) {
		s.retireSlot(slots, as)
	}
}

func countActive(slots []*activeSlot) int {
	n := 0
	for _, s := range slots {
		if s != nil {
			n++
		}
	}
	return n
}

var completionSeq atomic.Uint64

func (s *batchServer) nextReqID() string {
	return "cmpl-" + strconv.FormatUint(completionSeq.Add(1), 10)
}

func (s *batchServer) handleHealth(w http.ResponseWriter, _ *http.Request) {
	w.Header().Set("Content-Type", "application/json")
	_, _ = w.Write([]byte(`{"status":"ok"}`))
}

func (s *batchServer) handleModels(w http.ResponseWriter, _ *http.Request) {
	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(map[string]any{
		"object": "list",
		"data": []map[string]any{
			{"id": s.modelName, "object": "model"},
		},
	})
}

func (s *batchServer) handleCompletions(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
		return
	}
	var req completionRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		http.Error(w, err.Error(), http.StatusBadRequest)
		return
	}
	var promptStr string
	if err := json.Unmarshal(req.Prompt, &promptStr); err != nil {
		var arr []string
		if err2 := json.Unmarshal(req.Prompt, &arr); err2 != nil || len(arr) == 0 {
			http.Error(w, "prompt must be a string or non-empty string array", http.StatusBadRequest)
			return
		}
		promptStr = arr[0]
	}
	var stops []string
	if len(req.Stop) > 0 && string(req.Stop) != "null" {
		var single string
		if err := json.Unmarshal(req.Stop, &single); err == nil {
			stops = []string{single}
		} else {
			_ = json.Unmarshal(req.Stop, &stops)
		}
	}
	maxTok := req.MaxTokens
	if maxTok <= 0 {
		maxTok = 16
	}
	promptIDs := s.tok.Encode(promptStr)
	if len(promptIDs) == 0 {
		http.Error(w, "empty prompt", http.StatusBadRequest)
		return
	}

	job := &pendingJob{
		done:         r.Context().Done(),
		promptTokens: promptIDs,
		maxTokens:    maxTok,
		ignoreEOS:    req.IgnoreEOS,
		nonGreedy:    req.Temperature != nil && *req.Temperature != 0,
		stops:        stops,
		events:       make(chan tokenEvent, 64),
	}
	if !s.enqueue(job) {
		if !job.cancelled() {
			http.Error(w, "server shutting down", http.StatusServiceUnavailable)
		}
		return
	}

	id := s.nextReqID()
	created := time.Now().Unix()

	if req.Stream {
		w.Header().Set("Content-Type", "text/event-stream")
		w.Header().Set("Cache-Control", "no-cache")
		w.Header().Set("Connection", "keep-alive")
		flusher, _ := w.(http.Flusher)

		for {
			ev, ok := job.receive()
			if !ok {
				return
			}
			if ev.err != nil {
				return
			}
			if !ev.done {
				chunk := streamChunk{
					ID:      id,
					Object:  "text_completion",
					Created: created,
					Model:   s.modelName,
					Choices: []completionChoice{{
						Text:         ev.delta,
						Index:        0,
						FinishReason: nil,
					}},
				}
				b, _ := json.Marshal(chunk)
				_, _ = fmt.Fprintf(w, "data: %s\n\n", b)
				if flusher != nil {
					flusher.Flush()
				}
				continue
			}
			reason := ev.finishReason
			chunk := streamChunk{
				ID:      id,
				Object:  "text_completion",
				Created: created,
				Model:   s.modelName,
				Choices: []completionChoice{{
					Text:         "",
					Index:        0,
					FinishReason: &reason,
				}},
			}
			b, _ := json.Marshal(chunk)
			_, _ = fmt.Fprintf(w, "data: %s\n\ndata: [DONE]\n\n", b)
			if flusher != nil {
				flusher.Flush()
			}
		}
	}

	var textBuf strings.Builder
	var finishReason string
	var promptToks, compToks int
	for {
		ev, ok := job.receive()
		if !ok {
			break
		}
		if ev.err != nil {
			http.Error(w, ev.err.Error(), http.StatusInternalServerError)
			return
		}
		if ev.delta != "" {
			textBuf.WriteString(ev.delta)
		}
		if ev.done {
			finishReason = ev.finishReason
			promptToks = ev.promptTokens
			compToks = ev.completionTokens
		}
	}

	if job.cancelled() {
		return
	}
	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(completionResponse{
		ID:      id,
		Object:  "text_completion",
		Created: created,
		Model:   s.modelName,
		Choices: []completionChoice{{
			Text:         textBuf.String(),
			Index:        0,
			FinishReason: &finishReason,
		}},
		Usage: completionUsage{
			PromptTokens:     promptToks,
			CompletionTokens: compToks,
			TotalTokens:      promptToks + compToks,
		},
	})
}
