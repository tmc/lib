// Copyright 2026 The Authors. All rights reserved.
// Ported from wenhaochai/swe-pretrain (MIT License, commit 5e2639e).

package main

import (
	"bytes"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"

	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/swepretrain/ckpt"
	"github.com/tmc/lib/nvidia/x/swepretrain/data"
	"github.com/tmc/lib/nvidia/x/swepretrain/qwen3"
	"github.com/tmc/lib/nvidia/x/swepretrain/score"
	"github.com/tmc/lib/nvidia/x/swepretrain/tokenizer"
)

type logitBackend interface {
	Logits(ids []int32, B, T int) ([]float32, error)
}

type qwen3ScoreModel struct {
	tok     *tokenizer.Tokenizer
	backend any
	cfg     qwen3.Config
}

func (m *qwen3ScoreModel) Tokenize(text string) ([]int32, error) {
	return m.tok.Encode(text), nil
}

func (m *qwen3ScoreModel) Detokenize(ids []int32) (string, error) {
	return m.tok.Decode(ids), nil
}

func (m *qwen3ScoreModel) TokenOffsets(text string) ([]score.Span, error) {
	offs := m.tok.TokenOffsets(text)
	out := make([]score.Span, len(offs))
	for i, o := range offs {
		out[i] = score.Span{Start: o.Start, End: o.End}
	}
	return out, nil
}

func (m *qwen3ScoreModel) Context() int {
	return m.cfg.SeqLen
}

// BOS returns (0, false) matching baselines/qwen3_130m/model.py (_M.bos_id = None).
func (m *qwen3ScoreModel) BOS() (int32, bool) {
	return 0, false
}

func (m *qwen3ScoreModel) Logits(ids []int32) ([]float32, int, error) {
	lb, ok := m.backend.(logitBackend)
	if !ok {
		return nil, 0, fmt.Errorf("swescore: backend %T does not expose raw Logits (expected BitsScorer/CausalChecker)", m.backend)
	}
	out, err := lb.Logits(ids, 1, len(ids))
	if err != nil {
		return nil, 0, err
	}
	return out, m.cfg.Vocab, nil
}

// fastScoreModel wraps qwen3ScoreModel when the backend implements
// score.BitsScorer and/or score.CausalChecker for on-device chunked scoring.
type fastBitsModel struct {
	*qwen3ScoreModel
	bs score.BitsScorer
}

func (m *fastBitsModel) WindowBits(x []int32, posStart int, targets []int32) ([]float64, error) {
	return m.bs.WindowBits(x, posStart, targets)
}

type fastFullModel struct {
	*fastBitsModel
	cc score.CausalChecker
}

func (m *fastFullModel) MaxLogitDiff(x1, x2 []int32, prefixLen int) (float64, error) {
	return m.cc.MaxLogitDiff(x1, x2, prefixLen)
}

func wrapScoreModel(tok *tokenizer.Tokenizer, backend any, cfg qwen3.Config) score.Model {
	base := &qwen3ScoreModel{tok: tok, backend: backend, cfg: cfg}
	bs, hasBS := backend.(score.BitsScorer)
	cc, hasCC := backend.(score.CausalChecker)
	if hasBS && hasCC {
		return &fastFullModel{fastBitsModel: &fastBitsModel{qwen3ScoreModel: base, bs: bs}, cc: cc}
	}
	if hasBS {
		return &fastBitsModel{qwen3ScoreModel: base, bs: bs}
	}
	return base
}

func loadConfig(ckptDir, configPath string) (qwen3.Config, error) {
	cfg := qwen3.DefaultConfig()
	if configPath == "" {
		cand := filepath.Join(ckptDir, "config.json")
		if _, err := os.Stat(cand); err == nil {
			configPath = cand
		}
	}
	if configPath == "" {
		return cfg, nil
	}
	raw, err := os.ReadFile(configPath)
	if err != nil {
		return cfg, fmt.Errorf("read config %s: %w", configPath, err)
	}
	// Support both {"model": {...}} (train.py config.json) and flat Config JSON.
	var wrapped struct {
		Model *qwen3.Config `json:"model"`
	}
	if err := json.Unmarshal(raw, &wrapped); err == nil && wrapped.Model != nil {
		cfg = *wrapped.Model
		return cfg, cfg.Validate()
	}
	if err := json.Unmarshal(raw, &cfg); err != nil {
		return cfg, fmt.Errorf("parse config %s: %w", configPath, err)
	}
	return cfg, cfg.Validate()
}

func loadQwen3Weights(ckptDir string, cfg qwen3.Config) (*qwen3.Weights, error) {
	tensors, _, err := ckpt.LoadFloat32(ckptDir)
	if err != nil {
		return nil, err
	}
	w, err := qwen3.NewWeights(cfg)
	if err != nil {
		return nil, err
	}
	for _, spec := range qwen3.TensorSpecs(cfg) {
		t, ok := tensors[spec.Name]
		if !ok {
			return nil, fmt.Errorf("checkpoint %s missing tensor %q", ckptDir, spec.Name)
		}
		dst, ok := w.Tensor(spec.Name)
		if !ok {
			return nil, fmt.Errorf("internal: qwen3.Weights missing %q", spec.Name)
		}
		if len(t.Data) != len(dst) {
			return nil, fmt.Errorf("tensor %q len=%d, want %d", spec.Name, len(t.Data), len(dst))
		}
		copy(dst, t.Data)
	}
	return w, nil
}

type runConfig struct {
	ckptDir            string
	tokPath            string
	cfgPath            string
	sessPath           string
	outPath            string
	perSessionOut      string
	limit              int
	maxWindow          int
	noCausal           bool
	copyCache          bool
	copyCacheMaxLambda float64
	copyCacheMinMatch  int
	device             string
	precision          string
	gpu                int
	smLimit            int
	progress           bool
	stdout             io.Writer
	stderr             io.Writer
}

func run(rc runConfig) (*score.Result, error) {
	if rc.ckptDir == "" {
		return nil, fmt.Errorf("--ckpt is required")
	}
	if rc.sessPath == "" {
		return nil, fmt.Errorf("--sessions is required")
	}
	if rc.tokPath == "" {
		rc.tokPath = filepath.Join(rc.ckptDir, "tokenizer.json")
	}
	cfg, err := loadConfig(rc.ckptDir, rc.cfgPath)
	if err != nil {
		return nil, err
	}
	tok, err := tokenizer.Load(rc.tokPath)
	if err != nil {
		return nil, err
	}
	w, err := loadQwen3Weights(rc.ckptDir, cfg)
	if err != nil {
		return nil, err
	}
	sessions, err := data.ReadSessions(rc.sessPath, rc.limit)
	if err != nil {
		return nil, err
	}

	if rc.smLimit < 0 {
		return nil, fmt.Errorf("--sm-limit (%d) must be >= 0", rc.smLimit)
	}
	var backend any
	switch rc.device {
	case "cpu":
		if rc.smLimit > 0 {
			return nil, fmt.Errorf("--sm-limit (%d) is only supported with --device=cuda", rc.smLimit)
		}
		tr, err := qwen3.NewCPUTrainer(cfg, qwen3.DefaultOptimizerConfig(), w, qwen3.Mutation{})
		if err != nil {
			return nil, err
		}
		backend = tr
	case "cuda":
		dev, err := cuda.NewDevice(rc.gpu)
		if err != nil {
			return nil, fmt.Errorf("cuda device %d: %w", rc.gpu, err)
		}
		defer dev.Close()
		prec := rc.precision
		if prec == "" {
			prec = "bf16"
		}
		opt := qwen3.DefaultOptimizerConfig()
		opt.SMLimit = rc.smLimit
		switch prec {
		case "bf16":
			tr, err := qwen3.NewBF16Trainer(dev, cfg, opt, w, qwen3.Mutation{})
			if err != nil {
				return nil, err
			}
			defer tr.Close()
			backend = tr
		case "fp32":
			tr, err := qwen3.NewCUDATrainer(dev, cfg, opt, w, qwen3.Mutation{})
			if err != nil {
				return nil, err
			}
			defer tr.Close()
			backend = tr
		default:
			return nil, fmt.Errorf("unsupported --precision %q (want bf16 or fp32)", prec)
		}
	default:
		return nil, fmt.Errorf("unsupported --device %q (want cpu or cuda)", rc.device)
	}

	m := wrapScoreModel(tok, backend, cfg)
	opts := score.Options{
		Limit:      rc.limit,
		MaxWindow:  rc.maxWindow,
		SkipCausal: rc.noCausal,
	}
	if rc.copyCache {
		cc := score.DefaultCopyCacheConfig()
		if rc.copyCacheMaxLambda > 0 {
			cc.MaxLambda = rc.copyCacheMaxLambda
		}
		if rc.copyCacheMinMatch > 0 {
			cc.MinMatch = rc.copyCacheMinMatch
		}
		opts.CopyCache = cc
	}
	if rc.progress && rc.stderr != nil {
		opts.OnSession = func(done, total int, s score.SessionScore) {
			fmt.Fprintf(rc.stderr, "[swescore] %d/%d %s tokens=%d bytes=%d\n", done, total, s.ID, s.Tokens, s.Bytes)
		}
	}

	res, err := score.Evaluate(m, sessions, opts)
	if err != nil {
		return nil, err
	}

	if rc.outPath != "" {
		if err := writeJSONResult(rc.outPath, res); err != nil {
			return nil, err
		}
	}
	if rc.perSessionOut != "" {
		if err := writePerSessionJSONL(rc.perSessionOut, res.PerSession); err != nil {
			return nil, err
		}
	}
	if rc.stdout != nil {
		summary := map[string]any{
			"bpb":             nanSafe(res.BPB),
			"bpb_tool_args":   nanSafe(res.BPBToolArgs),
			"bpb_tool_call":   nanSafe(res.BPBToolCall),
			"bpb_reply":       nanSafe(res.BPBReply),
			"bpb_all":         nanSafe(res.BPBAll),
			"sessions":        res.Sessions,
			"tokens":          res.Tokens,
			"bytes_tool_args": res.BytesToolArgs,
			"roundtrip_check": res.RoundtripCheck,
			"offsets_check":   res.OffsetsCheck,
			"causal_check":    res.CausalCheck,
			"seconds":         res.Seconds,
		}
		if res.Causal != nil {
			summary["causal_max_diff"] = res.Causal.MaxDiff
		}
		if res.CopyCacheEnabled {
			summary["copy_cache_enabled"] = true
			summary["base_bpb"] = nanSafe(res.BaseBPB)
			summary["base_bpb_tool_args"] = nanSafe(res.BaseBPBToolArgs)
			summary["base_bpb_all"] = nanSafe(res.BaseBPBAll)
		}
		b, err := json.Marshal(summary)
		if err != nil {
			return nil, err
		}
		fmt.Fprintln(rc.stdout, string(b))
	}
	return res, nil
}

func nanSafe(v float64) any {
	if math.IsNaN(v) || math.IsInf(v, 0) {
		return nil
	}
	return v
}

func writeJSONResult(path string, res *score.Result) error {
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return err
	}
	// Replace NaN floats with null via a clean JSON map so encoding/json never fails.
	out := map[string]any{
		"bpb":                nanSafe(res.BPB),
		"bits":               res.Bits,
		"bytes":              res.Bytes,
		"bpb_tool_args":      nanSafe(res.BPBToolArgs),
		"bits_tool_args":     res.BitsToolArgs,
		"bytes_tool_args":    res.BytesToolArgs,
		"bpb_tool_call":      nanSafe(res.BPBToolCall),
		"bits_tool_call":     res.BitsToolCall,
		"bytes_tool_call":    res.BytesToolCall,
		"bpb_reply":          nanSafe(res.BPBReply),
		"bits_reply":         res.BitsReply,
		"bytes_reply":        res.BytesReply,
		"bpb_all":            nanSafe(res.BPBAll),
		"bits_all":           res.BitsAll,
		"bytes_all":          res.BytesAll,
		"model_tokens":       res.ModelTokens,
		"offset_failures":    res.OffsetFailures,
		"offsets_check":      res.OffsetsCheck,
		"tokens":             res.Tokens,
		"scored_tokens":      res.ScoredTokens,
		"sessions":           res.Sessions,
		"roundtrip_check":    res.RoundtripCheck,
		"roundtrip_failures": res.RoundtripFailures,
		"causal_check":       res.CausalCheck,
		"causal":             res.Causal,
		"seconds":            res.Seconds,
	}
	if res.CopyCacheEnabled {
		out["copy_cache_enabled"] = true
		out["base_bpb"] = nanSafe(res.BaseBPB)
		out["base_bpb_tool_args"] = nanSafe(res.BaseBPBToolArgs)
		out["base_bpb_all"] = nanSafe(res.BaseBPBAll)
	}
	b, err := json.MarshalIndent(out, "", " ")
	if err != nil {
		return err
	}
	b = append(b, '\n')
	tmp := path + ".tmp"
	if err := os.WriteFile(tmp, b, 0o644); err != nil {
		return err
	}
	return os.Rename(tmp, path)
}

func ratioOrNil(num float64, den int) any {
	if den <= 0 {
		return nil
	}
	return nanSafe(num / float64(den))
}

func writePerSessionJSONL(path string, sessions []score.SessionScore) error {
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return err
	}
	var buf bytes.Buffer
	for _, s := range sessions {
		row := map[string]any{
			"id":              s.ID,
			"bpb":             ratioOrNil(s.Bits, s.Bytes),
			"bits":            s.Bits,
			"bytes":           s.Bytes,
			"bpb_tool_args":   ratioOrNil(s.BitsToolArgs, s.BytesToolArgs),
			"bits_tool_args":  s.BitsToolArgs,
			"bytes_tool_args": s.BytesToolArgs,
			"bpb_tool_call":   ratioOrNil(s.BitsToolCall, s.BytesToolCall),
			"bits_tool_call":  s.BitsToolCall,
			"bytes_tool_call": s.BytesToolCall,
			"bpb_reply":       ratioOrNil(s.BitsReply, s.BytesReply),
			"bits_reply":      s.BitsReply,
			"bytes_reply":     s.BytesReply,
			"bpb_all":         ratioOrNil(s.BitsAll, s.BytesAll),
			"bits_all":        s.BitsAll,
			"bytes_all":       s.BytesAll,
			"tokens":          s.Tokens,
			"scored_tokens":   s.ScoredTokens,
			"model_tokens":    s.ModelTokens,
		}
		b, err := json.Marshal(row)
		if err != nil {
			return err
		}
		buf.Write(b)
		buf.WriteByte('\n')
	}
	tmp := path + ".tmp"
	if err := os.WriteFile(tmp, buf.Bytes(), 0o644); err != nil {
		return err
	}
	return os.Rename(tmp, path)
}

func main() {
	var rc runConfig
	flag.StringVar(&rc.ckptDir, "ckpt", "", "checkpoint directory containing manifest.json and weights binary")
	flag.StringVar(&rc.tokPath, "tokenizer", "", "path to tokenizer.json (default <ckpt>/tokenizer.json)")
	flag.StringVar(&rc.cfgPath, "config", "", "optional config.json (default <ckpt>/config.json or qwen3.DefaultConfig)")
	flag.StringVar(&rc.sessPath, "sessions", "", "path to sessions.jsonl or sessions.jsonl.gz")
	flag.StringVar(&rc.outPath, "out", "", "optional path to write dev_score.json")
	flag.StringVar(&rc.perSessionOut, "per-session-out", "", "optional path to write per-session JSONL")
	flag.IntVar(&rc.limit, "limit", 0, "if >0, score only the first N sessions (e.g. 50 for dev-fast-50)")
	flag.IntVar(&rc.maxWindow, "max-window", score.DefaultMaxWindow, "maximum sliding-window context length")
	flag.BoolVar(&rc.noCausal, "no-causal", false, "skip causality check")
	flag.BoolVar(&rc.copyCache, "copy-cache", false, "enable strictly causal suffix copy-cache TTA blend")
	flag.Float64Var(&rc.copyCacheMaxLambda, "copy-cache-max-lambda", 0.65, "maximum blend weight for --copy-cache in (0,1)")
	flag.IntVar(&rc.copyCacheMinMatch, "copy-cache-min-match", 3, "minimum suffix match length in tokens for --copy-cache")
	flag.StringVar(&rc.device, "device", "cuda", "execution device: cuda or cpu")
	flag.StringVar(&rc.precision, "precision", "bf16", "CUDA precision: bf16 (Tensor Core FlashAttention-2) or fp32")
	flag.IntVar(&rc.gpu, "gpu", 0, "CUDA device ordinal when --device=cuda")
	flag.IntVar(&rc.smLimit, "sm-limit", 0, "limit GPU execution to N SMs via CUDA green context (0 = full device)")
	flag.BoolVar(&rc.progress, "progress", false, "log per-session progress to stderr")
	flag.Parse()

	rc.stdout = os.Stdout
	rc.stderr = os.Stderr
	if _, err := run(rc); err != nil {
		fmt.Fprintf(os.Stderr, "swescore: %v\n", err)
		os.Exit(1)
	}
}
