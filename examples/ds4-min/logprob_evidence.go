package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"math"
	"os"
	"runtime/debug"
	"time"

	"github.com/tmc/lib/gguf"
)

type logprobEvidenceSpec struct {
	ID     string `json:"id"`
	Prompt []int  `json:"prompt"`
	Forced []int  `json:"forced"`
}

type logprobEvidenceRecord struct {
	Schema   string                    `json:"schema"`
	Engine   logprobEvidenceEngine     `json:"engine"`
	Model    logprobEvidenceModel      `json:"model"`
	Sequence logprobEvidenceSequence   `json:"sequence"`
	Sampling logprobEvidenceSampling   `json:"sampling"`
	Mode     string                    `json:"mode"`
	DType    logprobEvidenceDType      `json:"dtype"`
	Config   logprobEvidenceConfig     `json:"config"`
	Pos      []logprobEvidencePosition `json:"positions"`
}

type logprobEvidenceEngine struct {
	Name   string `json:"name"`
	Commit string `json:"commit,omitempty"`
	Path   string `json:"path"`
}

type logprobEvidenceModel struct {
	ID string `json:"id"`
}

type logprobEvidenceSequence struct {
	ID        string `json:"id,omitempty"`
	TokenIDs  []int  `json:"token_ids"`
	PromptLen int    `json:"prompt_len"`
}

type logprobEvidenceSampling struct {
	Method      string  `json:"method"`
	Temperature float32 `json:"temperature"`
	TopK        int     `json:"top_k"`
	TopP        float32 `json:"top_p"`
	MinP        float32 `json:"min_p"`
	Seed        uint64  `json:"seed"`
}

type logprobEvidenceDType struct {
	Logits    string `json:"logits"`
	LogSumExp string `json:"logsumexp"`
}

type logprobEvidenceConfig struct {
	BatchRows    int  `json:"batch_rows,omitempty"`
	PrefixCache  bool `json:"prefix_cache"`
	PrefillChunk int  `json:"prefill_chunk,omitempty"`
}

type logprobEvidencePosition struct {
	Pos     int      `json:"pos"`
	Token   int      `json:"token"`
	LogProb *float64 `json:"logprob"`
	Bits    string   `json:"logprob_bits"`
	Phase   string   `json:"phase,omitempty"`
	Argmax  int      `json:"argmax"`
}

func scoreLogitF64(logits []float32, target int) (logprob float64, argmax int) {
	mx := math.Inf(-1)
	argmax = 0
	for i, v := range logits {
		f := float64(v)
		if f > mx {
			mx = f
			argmax = i
		}
	}
	var sum float64
	for _, v := range logits {
		sum += math.Exp(float64(v) - mx)
	}
	return (float64(logits[target]) - mx) - math.Log(sum), argmax
}

func buildRevisionShort() string {
	info, ok := debug.ReadBuildInfo()
	if !ok {
		return ""
	}
	for _, s := range info.Settings {
		if s.Key == "vcs.revision" && len(s.Value) >= 12 {
			return s.Value[:12]
		}
	}
	return ""
}

func scoreLogprobEvidenceSequence(s *session, spec logprobEvidenceSpec, enginePath string, prefillChunk int) (logprobEvidenceRecord, time.Duration, time.Duration, int, error) {
	if len(spec.Prompt) == 0 || len(spec.Forced) == 0 {
		return logprobEvidenceRecord{}, 0, 0, 0, fmt.Errorf("sequence %q: prompt and forced tokens must be non-empty", spec.ID)
	}
	if err := s.Reset(); err != nil {
		return logprobEvidenceRecord{}, 0, 0, 0, fmt.Errorf("sequence %q reset: %w", spec.ID, err)
	}
	t0 := time.Now()
	if err := s.Sync(spec.Prompt); err != nil {
		return logprobEvidenceRecord{}, 0, 0, 0, fmt.Errorf("sequence %q sync: %w", spec.ID, err)
	}
	prefillDur := time.Since(t0)

	t1 := time.Now()
	positions := make([]logprobEvidencePosition, 0, len(spec.Forced))
	top1Matches := 0
	for i, tok := range spec.Forced {
		if tok < 0 || tok >= len(s.logits) {
			return logprobEvidenceRecord{}, 0, 0, 0, fmt.Errorf("sequence %q forced[%d]=%d out of vocab %d", spec.ID, i, tok, len(s.logits))
		}
		lp, argmax := scoreLogitF64(s.logits, tok)
		if argmax == tok {
			top1Matches++
		}
		var lpPtr *float64
		if !math.IsNaN(lp) && !math.IsInf(lp, 0) {
			v := lp
			lpPtr = &v
		}
		positions = append(positions, logprobEvidencePosition{
			Pos:     len(spec.Prompt) + i,
			Token:   tok,
			LogProb: lpPtr,
			Bits:    fmt.Sprintf("0x%016x", math.Float64bits(lp)),
			Phase:   "decode",
			Argmax:  argmax,
		})
		if i+1 < len(spec.Forced) {
			if _, err := s.Accept(tok); err != nil {
				return logprobEvidenceRecord{}, 0, 0, 0, fmt.Errorf("sequence %q accept[%d]: %w", spec.ID, i, err)
			}
		}
	}
	decodeDur := time.Since(t1)

	allTokens := make([]int, 0, len(spec.Prompt)+len(spec.Forced))
	allTokens = append(allTokens, spec.Prompt...)
	allTokens = append(allTokens, spec.Forced...)

	rec := logprobEvidenceRecord{
		Schema: "logprob-evidence/v0",
		Engine: logprobEvidenceEngine{
			Name:   "ds4-min-go",
			Commit: buildRevisionShort(),
			Path:   enginePath,
		},
		Model: logprobEvidenceModel{ID: "DeepSeek-V4-Flash-IQ2XXS"},
		Sequence: logprobEvidenceSequence{
			ID:        spec.ID,
			TokenIDs:  allTokens,
			PromptLen: len(spec.Prompt),
		},
		Sampling: logprobEvidenceSampling{
			Method:      "greedy",
			Temperature: 0,
			TopK:        0,
			TopP:        1,
			MinP:        0,
			Seed:        0,
		},
		Mode: "raw",
		DType: logprobEvidenceDType{
			Logits:    "f32",
			LogSumExp: "f64",
		},
		Config: logprobEvidenceConfig{
			BatchRows:    1,
			PrefixCache:  false,
			PrefillChunk: prefillChunk,
		},
		Pos: positions,
	}
	return rec, prefillDur, decodeDur, top1Matches, nil
}

func runLogprobEvidence(args []string, stdout, stderr io.Writer) error {
	fs := flag.NewFlagSet("ds4-min -logprob-evidence", flag.ContinueOnError)
	fs.SetOutput(stderr)
	modelPath := fs.String("model", "", "path to pinned GGUF model")
	backendName := fs.String("backend", "auto", "execution backend")
	ctxLen := fs.Int("ctx", 4096, "session context length")
	prefillChunk := fs.Int("prefill-chunk", defaultPrefillChunk, "maximum tokens evaluated by one prefill batch")
	enginePath := fs.String("engine-path", "cuda-default", "engine path label in emitted records")
	specPath := fs.String("spec", "", "JSON array of {id, prompt, forced} sequences")
	outPath := fs.String("out", "", "output JSONL path")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if *modelPath == "" || *specPath == "" || *outPath == "" {
		return fmt.Errorf("logprob-evidence: -model, -spec, and -out are required")
	}
	if !validPrefillChunk(*prefillChunk) {
		return fmt.Errorf("logprob-evidence: -prefill-chunk must be a multiple of 256 in [256,%d]", maxPrefillChunk)
	}
	rawSpec, err := os.ReadFile(*specPath)
	if err != nil {
		return fmt.Errorf("read spec: %w", err)
	}
	var specs []logprobEvidenceSpec
	if err := json.Unmarshal(rawSpec, &specs); err != nil {
		return fmt.Errorf("parse spec: %w", err)
	}
	if len(specs) == 0 {
		return fmt.Errorf("logprob-evidence: empty spec")
	}
	backend, err := selectBackend(*backendName)
	if err != nil {
		return err
	}
	f, err := os.Open(*modelPath)
	if err != nil {
		return fmt.Errorf("open model: %w", err)
	}
	info, err := f.Stat()
	if err != nil {
		_ = f.Close()
		return err
	}
	g, err := gguf.Read(f, info.Size())
	_ = f.Close()
	if err != nil {
		return fmt.Errorf("read model: %w", err)
	}
	if err := validatePinnedProfile(g); err != nil {
		return err
	}
	tok, err := newTokenizer(g)
	if err != nil {
		return err
	}
	cfg := config{
		model:        *modelPath,
		backend:      backend,
		family:       "flash",
		context:      *ctxLen,
		power:        100,
		prefillChunk: *prefillChunk,
		log:          stderr,
	}
	sb, closer, err := openSessionBackend(cfg)
	if err != nil {
		return err
	}
	defer func() { _ = closer.Close() }()
	if err := configurePrefillChunk(sb, cfg.prefillChunk); err != nil {
		return fmt.Errorf("logprob-evidence: %w", err)
	}

	s, err := newSession(sb, cfg.context, tok.stops)
	if err != nil {
		return err
	}
	outFile, err := os.Create(*outPath)
	if err != nil {
		return fmt.Errorf("create output: %w", err)
	}
	defer func() { _ = outFile.Close() }()

	for _, spec := range specs {
		rec, prefillDur, decodeDur, top1, err := scoreLogprobEvidenceSequence(s, spec, *enginePath, cfg.prefillChunk)
		if err != nil {
			return err
		}
		line, err := json.Marshal(rec)
		if err != nil {
			return err
		}
		if _, err := outFile.Write(append(line, '\n')); err != nil {
			return err
		}
		fmt.Fprintf(stderr, "seq=%s prefill=%.2fs decode(%d)=%.2fs top1_self=%d/%d\n",
			spec.ID, prefillDur.Seconds(), len(spec.Forced), decodeDur.Seconds(), top1, len(spec.Forced))
	}
	return outFile.Sync()
}
