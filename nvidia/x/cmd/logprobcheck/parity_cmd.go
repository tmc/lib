package main

import (
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"strconv"
	"strings"
	"time"

	nnparity "github.com/tmc/lib/nvidia/x/nn/parity"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/diff"
	cudaprofparity "github.com/tmc/lib/nvidia/x/obs/cudaprof/parity"
)

type stringSliceFlag []string

func (s *stringSliceFlag) String() string { return strings.Join(*s, ",") }
func (s *stringSliceFlag) Set(v string) error {
	if v != "" {
		*s = append(*s, v)
	}
	return nil
}

type intSliceFlag []int

func (s *intSliceFlag) String() string {
	parts := make([]string, len(*s))
	for i, x := range *s {
		parts[i] = strconv.Itoa(x)
	}
	return strings.Join(parts, ",")
}

func (s *intSliceFlag) Set(v string) error {
	for part := range strings.SplitSeq(v, ",") {
		if part = strings.TrimSpace(part); part == "" {
			continue
		}
		n, err := strconv.Atoi(part)
		if err != nil {
			return fmt.Errorf("invalid integer %q: %w", part, err)
		}
		if n >= 0 {
			*s = append(*s, n)
		}
	}
	return nil
}

type receiptFlags struct {
	out, binary, prompt, capture, gitSHA string
	gitDirty, exitBlocked                bool
	overrideFlags                        stringSliceFlag
}

func (rf *receiptFlags) register(fs *flag.FlagSet) {
	fs.StringVar(&rf.out, "receipt-out", "", "path to write hash-bound parity.Receipt JSON")
	fs.StringVar(&rf.binary, "binary", "", "binary path or 64-hex SHA-256 for receipt")
	fs.StringVar(&rf.prompt, "prompt", "", "prompt/input path or 64-hex SHA-256 for receipt")
	fs.StringVar(&rf.capture, "capture", "", "capture path or 64-hex SHA-256 for receipt")
	fs.StringVar(&rf.gitSHA, "git-sha", "", "git commit SHA for receipt")
	fs.BoolVar(&rf.gitDirty, "git-dirty", false, "mark working tree dirty in receipt")
	fs.Var(&rf.overrideFlags, "override-flag", "repeatable k=v override flag recorded in receipt")
	fs.BoolVar(&rf.exitBlocked, "exit-blocked", false, "return exit status 4 (diff.ExitBlocked) instead of 1 on parity failure")
}

func (rf *receiptFlags) meta(start time.Time) nnparity.ReceiptMeta {
	return nnparity.ReceiptMeta{
		Binary: rf.binary, Prompt: rf.prompt, Capture: rf.capture,
		GitSHA: rf.gitSHA, GitDirty: rf.gitDirty, OverrideFlags: rf.overrideFlags,
		ProcessWallMS: float64(time.Since(start).Nanoseconds()) / 1e6,
	}
}

func (rf *receiptFlags) exitCode(pass bool) int {
	if pass {
		return diff.ExitOK
	}
	if rf.exitBlocked {
		return diff.ExitBlocked
	}
	return diff.ExitError
}

func (rf *receiptFlags) emit(build func(nnparity.ReceiptMeta) (*cudaprofparity.Receipt, error), start time.Time) (int, error) {
	if rf.out == "" {
		return 0, nil
	}
	rec, err := build(rf.meta(start))
	if err != nil {
		return diff.ExitUsage, err
	}
	if err := nnparity.WriteReceipt(rf.out, rec); err != nil {
		return diff.ExitError, err
	}
	return 0, nil
}

// parseShapeFlag accepts "R,C", "RxC"/"RXC", or "C" (interpreted as 1,C).
func parseShapeFlag(s string) (int, int, error) {
	s = strings.TrimSpace(s)
	if s == "" {
		return 0, 0, fmt.Errorf("missing required -shape R,C")
	}
	sep := ","
	if !strings.Contains(s, ",") {
		if strings.Contains(s, "x") {
			sep = "x"
		} else if strings.Contains(s, "X") {
			sep = "X"
		}
	}
	parts := strings.Split(s, sep)
	switch len(parts) {
	case 1:
		c, err := strconv.Atoi(strings.TrimSpace(parts[0]))
		if err != nil || c <= 0 {
			return 0, 0, fmt.Errorf("invalid -shape %q: want R,C or positive C", s)
		}
		return 1, c, nil
	case 2:
		r, err1 := strconv.Atoi(strings.TrimSpace(parts[0]))
		c, err2 := strconv.Atoi(strings.TrimSpace(parts[1]))
		if err1 != nil || err2 != nil || r <= 0 || c <= 0 {
			return 0, 0, fmt.Errorf("invalid -shape %q: want positive R,C", s)
		}
		return r, c, nil
	default:
		return 0, 0, fmt.Errorf("invalid -shape %q: want R,C", s)
	}
}

func parseRoPETailFlag(s string) (int, int, error) {
	s = strings.TrimSpace(s)
	if s == "" {
		return 0, 0, nil
	}
	a, b, ok := strings.Cut(s, ":")
	if !ok {
		return 0, 0, fmt.Errorf("invalid -rope-tail %q: want start:end (e.g. 448:512)", s)
	}
	start, err1 := strconv.Atoi(strings.TrimSpace(a))
	end, err2 := strconv.Atoi(strings.TrimSpace(b))
	if err1 != nil || err2 != nil || start < 0 || end <= start || (end-start)%2 != 0 {
		return 0, 0, fmt.Errorf("invalid -rope-tail %q: start:end must have 0 <= start < end and even width", s)
	}
	return start, end, nil
}

func writeJSONReport(stdout io.Writer, v any) error {
	enc := json.NewEncoder(stdout)
	enc.SetIndent("", "  ")
	return enc.Encode(v)
}

func parseSubcmdFlags(fs *flag.FlagSet, args []string, usage string, stdout io.Writer) (int, bool, error) {
	fs.SetOutput(io.Discard)
	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			fmt.Fprintln(stdout, usage)
			return diff.ExitOK, true, nil
		}
		return diff.ExitUsage, false, err
	}
	return 0, false, nil
}

func runTensorCmd(args []string, stdout io.Writer) (int, error) {
	const usage = "usage: logprobcheck tensor -shape R,C [flags] ref.bin cand.bin\n       logprobcheck tensor -tap-dir [flags] refdir canddir"
	start := time.Now()
	fs := flag.NewFlagSet("tensor", flag.ContinueOnError)
	var (
		dtypeStr     = fs.String("dtype", "f32", "candidate tensor dtype: f32|bf16|f16|fp8e4m3fn|q8_1")
		refDTypeStr  = fs.String("ref-dtype", "", "reference tensor dtype (defaults to -dtype)")
		shapeStr     = fs.String("shape", "", "tensor shape R,C or RxC (or C for 1,C)")
		logits       = fs.Bool("logits", false, "enable logit top-k, margin, rank, and FP64 KL(ref || cand)")
		topK         = fs.Int("topk", 5, "top-k tokens to compare in -logits mode")
		atol         = fs.Float64("atol", 1e-3, "elementwise absolute tolerance")
		rtol         = fs.Float64("rtol", 1e-3, "elementwise relative tolerance")
		relTol       = fs.Float64("rel-tol", 0, "optional aggregate/non-BOS rel-RMSE pass threshold")
		cosMin       = fs.Float64("cos-min", 0, "optional per-row minimum cosine pass threshold")
		maxAbs       = fs.Float64("max-abs", 0, "optional maximum absolute diff pass threshold")
		maxKL        = fs.Float64("max-kl", 0, "optional maximum KL(ref || cand) pass threshold (-logits)")
		bosWarn      = fs.Float64("bos-warn", 0.80, "Frobenius energy share threshold for BOS/single-row outlier warning")
		svdTop       = fs.Int("svd-top", 5, "top dims and rank-1 SVD loadings to report")
		ropeTail     = fs.String("rope-tail", "", "optional complex RoPE channel range start:end (e.g. 448:512)")
		tapDir       = fs.Bool("tap-dir", false, "compare P<pos>.L<layer>.<tap>.<dtype> or DS4 tensor dumps")
		tapCols      = fs.Int("tap-cols", 0, "optional column width for -tap-dir dumps")
		tapMapPath   = fs.String("tap-map", "", "optional JSON file mapping tap filenames to {position,layer,tap,dtype} (-tap-dir)")
		allowPartial = fs.Bool("allow-partial", false, "compare only common taps (non-qualifying, -tap-dir)")
		excludeIDs   intSliceFlag
		rf           receiptFlags
	)
	fs.Var(&excludeIDs, "exclude-id", "token ID(s) to mask out in -logits mode (repeatable or comma-separated)")
	rf.register(fs)
	if code, help, err := parseSubcmdFlags(fs, args, usage, stdout); help || err != nil {
		return code, err
	}
	files := fs.Args()
	if len(files) != 2 {
		return diff.ExitUsage, errors.New(usage)
	}
	visited := make(map[string]bool)
	fs.Visit(func(f *flag.Flag) { visited[f.Name] = true })
	// A zero optional threshold disables that gate in the Go API. Do not
	// silently discard an explicit command-line constraint.
	for _, gate := range []struct {
		name  string
		value float64
	}{
		{"rel-tol", *relTol}, {"cos-min", *cosMin}, {"max-abs", *maxAbs}, {"max-kl", *maxKL},
	} {
		if visited[gate.name] && gate.value == 0 {
			return diff.ExitUsage, fmt.Errorf("-%s must be positive", gate.name)
		}
	}
	ropeStart, ropeEnd, err := parseRoPETailFlag(*ropeTail)
	if err != nil {
		return diff.ExitUsage, err
	}

	elem := visited["atol"] || visited["rtol"]
	if elem || *tapDir {
		if !visited["atol"] {
			*atol = 0
		}
		if !visited["rtol"] {
			*rtol = 0
		}
	}
	if *tapDir {
		for _, unsupported := range []string{"bos-warn", "dtype", "exclude-id", "logits", "max-kl", "ref-dtype", "shape", "svd-top", "topk"} {
			if visited[unsupported] {
				return diff.ExitUsage, fmt.Errorf("flag -%s is not supported with -tap-dir", unsupported)
			}
		}
		var tapMap *nnparity.TapDirMap
		if *tapMapPath != "" {
			tapMap, err = nnparity.LoadTapDirMap(*tapMapPath)
			if err != nil {
				return diff.ExitUsage, err
			}
		}
		opts := nnparity.TapBisectOpts{
			Cols:          *tapCols,
			CheckElemTol:  elem,
			Atol:          *atol,
			Rtol:          *rtol,
			RelTol:        *relTol,
			CosineMin:     *cosMin,
			MaxAbsMax:     *maxAbs,
			RoPETailStart: ropeStart,
			RoPETailEnd:   ropeEnd,
			AllowPartial:  *allowPartial,
			TapMap:        tapMap,
		}
		rep, err := nnparity.CompareTapDirs(files[0], files[1], opts)
		if err != nil {
			return diff.ExitUsage, err
		}
		if err := writeJSONReport(stdout, rep); err != nil {
			return diff.ExitError, err
		}
		if code, err := rf.emit(func(m nnparity.ReceiptMeta) (*cudaprofparity.Receipt, error) { return nnparity.BuildTapReceipt(rep, m) }, start); err != nil {
			return code, err
		}
		return rf.exitCode(rep.Passed), nil
	}

	for _, tapOnly := range []string{"allow-partial", "tap-cols", "tap-map"} {
		if visited[tapOnly] {
			return diff.ExitUsage, fmt.Errorf("flag -%s requires -tap-dir", tapOnly)
		}
	}
	if visited["max-kl"] && !*logits {
		return diff.ExitUsage, errors.New("flag -max-kl requires -logits")
	}

	rows, cols, err := parseShapeFlag(*shapeStr)
	if err != nil {
		return diff.ExitUsage, err
	}
	candDT, err := nnparity.ParseDType(*dtypeStr)
	if err != nil {
		return diff.ExitUsage, err
	}
	refDT := candDT
	if *refDTypeStr != "" {
		if refDT, err = nnparity.ParseDType(*refDTypeStr); err != nil {
			return diff.ExitUsage, err
		}
	}
	refT, err := nnparity.LoadTensorFile(files[0], refDT, rows, cols)
	if err != nil {
		return diff.ExitUsage, err
	}
	candT, err := nnparity.LoadTensorFile(files[1], candDT, rows, cols)
	if err != nil {
		return diff.ExitUsage, err
	}
	rep, err := nnparity.CompareTensors(refT.Values, candT.Values, rows, cols, nnparity.TensorOpts{
		Atol: *atol, Rtol: *rtol, CheckElemTol: elem, RelTol: *relTol, CosineMin: *cosMin, MaxAbsMax: *maxAbs, MaxKL: *maxKL,
		BOSWarnShare: *bosWarn, SVDTopK: *svdTop, Logits: *logits, TopK: *topK, ExcludeIDs: excludeIDs,
		RoPETailStart: ropeStart, RoPETailEnd: ropeEnd,
	})
	if err != nil {
		return diff.ExitUsage, err
	}
	rep.RefSHA256, rep.CandSHA256 = refT.SHA256, candT.SHA256
	if err := writeJSONReport(stdout, rep); err != nil {
		return diff.ExitError, err
	}
	if code, err := rf.emit(func(m nnparity.ReceiptMeta) (*cudaprofparity.Receipt, error) {
		return nnparity.BuildTensorReceipt(rep, m)
	}, start); err != nil {
		return code, err
	}
	return rf.exitCode(rep.Passed), nil
}

func runRouterCmd(args []string, stdout io.Writer) (int, error) {
	const usage = "usage: logprobcheck router [flags] ref.log cand.log\n       logprobcheck router -id-dir -position N [flags] refdir canddir"
	start := time.Now()
	fs := flag.NewFlagSet("router", flag.ContinueOnError)
	var (
		idDir         = fs.Bool("id-dir", false, "compare DS4 router ID dumps only (no weight or score evidence)")
		experts       = fs.Int("experts", 384, "number of routed experts")
		layers        = fs.Int("layers", 0, "expected layer count (0 = infer from matched logs)")
		topK          = fs.Int("topk", 6, "selected experts per token")
		nearTie       = fs.Float64("near-tie", 1e-3, "6th/7th score margin threshold flagging near_tie")
		weightAtol    = fs.Float64("weight-atol", 1e-5, "slot gate-weight absolute tolerance")
		bisectCutoff  = fs.Float64("bisect-cutoff", 0.98, "residual cosine cutoff when expert sets agree")
		refResDir     = fs.String("ref-residuals", "", "optional directory of reference L<layer>.f32/.bf16 residuals")
		candResDir    = fs.String("cand-residuals", "", "optional directory of candidate L<layer>.f32/.bf16 residuals")
		residualWidth = fs.Int("residual-width", 20480, "elements per token residual row")
		position      = fs.Int("position", 42, "token position for residuals or first position of router ID dumps")
		rf            receiptFlags
	)
	rf.register(fs)
	if code, help, err := parseSubcmdFlags(fs, args, usage, stdout); help || err != nil {
		return code, err
	}
	files := fs.Args()
	if len(files) != 2 {
		return diff.ExitUsage, errors.New(usage)
	}
	if (*refResDir == "") != (*candResDir == "") {
		return diff.ExitUsage, errors.New("both -ref-residuals and -cand-residuals must be provided together")
	}

	opts := nnparity.RouterOpts{
		NumExperts: *experts, TopK: *topK, ExpectedLayers: *layers,
		NearTieThreshold: *nearTie, WeightAtol: *weightAtol, BisectCutoff: *bisectCutoff,
		Position: *position, ResidualWidth: *residualWidth,
	}
	if *idDir {
		var hasPos bool
		var invalid string
		fs.Visit(func(f *flag.Flag) {
			switch f.Name {
			case "position":
				hasPos = true
			case "id-dir", "experts", "topk", "layers", "exit-blocked":
			default:
				invalid = f.Name
			}
		})
		if !hasPos {
			return diff.ExitUsage, errors.New("-id-dir requires -position")
		}
		if invalid != "" {
			return diff.ExitUsage, fmt.Errorf("-%s does not apply to -id-dir", invalid)
		}
		rep, err := compareRouterIDs(files[0], files[1], opts)
		if err != nil {
			return diff.ExitUsage, err
		}
		if err := writeJSONReport(stdout, rep); err != nil {
			return diff.ExitError, err
		}
		return rf.exitCode(rep.Passed), nil
	}
	refLayers, err := nnparity.LoadRouteFile(files[0], opts)
	if err != nil {
		return diff.ExitUsage, err
	}
	candLayers, err := nnparity.LoadRouteFile(files[1], opts)
	if err != nil {
		return diff.ExitUsage, err
	}
	rep, err := nnparity.CompareRouters(refLayers, candLayers, opts)
	if err != nil {
		return diff.ExitUsage, err
	}
	if *refResDir != "" && rep.AllExpertSetsAgree {
		refRes, bisect, fallback, err := nnparity.LoadResidualsDir(*refResDir, *residualWidth, *position)
		if err != nil {
			return diff.ExitUsage, err
		}
		candRes, _, _, err := nnparity.LoadResidualsDir(*candResDir, *residualWidth, *position)
		if err != nil {
			return diff.ExitUsage, err
		}
		if err := nnparity.AttachResidualBisection(rep, refRes, candRes, bisect, fallback, *bisectCutoff, *position); err != nil {
			return diff.ExitUsage, err
		}
	}
	if code, err := rf.emit(func(m nnparity.ReceiptMeta) (*cudaprofparity.Receipt, error) {
		return nnparity.BuildRouterReceipt(rep, m)
	}, start); err != nil {
		return code, err
	}
	if err := writeJSONReport(stdout, rep); err != nil {
		return diff.ExitError, err
	}
	return rf.exitCode(rep.Passed), nil
}

func runBinFlipCmd(args []string, stdout io.Writer) (int, error) {
	const usage = "usage: logprobcheck binflip -quant q8_1|fp8e4m3fn -shape R,C [flags] ref.bin [cand.bin]"
	start := time.Now()
	fs := flag.NewFlagSet("binflip", flag.ContinueOnError)
	var (
		quantStr = fs.String("quant", "", "target quantization format: q8_1|fp8e4m3fn")
		dtypeStr = fs.String("dtype", "f32", "input tensor storage dtype: f32|bf16|f16|fp8e4m3fn|q8_1")
		shapeStr = fs.String("shape", "", "tensor shape R,C or RxC (or C for 1,C)")
		eps      = fs.Float64("eps", 1e-5, "perturbation magnitude when -cand is omitted")
		candPath = fs.String("cand", "", "optional candidate pre-quantization tensor path")
		topK     = fs.Int("topk", 5, "top flip-concentrated dims to report")
		maxFlips = fs.Int("max-flips", -1, "optional maximum allowed observed flips (>=0 enables gate)")
		rf       receiptFlags
	)
	rf.register(fs)
	if code, help, err := parseSubcmdFlags(fs, args, usage, stdout); help || err != nil {
		return code, err
	}
	files := fs.Args()
	if len(files) < 1 || len(files) > 2 {
		return diff.ExitUsage, errors.New(usage)
	}
	if strings.TrimSpace(*quantStr) == "" {
		return diff.ExitUsage, errors.New("missing required -quant q8_1|fp8e4m3fn")
	}
	quantDT, err := nnparity.ParseDType(*quantStr)
	if err != nil {
		return diff.ExitUsage, err
	}
	inDT, err := nnparity.ParseDType(*dtypeStr)
	if err != nil {
		return diff.ExitUsage, err
	}
	rows, cols, err := parseShapeFlag(*shapeStr)
	if err != nil {
		return diff.ExitUsage, err
	}
	refT, err := nnparity.LoadTensorFile(files[0], inDT, rows, cols)
	if err != nil {
		return diff.ExitUsage, err
	}
	cPath := *candPath
	if len(files) == 2 {
		if cPath != "" {
			return diff.ExitUsage, errors.New("cannot specify both -cand and second positional argument")
		}
		cPath = files[1]
	}
	var candVals []float64
	if cPath != "" {
		candT, err := nnparity.LoadTensorFile(cPath, inDT, rows, cols)
		if err != nil {
			return diff.ExitUsage, err
		}
		candVals = candT.Values
	}
	rep, err := nnparity.SimulateBinFlips(quantDT, refT.Values, rows, cols, nnparity.BinFlipOpts{Eps: *eps, Cand: candVals, TopK: *topK})
	if err != nil {
		return diff.ExitUsage, err
	}
	pass := rep.AllFinite && (*maxFlips < 0 || rep.ObservedFlips <= *maxFlips)
	if code, err := rf.emit(func(m nnparity.ReceiptMeta) (*cudaprofparity.Receipt, error) {
		return nnparity.BuildBinFlipReceipt(rep, pass, m)
	}, start); err != nil {
		return code, err
	}
	out := struct {
		Passed bool `json:"passed"`
		*nnparity.BinFlipReport
	}{pass, rep}
	if err := writeJSONReport(stdout, out); err != nil {
		return diff.ExitError, err
	}
	return rf.exitCode(pass), nil
}
