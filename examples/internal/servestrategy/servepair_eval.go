package servestrategy

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"maps"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"time"
)

// servepairReservedFlags are the llama-infer flags owned by
// github.com/tmc/ais/cmd/servepair; baseline and candidate .flags
// files may not set them.
var servepairReservedFlags = []string{"model", "path", "serve", "http", "serve-step-log"}

// ServepairConfig configures a subprocess Evaluator backed by the
// github.com/tmc/ais servepair command in -time mode. The servepair
// binary must emit an authoritative finite positive "goodput" field in
// its stdout JSON report; reports carrying only "median_speedup" are
// rejected with an error.
type ServepairConfig struct {
	// Servepair is the servepair binary path or command name resolved
	// via exec.LookPath at construction time.
	Servepair string
	// BaseArgs are optional arguments prepended before servepair's
	// flags (for example, a wrapper or test-helper arguments).
	BaseArgs []string
	// BaselineFlags is the baseline .flags file body passed as
	// servepair's first positional argument. It must be non-empty and
	// must not set reserved harness flags.
	BaselineFlags string
	// Model is the checkpoint directory passed to servepair -model.
	Model string
	// EngineBin, CandBin, and Bench map to servepair's -bin, -cand-bin,
	// and -bench flags when non-empty.
	EngineBin string
	CandBin   string
	Bench     string
	// TraceArgs maps each Trial.Trace digest to the -trace-args string
	// passed to servepair. Every evaluated Trial.Trace must resolve to
	// a non-empty entry.
	TraceArgs map[string]string
	// Rounds, Metric, MinSpeedup, and TPOTTol map to servepair's
	// -rounds, -metric, -min-speedup, and -tpot-tol flags when set.
	Rounds     int
	Metric     string
	MinSpeedup float64
	TPOTTol    float64
	// Timeout bounds each servepair invocation when positive.
	Timeout time.Duration
	// TempDir is the parent directory for per-trial temporary .flags
	// directories. Empty uses os.TempDir.
	TempDir string
	// Env holds optional extra KEY=VALUE entries appended to the
	// subprocess environment.
	Env []string
}

type servepairReport struct {
	Mode    string   `json:"mode"`
	Pass    bool     `json:"pass"`
	Reason  string   `json:"reason,omitempty"`
	Goodput *float64 `json:"goodput,omitempty"`
}

// NewServepairEvaluator returns an Evaluator that runs servepair -time
// as a subprocess for each trial. Exit 0 requires an authoritative
// finite positive "goodput" JSON field on stdout; reports carrying only
// "median_speedup" (or missing, null, non-positive, or non-finite
// "goodput") are rejected with an error. Exit 1 returns a gate
// rejection (Evaluation{Passed: false}, nil); exit 2, timeouts,
// reserved flags, and malformed JSON return an error.
func NewServepairEvaluator(cfg ServepairConfig) (Evaluator, error) {
	if strings.TrimSpace(cfg.Servepair) == "" {
		return nil, fmt.Errorf("servestrategy: servepair binary path is required")
	}
	binPath, err := exec.LookPath(cfg.Servepair)
	if err != nil {
		return nil, fmt.Errorf("servestrategy: lookup servepair %q: %w", cfg.Servepair, err)
	}
	if err := validateFlagsBody("baseline", cfg.BaselineFlags); err != nil {
		return nil, err
	}
	if strings.TrimSpace(cfg.Model) == "" {
		return nil, fmt.Errorf("servestrategy: servepair model directory is required")
	}
	if len(cfg.TraceArgs) == 0 {
		return nil, fmt.Errorf("servestrategy: servepair requires at least one trace mapping")
	}
	traceArgs := make(map[string]string, len(cfg.TraceArgs))
	for k, v := range cfg.TraceArgs {
		if strings.TrimSpace(k) == "" || strings.TrimSpace(v) == "" {
			return nil, fmt.Errorf("servestrategy: servepair trace mapping requires non-empty digest and args")
		}
		traceArgs[k] = v
	}
	if cfg.Rounds < 0 {
		return nil, fmt.Errorf("servestrategy: servepair rounds must be nonnegative")
	}
	switch cfg.Metric {
	case "", "p99", "p50", "mean":
	default:
		return nil, fmt.Errorf("servestrategy: unknown servepair metric %q", cfg.Metric)
	}
	if cfg.MinSpeedup < 0 || math.IsNaN(cfg.MinSpeedup) || math.IsInf(cfg.MinSpeedup, 0) {
		return nil, fmt.Errorf("servestrategy: invalid servepair min_speedup %g", cfg.MinSpeedup)
	}
	if cfg.TPOTTol < 0 || cfg.TPOTTol >= 1 || math.IsNaN(cfg.TPOTTol) || math.IsInf(cfg.TPOTTol, 0) {
		return nil, fmt.Errorf("servestrategy: invalid servepair tpot_tol %g", cfg.TPOTTol)
	}
	if cfg.Timeout < 0 {
		return nil, fmt.Errorf("servestrategy: servepair timeout must be nonnegative")
	}

	baseArgs := slices.Clone(cfg.BaseArgs)
	extraEnv := slices.Clone(cfg.Env)
	baselineFlags := cfg.BaselineFlags
	model := cfg.Model
	engineBin := cfg.EngineBin
	candBin := cfg.CandBin
	bench := cfg.Bench
	rounds := cfg.Rounds
	metric := cfg.Metric
	minSpeedup := cfg.MinSpeedup
	tpotTol := cfg.TPOTTol
	timeout := cfg.Timeout
	tempDir := cfg.TempDir
	traces := maps.Clone(traceArgs)

	return func(ctx context.Context, choice Choice, trial Trial) (Evaluation, error) {
		if err := ctx.Err(); err != nil {
			return Evaluation{}, err
		}
		if strings.TrimSpace(trial.Trace) == "" {
			return Evaluation{}, fmt.Errorf("servestrategy: servepair trial requires a trace digest")
		}
		traceFlag, ok := traces[trial.Trace]
		if !ok {
			return Evaluation{}, fmt.Errorf("servestrategy: unknown servepair trace %q", trial.Trace)
		}
		if choice.Tol.Approx() != 0 {
			return Evaluation{}, fmt.Errorf("servestrategy: servepair evaluator refuses non-lossless tolerance %s", choice.Tol)
		}
		candFlags := choice.Flags
		if strings.TrimSpace(candFlags) == "" && choice.Strategy != (Strategy{}) {
			var ferr error
			candFlags, ferr = choice.Strategy.Flags()
			if ferr != nil {
				return Evaluation{}, ferr
			}
		}
		if err := validateFlagsBody("candidate", candFlags); err != nil {
			return Evaluation{}, err
		}

		dir, err := os.MkdirTemp(tempDir, "servestrategy-servepair-*")
		if err != nil {
			return Evaluation{}, fmt.Errorf("servestrategy: create servepair temp dir: %w", err)
		}
		defer os.RemoveAll(dir)

		basePath := filepath.Join(dir, "baseline.flags")
		candPath := filepath.Join(dir, "candidate.flags")
		if err := os.WriteFile(basePath, []byte(baselineFlags), 0o600); err != nil {
			return Evaluation{}, fmt.Errorf("servestrategy: write baseline flags: %w", err)
		}
		if err := os.WriteFile(candPath, []byte(candFlags), 0o600); err != nil {
			return Evaluation{}, fmt.Errorf("servestrategy: write candidate flags: %w", err)
		}

		args := make([]string, 0, len(baseArgs)+20)
		args = append(args, baseArgs...)
		args = append(args, "-time", "-model", model)
		if engineBin != "" {
			args = append(args, "-bin", engineBin)
		}
		if candBin != "" {
			args = append(args, "-cand-bin", candBin)
		}
		if bench != "" {
			args = append(args, "-bench", bench)
		}
		args = append(args, "-trace-args", traceFlag, "-seed", strconv.FormatUint(trial.Seed, 10))
		if rounds > 0 {
			args = append(args, "-rounds", strconv.Itoa(rounds))
		}
		if metric != "" {
			args = append(args, "-metric", metric)
		}
		if minSpeedup > 0 {
			args = append(args, "-min-speedup", strconv.FormatFloat(minSpeedup, 'g', -1, 64))
		}
		if tpotTol > 0 {
			args = append(args, "-tpot-tol", strconv.FormatFloat(tpotTol, 'g', -1, 64))
		}
		args = append(args, basePath, candPath)

		runCtx := ctx
		var cancel context.CancelFunc
		if timeout > 0 {
			runCtx, cancel = context.WithTimeout(ctx, timeout)
			defer cancel()
		}

		cmd := exec.CommandContext(runCtx, binPath, args...)
		setProcessGroup(cmd)
		cmd.WaitDelay = 2 * time.Second
		if len(extraEnv) > 0 {
			cmd.Env = append(os.Environ(), extraEnv...)
		}
		var stdout, stderr bytes.Buffer
		cmd.Stdout = &stdout
		cmd.Stderr = &stderr

		runErr := cmd.Run()
		if ctxErr := runCtx.Err(); ctxErr != nil {
			return Evaluation{}, fmt.Errorf("servestrategy: servepair aborted: %w", ctxErr)
		}
		if runErr != nil {
			var exitErr *exec.ExitError
			if errors.As(runErr, &exitErr) && exitErr.ExitCode() == 1 {
				if trimmed := bytes.TrimSpace(stdout.Bytes()); len(trimmed) > 0 {
					rep, perr := parseServepairReport(trimmed)
					if perr != nil {
						return Evaluation{}, fmt.Errorf("servestrategy: servepair exit 1 malformed report: %w", perr)
					}
					if rep.Pass {
						return Evaluation{}, fmt.Errorf("servestrategy: servepair exit 1 reported pass=true")
					}
				}
				return Evaluation{Passed: false}, nil
			}
			msg := strings.TrimSpace(stderr.String())
			if msg != "" {
				return Evaluation{}, fmt.Errorf("servestrategy: servepair failed: %w: %s", runErr, msg)
			}
			return Evaluation{}, fmt.Errorf("servestrategy: servepair failed: %w", runErr)
		}

		rep, err := parseServepairReport(bytes.TrimSpace(stdout.Bytes()))
		if err != nil {
			return Evaluation{}, fmt.Errorf("servestrategy: servepair report: %w", err)
		}
		if !rep.Pass {
			return Evaluation{}, fmt.Errorf("servestrategy: servepair exited 0 with pass=false (%s)", rep.Reason)
		}
		if rep.Mode != "" && rep.Mode != "time" {
			return Evaluation{}, fmt.Errorf("servestrategy: servepair reported unexpected mode %q", rep.Mode)
		}
		score, err := servepairScore(rep)
		if err != nil {
			return Evaluation{}, err
		}
		return Evaluation{Passed: true, Score: score}, nil
	}, nil
}

func validateFlagsBody(who, body string) error {
	tokens := 0
	for line := range strings.Lines(body) {
		if strings.HasPrefix(strings.TrimSpace(line), "#") {
			continue
		}
		for _, tok := range strings.Fields(line) {
			tokens++
			if !strings.HasPrefix(tok, "-") {
				continue
			}
			name := strings.TrimLeft(tok, "-")
			name, _, _ = strings.Cut(name, "=")
			if slices.Contains(servepairReservedFlags, name) {
				return fmt.Errorf("servestrategy: %s flags set reserved servepair flag -%s", who, name)
			}
		}
	}
	if tokens == 0 {
		return fmt.Errorf("servestrategy: %s flags are empty", who)
	}
	return nil
}

func parseServepairReport(raw []byte) (servepairReport, error) {
	if len(raw) == 0 {
		return servepairReport{}, fmt.Errorf("empty stdout")
	}
	var rep servepairReport
	dec := json.NewDecoder(bytes.NewReader(raw))
	if err := dec.Decode(&rep); err != nil {
		return servepairReport{}, err
	}
	var trailing any
	if err := dec.Decode(&trailing); !errors.Is(err, io.EOF) {
		return servepairReport{}, fmt.Errorf("unexpected trailing data after JSON report")
	}
	return rep, nil
}

func servepairScore(rep servepairReport) (float64, error) {
	if rep.Goodput == nil {
		return 0, fmt.Errorf("servestrategy: servepair report missing authoritative goodput")
	}
	score := *rep.Goodput
	if math.IsNaN(score) || math.IsInf(score, 0) || score <= 0 {
		return 0, fmt.Errorf("servestrategy: servepair reported invalid goodput %g", score)
	}
	return score, nil
}
