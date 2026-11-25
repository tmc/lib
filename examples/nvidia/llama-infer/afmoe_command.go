package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/tmc/lib/examples/internal/afmoe"
)

type afmoeRunOptions = afmoe.RunOptions

func runAfmoeMini(opt afmoeRunOptions) error {
	return afmoe.RunMini(opt, parseTokenIDs, runAfmoeEngineSteps, processStart)
}

func routeAfmoeFromFlags() (bool, error) {
	enabled := os.Getenv("LLAMA_AFMOE_NATIVE_ENABLE")
	if enabled != "" && enabled != "0" && enabled != "1" {
		return true, fmt.Errorf("LLAMA_AFMOE_NATIVE_ENABLE must be 0 or 1")
	}
	if *modelPath == "" {
		if enabled == "1" || *afmoeScatterFlag != "" {
			return true, fmt.Errorf("afmoe requires explicit -model")
		}
		return false, nil
	}
	data, err := os.ReadFile(filepath.Join(*modelPath, "config.json"))
	if err != nil {
		if enabled == "1" {
			return true, fmt.Errorf("afmoe config: %w", err)
		}
		return false, nil
	}
	var config struct {
		ModelType string `json:"model_type"`
	}
	if err := json.Unmarshal(data, &config); err != nil {
		if enabled == "1" {
			return true, fmt.Errorf("afmoe config: %w", err)
		}
		return false, nil
	}
	if config.ModelType != "afmoe" {
		if enabled == "1" || *afmoeScatterFlag != "" {
			return true, fmt.Errorf("AFMoE mode requires model_type=afmoe")
		}
		return false, nil
	}
	if enabled != "1" {
		return true, fmt.Errorf("afmoe runtime is gated: set LLAMA_AFMOE_NATIVE_ENABLE=1 only after native conformance admission")
	}
	allowed := map[string]bool{"model": true, "token-ids": true, "steps": true, "max-context": true, "weight-dtype": true, "warmup": true, "afmoe-scatter": true, "temp": true, "engine-step-times": true}
	var unsupported []string
	flag.Visit(func(f *flag.Flag) {
		if !allowed[f.Name] {
			unsupported = append(unsupported, "-"+f.Name)
		}
	})
	if len(unsupported) > 0 {
		return true, fmt.Errorf("afmoe mode does not support %s", strings.Join(unsupported, ", "))
	}
	if *weightDTypeFlag != "bf16" || *tempFlag != 0 {
		return true, fmt.Errorf("afmoe mode requires -weight-dtype=bf16 and greedy temperature zero")
	}
	if *engineStepTimesFlag {
		if !*warmUpFlag {
			return true, fmt.Errorf("afmoe -engine-step-times requires -warmup=true")
		}
		if err := validateEngineStepOptions(engineStepOptionsFromFlags()); err != nil {
			return true, err
		}
	}
	return true, runAfmoeMini(afmoeRunOptions{Model: *modelPath, TokenIDs: *tokenIDsFlag, Steps: *stepsFlag, Context: *maxContextFlag, Scatter: *afmoeScatterFlag, Warmup: *warmUpFlag, EngineSteps: *engineStepTimesFlag})
}

// runAfmoeEngineSteps runs one full-shape warmup request and one measured
// request through the shared engine-step emitter, as the dense
// -engine-step-times path does. Each row's interval runs from input staging,
// after the drain, through the synchronized scalar host ID; row 0 is the
// whole sequential prompt.
func runAfmoeEngineSteps(w io.Writer, prompt []int32, steps, context int, reset, drain func() error, forward func(int32, int, bool) (int32, error), now func() time.Time) error {
	prefill := func(tok int32, pos int) (int32, error) { return forward(tok, pos, pos == len(prompt)-1) }
	plain := func(_ int, tok int32, pos int) (int32, error) { return forward(tok, pos, true) }
	warm, err := warmupEngineSteps(prompt, steps, context, reset, drain, prefill, plain, now)
	if err != nil {
		return fmt.Errorf("afmoe: %w", err)
	}
	fmt.Fprintf(w, "ENGINE_WARMUP requests=1 prompt_tokens=%d generated_tokens=%d kv_reset=physical_zero\nWARMUP_GEN_IDS: %v\n", len(prompt), len(warm), warm)
	fmt.Fprintf(w, "Ready Time   : %v after startup\n", time.Since(processStart))
	var ids []int32
	emit := func(tok int32) error { ids = append(ids, tok); return nil }
	packets, err := generateEngineSteps(prompt, steps, context, drain, prefill, plain, emit, now)
	if err != nil {
		return fmt.Errorf("afmoe: %w", err)
	}
	fmt.Fprintf(w, "\nENGINE_REQUEST boundary=%s request_id=cli prompt_tokens=%d generated_tokens=%d decode_steps=%d decode_time=step_wall_sum\n", engineStepBoundary, len(prompt), len(packets), len(packets)-1)
	if err := writeEngineSteps(w, packets); err != nil {
		return err
	}
	var decode int64
	for _, p := range packets[1:] {
		decode += p.WallNS
	}
	_, err = fmt.Fprintf(w, "\nGEN_IDS: %v\nENGINE_TIMING prefill_wall_ns=%d decode_wall_sum_ns=%d decode_intervals=%d legacy_metrics=omitted\n", ids, packets[0].WallNS, decode, len(packets)-1)
	return err
}
