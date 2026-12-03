// Command cudaeval runs and grades MCP-only CUDA evaluation tasks.
package main

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"os"
	"os/exec"
	"os/signal"
	"path/filepath"
	"strings"
	"time"
)

type task struct {
	ID           string   `json:"id"`
	Prompt       string   `json:"prompt"`
	Writable     []string `json:"writable"`
	Entries      []string `json:"locked_entries"`
	Profile      string   `json:"profile,omitempty"`
	Static       bool     `json:"static_only"`
	StaticCheck  string   `json:"static_check,omitempty"`
	ABI          string   `json:"baseline_ptx,omitempty"`
	Shared       int      `json:"shared_bytes,omitempty"`
	BlockX       int      `json:"block_x,omitempty"`
	Yield        *int     `json:"yield_param,omitempty"`
	RequireEdits []string `json:"require_edits,omitempty"`
}

type runConfig struct {
	task
	dir, out, server, wrapper, mode, model, provider, replay string
	turns                                                    int
}

func main() {
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
	defer stop()
	if err := command(ctx, os.Args[1:]); err != nil {
		fmt.Fprintln(os.Stderr, "cudaeval:", err)
		os.Exit(1)
	}
}

func command(ctx context.Context, args []string) error {
	if len(args) == 0 {
		return errors.New("usage: cudaeval grade|run|canary")
	}
	switch args[0] {
	case "grade":
		f := flag.NewFlagSet("grade", flag.ContinueOnError)
		stream := f.String("stream", "", "Claude stream JSONL")
		taskDir := f.String("task", "", "optional task pack for task-specific grading")
		if err := f.Parse(args[1:]); err != nil {
			return err
		}
		if f.NArg() != 1 {
			return errors.New("usage: cudaeval grade [-task dir] [-stream log.jsonl] latest.txtar")
		}
		card, err := gradeFile(f.Arg(0))
		if err == nil && *taskDir != "" {
			var t task
			t, err = loadTask(*taskDir)
			if err == nil {
				err = gradeTask(&card, f.Arg(0), *taskDir, t)
			}
			if err != nil {
				card.Pass = false
			}
		}
		if err == nil && *stream != "" {
			card.Cost, err = streamUsage(*stream, false)
			if err == nil {
				var t transcript
				t, err = readTranscript(*stream, "claude-mcp-only")
				if err == nil {
					card.addTranscript(t)
				}
			}
		}
		return errors.Join(err, writeJSON(os.Stdout, card))
	case "run":
		var c runConfig
		f := flag.NewFlagSet("run", flag.ContinueOnError)
		f.StringVar(&c.mode, "mode", "", "claude-mcp-only or mcp-api")
		f.StringVar(&c.dir, "task", "", "task pack directory")
		f.StringVar(&c.out, "out-dir", "", "new output directory")
		f.StringVar(&c.server, "server", "cudalspmcp", "cudalspmcp executable")
		f.StringVar(&c.wrapper, "wrapper", os.Getenv("CUDAEVAL_WRAPPER"), "claude-mcp-only executable (or CUDAEVAL_WRAPPER)")
		f.StringVar(&c.provider, "provider", "openai", "openai, anthropic, or gemini")
		f.StringVar(&c.model, "model", "", "provider model name")
		f.StringVar(&c.replay, "replay", "", "offline provider reply array")
		f.IntVar(&c.turns, "max-turns", 20, "maximum model turns")
		timeout := f.Duration("timeout", 5*time.Minute, "run deadline")
		if err := f.Parse(args[1:]); err != nil {
			return err
		}
		if f.NArg() != 0 || c.dir == "" || c.out == "" || c.turns < 1 || *timeout <= 0 {
			return errors.New("run requires -task, -out-dir, and positive limits")
		}
		if c.mode == "claude-mcp-only" && c.wrapper == "" {
			return errors.New("run mode claude-mcp-only requires -wrapper or CUDAEVAL_WRAPPER")
		}
		ctx, cancel := context.WithTimeout(ctx, *timeout)
		defer cancel()
		return c.run(ctx)
	case "canary":
		f := flag.NewFlagSet("canary", flag.ContinueOnError)
		server := f.String("server", "cudalspmcp", "cudalspmcp executable")
		suite := f.String("suite", "testdata/tasks", "task suite directory")
		if err := f.Parse(args[1:]); err != nil {
			return err
		}
		return canaries(ctx, *server, *suite)
	default:
		return fmt.Errorf("unknown command %q", args[0])
	}
}

func (c *runConfig) load() error {
	var err error
	c.dir, err = filepath.Abs(c.dir)
	if err != nil {
		return err
	}
	c.out, err = filepath.Abs(c.out)
	if err != nil {
		return err
	}
	c.server, err = exec.LookPath(c.server)
	if err != nil {
		return err
	}
	c.server, err = filepath.Abs(c.server)
	if err != nil {
		return err
	}
	c.task, err = loadTask(c.dir)
	return err
}

func loadTask(dir string) (task, error) {
	var t task
	raw, err := os.ReadFile(filepath.Join(dir, "task.json"))
	if err != nil {
		return t, err
	}
	if err := json.Unmarshal(raw, &t); err != nil {
		return t, err
	}
	if t.ID == "" || t.Prompt == "" {
		return t, errors.New("task requires id and prompt")
	}
	if t.StaticCheck != "" {
		raw, err := os.ReadFile(filepath.Join(dir, "fixture.json"))
		if err != nil {
			return t, err
		}
		var f struct {
			ABI    string `json:"baseline_ptx"`
			Yield  *int   `json:"yield_param"`
			Shared int    `json:"shared_bytes"`
			BlockX int    `json:"block_x"`
		}
		if err := json.Unmarshal(raw, &f); err != nil {
			return t, err
		}
		t.ABI, t.Yield, t.Shared, t.BlockX = f.ABI, f.Yield, f.Shared, f.BlockX
	}
	return t, nil
}

func (c runConfig) serverArgs() []string {
	args := []string{
		"-seed", filepath.Join(c.dir, "seed.txtar"),
		"-writable", strings.Join(c.Writable, ","),
		"-lock-entries", strings.Join(c.Entries, ","),
		"-feedback-dir", filepath.Join(c.out, "feedback"),
		"-out-dir", c.out,
	}
	if !c.Static {
		args = append(args, "-fixture", filepath.Join(c.dir, "fixture.json"),
			"-holdout-fixture", filepath.Join(c.dir, "holdout_fixture.json"))
	}
	if c.Profile != "" {
		args = append(args, "-profile", filepath.Join(c.dir, c.Profile))
	}
	if c.ABI != "" {
		args = append(args, "-baseline-ptx", filepath.Join(c.dir, c.ABI))
	}
	if c.Yield != nil {
		args = append(args, "-yield-param", fmt.Sprint(*c.Yield))
	}
	if c.Shared != 0 {
		args = append(args, "-shared-bytes", fmt.Sprint(c.Shared))
	}
	if c.BlockX != 0 {
		args = append(args, "-block-x", fmt.Sprint(c.BlockX))
	}
	return args
}

func (c runConfig) run(ctx context.Context) error {
	if err := c.load(); err != nil {
		return err
	}
	if err := os.Mkdir(c.out, 0o700); err != nil {
		return fmt.Errorf("create run directory: %w", err)
	}
	var cost *usage
	var mode string
	var runErr error
	switch c.mode {
	case "claude-mcp-only":
		mode = "mode_a_strict_mcp"
		cost, runErr = c.modeA(ctx)
	case "mcp-api":
		mode = "mode_b_sdk_mcp"
		var p Provider
		p, runErr = c.newProvider()
		if runErr == nil {
			cost, runErr = c.modeB(ctx, p)
		}
	default:
		return fmt.Errorf("unknown run mode %q", c.mode)
	}
	latest := filepath.Join(c.out, "latest.txtar")
	card, gradeErr := gradeFile(latest)
	if card.Schema == "" {
		card, _ = grade(nil)
		delete(card.Artifacts, "latest_txtar_sha256")
	}
	card.Task, card.Mode, card.Cost = c.ID, mode, cost
	if gradeErr == nil {
		gradeErr = gradeTask(&card, latest, c.dir, c.task)
	}
	if runErr == nil {
		stream := "stream.jsonl"
		if c.mode == "mcp-api" {
			stream = "tool-stream.jsonl"
		}
		t, err := readTranscript(filepath.Join(c.out, stream), c.mode)
		if err != nil {
			runErr = fmt.Errorf("read tool transcript: %w", err)
		} else {
			card.addTranscript(t)
		}
	}

	if runErr != nil || gradeErr != nil {
		card.Pass = false
	}
	f, err := os.OpenFile(filepath.Join(c.out, "scorecard.json"), os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0o600)
	if err != nil {
		return errors.Join(err, runErr, gradeErr)
	}
	writeErr := writeJSON(f, card)
	if !card.Pass && runErr == nil && gradeErr == nil {
		gradeErr = errors.New("task did not pass; see scorecard.json")
	}
	return errors.Join(runErr, gradeErr, writeErr, f.Close())
}
