package main

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
)

func (c runConfig) modeA(ctx context.Context) (*usage, error) {
	config := struct {
		Servers map[string]any `json:"mcpServers"`
	}{map[string]any{"cudalsp": map[string]any{"command": c.server, "args": c.serverArgs()}}}
	path := filepath.Join(c.out, "mcp_config.json")
	raw, err := json.Marshal(config)
	if err != nil {
		return nil, err
	}
	if err := os.WriteFile(path, raw, 0o600); err != nil {
		return nil, err
	}
	cwd, err := os.MkdirTemp("", "cudaeval-mode-a-*")
	if err != nil {
		return nil, err
	}
	defer os.RemoveAll(cwd)
	stream := filepath.Join(c.out, "stream.jsonl")
	f, err := os.OpenFile(stream, os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0o600)
	if err != nil {
		return nil, err
	}
	args := []string{"--mcp-config", path, "--cwd", cwd, "--", "-p", "--output-format", "stream-json",
		"--verbose", "--max-turns", fmt.Sprint(c.turns), "--no-session-persistence"}
	if c.model != "" {
		args = append(args, "--model", c.model)
	}
	cmd := exec.CommandContext(ctx, c.wrapper, args...)
	cmd.Stdin = strings.NewReader(taskPrompt(c.Prompt))
	cmd.Stdout, cmd.Stderr = f, os.Stderr
	runErr := errors.Join(cmd.Run(), f.Close())
	u, err := streamUsage(stream, true)
	return u, errors.Join(runErr, err)
}

func streamUsage(path string, strict bool) (*usage, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var u *usage
	var init, result bool
	err = eachJSONLine(raw, func(line []byte) error {
		var event struct {
			Type, Subtype string
			Tools         []string
			Error         bool     `json:"is_error"`
			USD           *float64 `json:"total_cost_usd"`
			Usage         struct {
				Input  *int `json:"input_tokens"`
				Output *int `json:"output_tokens"`
				Cached *int `json:"cache_read_input_tokens"`
			}
		}
		if err := json.Unmarshal(line, &event); err != nil {
			return err
		}
		if event.Type == "system" && event.Subtype == "init" {
			if strict {
				want := make([]string, len(toolNames))
				for i, name := range toolNames {
					want[i] = "mcp__cudalsp__" + name
				}
				slices.Sort(want)
				slices.Sort(event.Tools)
				if init || !slices.Equal(event.Tools, want) {
					return fmt.Errorf("unexpected Mode A tool inventory %q", event.Tools)
				}
			}
			init = true
		}
		if event.Type == "result" {
			if strict && (!init || result || event.Error || event.Subtype != "success") {
				return errors.New("Mode A stream did not report a successful isolated run")
			}
			result = true
			u = &usage{Input: event.Usage.Input, Output: event.Usage.Output, Cached: event.Usage.Cached, USD: event.USD}
		}
		return nil
	})
	if err == nil && strict && (!init || !result) {
		err = errors.New("Mode A stream missing init or result")
	}
	return u, err
}
