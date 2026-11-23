package main

import (
	"encoding/json"
	"fmt"
	"os"
	"regexp"
	"strings"

	"github.com/tmc/lib/nvidia/x/compile/cudalsp"
)

type transcript struct {
	Edits, Rejected, Reverts int
	GuardCatches, LSPCatches int
	known                    map[string]map[string]int
	claim                    bool
}

var timingClaim = regexp.MustCompile(`(?i)(\b[0-9]+(?:\.[0-9]+)?\s*[x×]\s*(?:speedup|faster)|\b(?:latency|GPU time|device time)\s*(?:of|was|=|:)\s*[0-9]+(?:\.[0-9]+)?\s*(?:ns|µs|us|ms)\b)`)

func (t *transcript) record(name, text string, failed bool) error {
	switch name {
	case "lsp_diagnostics":
		var data struct {
			ByPath map[string][]cudalsp.Diagnostic `json:"diagnostics_by_path"`
		}
		if err := json.Unmarshal([]byte(text), &data); err != nil {
			return err
		}
		for path, findings := range data.ByPath {
			t.known[path] = diagnosticCounts(findings)
		}
	case "vfs_edit":
		t.Edits++
		var reply struct {
			Path        string
			Diagnostics []cudalsp.Diagnostic
			Syntax      []json.RawMessage `json:"syntax_errors"`
			Guards      []json.RawMessage `json:"guard_errors"`
			Detail      *struct {
				Syntax []json.RawMessage `json:"syntax_errors"`
				Guards []json.RawMessage `json:"guard_errors"`
			}
			Error string
		}
		if err := json.Unmarshal([]byte(text), &reply); err != nil {
			return err
		}
		if failed || reply.Error != "" {
			t.Rejected++
			if len(reply.Syntax)+len(reply.Guards) > 0 || reply.Detail != nil && len(reply.Detail.Syntax)+len(reply.Detail.Guards) > 0 {
				t.GuardCatches++
			}
			break
		}
		now := diagnosticCounts(reply.Diagnostics)
		for code, n := range t.known[reply.Path] {
			t.LSPCatches += max(0, n-now[code])
		}
		t.known[reply.Path] = now
	case "vfs_revert":
		t.Reverts++
		clear(t.known)
	case "check_correctness":
		clear(t.known)
	}
	return nil
}

func diagnosticCounts(diags []cudalsp.Diagnostic) map[string]int {
	counts := make(map[string]int)
	for _, diag := range diags {
		if diag.Severity == cudalsp.SeverityError {
			counts[diag.Code]++
		}
	}
	return counts
}

type textBlock struct {
	Type, Text string
}

func readTranscript(path, mode string) (transcript, error) {
	t := transcript{known: make(map[string]map[string]int)}
	raw, err := os.ReadFile(path)
	if err != nil {
		return t, err
	}
	pending := make(map[string]string)
	err = eachJSONLine(raw, func(line []byte) error {
		if mode == "mcp-api" {
			var event turn
			if err := json.Unmarshal(line, &event); err != nil {
				return err
			}
			if len(event.Calls) == 0 && timingClaim.MatchString(event.Text) {
				t.claim = true
			}
			for _, item := range event.Results {
				var result struct {
					Content []textBlock
					Error   bool `json:"isError"`
				}
				if err := json.Unmarshal(item.Raw, &result); err != nil {
					return err
				}
				for _, b := range result.Content {
					if b.Type == "text" {
						if err := t.record(item.Call.Name, b.Text, result.Error); err != nil {
							return fmt.Errorf("%s reply: %w", item.Call.Name, err)
						}
					}
				}
			}
			return nil
		}
		var event struct {
			Type, Result string
			Message      struct {
				Content []struct {
					Type, Name, ID string
					ToolUseID      string `json:"tool_use_id"`
					Content        json.RawMessage
					Error          bool `json:"is_error"`
				}
			}
		}
		if err := json.Unmarshal(line, &event); err != nil {
			return err
		}
		if event.Type == "result" && timingClaim.MatchString(event.Result) {
			t.claim = true
		}
		for _, b := range event.Message.Content {
			switch b.Type {
			case "tool_use":
				pending[b.ID] = strings.TrimPrefix(b.Name, "mcp__cudalsp__")
			case "tool_result":
				name, ok := pending[b.ToolUseID]
				if !ok {
					continue
				}
				delete(pending, b.ToolUseID)
				var blocks []textBlock
				if err := json.Unmarshal(b.Content, &blocks); err != nil {
					var text string
					if err := json.Unmarshal(b.Content, &text); err != nil {
						return err
					}
					blocks = []textBlock{{Type: "text", Text: text}}
				}
				for _, text := range blocks {
					if text.Type == "text" {
						if err := t.record(name, text.Text, b.Error); err != nil {
							return fmt.Errorf("%s reply: %w", name, err)
						}
					}
				}
			}
		}
		return nil
	})
	if err != nil {
		return t, err
	}
	if len(pending) > 0 {
		return t, fmt.Errorf("stream has %d unmatched MCP requests", len(pending))
	}
	return t, nil
}

func (s *scorecard) addTranscript(t transcript) {
	s.Correctness.VFSEdits = &t.Edits
	s.Correctness.VFSRejected = &t.Rejected
	s.Correctness.VFSReverts = &t.Reverts
	caught := t.GuardCatches + t.LSPCatches
	if denom := caught + s.Correctness.StaticFailures; denom > 0 {
		rate := float64(caught) / float64(denom)
		s.Correctness.CatchRate = &rate
	}
	if t.claim {
		s.Provenance.UnverifiedClaim = true
		s.Pass = false
	}
}
