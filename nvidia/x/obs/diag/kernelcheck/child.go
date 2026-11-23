package kernelcheck

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"strings"
)

// childEnv marks a process that kernelcheck started to run one device
// operation in isolation.
const childEnv = "KERNELCHECK_CHILD"

// RunChild serves a kernelcheck child request and exits when the process was
// started as a kernelcheck child; otherwise it returns at once. A command
// that builds or verifies receipts calls it before anything else, as must
// the TestMain of a test binary that does.
//
// kernelcheck runs each probe of [CheckProbes] in its own child process,
// because a kernel that faults leaves its CUDA context unusable: the fault is
// that probe's result, not an error for the rest. Each run of [MeasureRuns]
// is a child too, so runs share no process or device context.
func RunChild() {
	if os.Getenv(childEnv) != "1" {
		return
	}
	os.Exit(serveChild(context.Background(), os.Stdin, os.Stdout))
}

// childRequest is one operation for a child process.
type childRequest struct {
	Op     string       `json:"op"`
	Probe  *probeInput  `json:"probe,omitempty"`
	Timing *timingInput `json:"timing,omitempty"`
}

// childResponse is a child's reply. Err is a setup error, such as a missing
// gpu-lock lease; a kernel that fails or faults is a result, not an Err.
type childResponse struct {
	Probe  *probeOutput        `json:"probe,omitempty"`
	Timing *PairedTimingResult `json:"timing,omitempty"`
	Err    string              `json:"err,omitempty"`
}

func serveChild(ctx context.Context, in io.Reader, out io.Writer) int {
	var req childRequest
	resp := childResponse{}
	if err := json.NewDecoder(in).Decode(&req); err != nil {
		resp.Err = fmt.Sprintf("decode request: %v", err)
	} else {
		switch req.Op {
		case "probe":
			if req.Probe == nil {
				resp.Err = "probe request without input"
				break
			}
			p, err := runProbe(ctx, *req.Probe)
			if err != nil {
				resp.Err = err.Error()
			}
			resp.Probe = p
		case "timing":
			if req.Timing == nil {
				resp.Err = "timing request without input"
				break
			}
			t, err := runTiming(ctx, *req.Timing)
			if err != nil {
				resp.Err = err.Error()
			}
			resp.Timing = t
		default:
			resp.Err = fmt.Sprintf("unknown op %q", req.Op)
		}
	}
	if err := json.NewEncoder(out).Encode(resp); err != nil {
		return 1
	}
	return 0
}

// callChild runs req in a child copy of this executable and returns its
// response. The child inherits the environment, so it holds the parent's
// gpu-lock lease.
func callChild(ctx context.Context, req childRequest) (*childResponse, error) {
	if os.Getenv(childEnv) == "1" {
		// This process is itself a child, so it did not stop in RunChild:
		// spawning again would recurse.
		return nil, fmt.Errorf("kernelcheck child process reached %s again: the executable must call kernelcheck.RunChild at startup", req.Op)
	}
	exe, err := os.Executable()
	if err != nil {
		return nil, fmt.Errorf("locate executable for child: %w", err)
	}
	body, err := json.Marshal(req)
	if err != nil {
		return nil, fmt.Errorf("encode child request: %w", err)
	}
	cmd := exec.CommandContext(ctx, exe, os.Args[1:]...)
	cmd.Env = append(os.Environ(), childEnv+"=1")
	cmd.Stdin = bytes.NewReader(body)
	var stdout, stderr bytes.Buffer
	cmd.Stdout, cmd.Stderr = &stdout, &stderr
	runErr := cmd.Run()
	var resp childResponse
	if err := json.Unmarshal(stdout.Bytes(), &resp); err != nil {
		return nil, fmt.Errorf("child %s: %w (run: %v; stderr: %s)", req.Op, err, runErr, tail(stderr.String(), 400))
	}
	if resp.Err != "" {
		return nil, errors.New(resp.Err)
	}
	return &resp, nil
}

func tail(s string, n int) string {
	s = strings.TrimSpace(s)
	if len(s) > n {
		return "…" + s[len(s)-n:]
	}
	return s
}
