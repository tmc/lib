package diag

import (
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"time"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
	cudalock "github.com/tmc/lib/nvidia/x/cuda/lock"
)

// maxQuarantineRequest bounds the request a child reads.
const maxQuarantineRequest = 1 << 30

// ServeQuarantine makes the running program a [Quarantine] child when the
// parent started it as one, and otherwise returns at once. A program used
// as [QuarantineConfig.Command], including a test binary through TestMain,
// calls it before doing anything else.
//
// As a child it reads the request, refuses without an inherited gpu-lock
// lease, creates its own CUDA context on device 0, prefills the outputs
// with [QuarantineFill], launches, writes the verdict and exits. If the
// launch has not finished at the request's deadline it writes a
// [QuarantineDeadline] verdict and exits without waiting for the kernel.
func ServeQuarantine() {
	request := os.Getenv(quarantineRequestEnv)
	if request == "" {
		return
	}
	path := os.Getenv(quarantineVerdictEnv)
	v := serveQuarantine(request, path)
	if err := writeVerdict(path, v); err != nil {
		fmt.Fprintf(os.Stderr, "quarantine: %v\n", err)
		os.Exit(2)
	}
	os.Exit(0)
}

// serveQuarantine runs the request at path and returns its verdict. On a
// deadline it writes the verdict to verdictPath and exits itself.
func serveQuarantine(path, verdictPath string) *QuarantineVerdict {
	v := &QuarantineVerdict{Version: 1, PID: os.Getpid()}
	req, err := readRequest(path)
	if err != nil {
		v.Verdict = QuarantineFault
		v.Reason = err.Error()
		return v
	}
	v.LaunchID, v.Nonce = req.Spec.Launch.ID, req.Nonce
	spec := req.Spec
	if err := spec.validate(); err != nil {
		v.Verdict = QuarantineFault
		v.Reason = fmt.Sprintf("invalid request: %v", err)
		return v
	}
	if _, err := cudalock.Inherited(os.Getenv); err != nil {
		v.Verdict = QuarantineNoLease
		v.Reason = err.Error()
		return v
	}
	dev, err := openQuarantineDevice()
	if err != nil {
		v.Verdict = QuarantineFault
		v.Reason = fmt.Sprintf("open device: %v", err)
		return v
	}
	before := spec.prefill()
	type result struct {
		after [][]byte
		err   error
	}
	submitted := make(chan struct{})
	done := make(chan result, 1)
	go func() {
		after, err := spec.Launch.launch(dev, before, func(*ReproLaunch) error {
			close(submitted)
			return nil
		})
		done <- result{after, err}
	}()
	var r result
	select {
	case r = <-done:
	case <-submitted:
		timer := time.NewTimer(spec.Deadline)
		select {
		case r = <-done:
			timer.Stop()
		case <-timer.C:
			v.Verdict = QuarantineDeadline
			v.Reason = fmt.Sprintf("launch did not finish within %v", spec.Deadline)
			if err := writeVerdict(verdictPath, v); err != nil {
				fmt.Fprintf(os.Stderr, "quarantine: %v\n", err)
				os.Exit(2)
			}
			// Exit without cleanup: the kernel is still resident and
			// every driver call on this context would wait for it.
			os.Exit(0)
		}
	}
	if r.err != nil {
		v.Verdict = QuarantineFault
		v.Reason = fmt.Sprintf("launch: %v", r.err)
		return v
	}
	spec.classify(before, r.after, v)
	return v
}

func readRequest(path string) (*quarantineRequest, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, fmt.Errorf("read request: %w", err)
	}
	defer f.Close()
	b, err := io.ReadAll(io.LimitReader(f, maxQuarantineRequest+1))
	if err != nil {
		return nil, fmt.Errorf("read request: %w", err)
	}
	if len(b) > maxQuarantineRequest {
		return nil, errors.New("read request: exceeds limit")
	}
	var req quarantineRequest
	if err := json.Unmarshal(b, &req); err != nil {
		return nil, fmt.Errorf("decode request: %w", err)
	}
	if req.Version != 1 || req.Nonce == "" || req.Spec.Launch == nil {
		return nil, errors.New("decode request: bad version, nonce or launch")
	}
	return &req, nil
}

func openQuarantineDevice() (*cuda.Device, error) {
	if err := driver.Load(""); err != nil {
		return nil, fmt.Errorf("load CUDA driver: %w", err)
	}
	if err := driver.Init(0); err != nil {
		return nil, fmt.Errorf("cuInit: %w", err)
	}
	return cuda.NewDevice(0)
}

// writeVerdict writes v to path atomically, so the parent never reads a
// partial verdict.
func writeVerdict(path string, v *QuarantineVerdict) error {
	if path == "" {
		return errors.New("no verdict path")
	}
	b, err := json.Marshal(v)
	if err != nil {
		return err
	}
	tmp, err := os.CreateTemp(filepath.Dir(path), ".verdict-")
	if err != nil {
		return err
	}
	if _, err := tmp.Write(b); err != nil {
		tmp.Close()
		os.Remove(tmp.Name())
		return err
	}
	if err := tmp.Close(); err != nil {
		os.Remove(tmp.Name())
		return err
	}
	return os.Rename(tmp.Name(), path)
}
