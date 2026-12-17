package diag

import (
	"crypto/sha256"
	"encoding/hex"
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
// lease, creates its own CUDA context on device 0, allocates every buffer
// with guard bands, launches, writes every byte back for the parent to
// judge, and exits. It never sees the reference. If the launch has not
// finished at the request's deadline it reports a deadline and exits
// without waiting for the kernel. If the parent dies first, the child
// kills itself.
func ServeQuarantine() {
	request := os.Getenv(quarantineRequestEnv)
	if request == "" {
		return
	}
	watchParent()
	report, output := os.Getenv(quarantineReportEnv), os.Getenv(quarantineOutputEnv)
	rep := serveRequest(request, report, output)
	if err := writeReport(report, rep); err != nil {
		fmt.Fprintf(os.Stderr, "quarantine: %v\n", err)
		os.Exit(2)
	}
	os.Exit(0)
}

// serveRequest is serveQuarantine, except in tests that stand in for a GPU.
var serveRequest = serveQuarantine

// serveQuarantine runs the request at path and returns its report. On
// completion it has written the output file; on a deadline it writes the
// report itself and exits.
func serveQuarantine(path, reportPath, outputPath string) *quarantineReport {
	rep := &quarantineReport{Version: 1, PID: os.Getpid()}
	req, err := readRequest(path)
	if err != nil {
		rep.Status, rep.Reason = childFault, err.Error()
		return rep
	}
	l := req.Launch
	rep.LaunchID, rep.Nonce = l.ID, req.Nonce
	if err := l.Validate(); err != nil {
		rep.Status, rep.Reason = childFault, fmt.Sprintf("invalid request: %v", err)
		return rep
	}
	if req.Deadline <= 0 {
		rep.Status, rep.Reason = childFault, "invalid request: no deadline"
		return rep
	}
	if !cudalock.Disabled(os.Getenv) {
		if _, err := cudalock.Inherited(os.Getenv); err != nil {
			rep.Status, rep.Reason = childNoLease, err.Error()
			return rep
		}
	}
	dev, err := openQuarantineDevice()
	if err != nil {
		rep.Status, rep.Reason = childFault, fmt.Sprintf("open device: %v", err)
		return rep
	}
	data := make([][]byte, len(l.Allocations))
	for i, b := range l.Allocations {
		data[i] = guarded([][]byte{b.Data}, req.Guard)[0]
	}
	type result struct {
		after [][]byte
		err   error
	}
	submitted := make(chan struct{})
	done := make(chan result, 1)
	go func() {
		after, err := l.launch(dev, data, len(req.Guard), func(*ReproLaunch) error {
			close(submitted)
			return nil
		})
		done <- result{after, err}
	}()
	var r result
	select {
	case r = <-done:
	case <-submitted:
		timer := time.NewTimer(req.Deadline)
		select {
		case r = <-done:
			timer.Stop()
		case <-timer.C:
			rep.Status, rep.Reason = childDeadline, fmt.Sprintf("launch did not finish within %v", req.Deadline)
			if err := writeReport(reportPath, rep); err != nil {
				fmt.Fprintf(os.Stderr, "quarantine: %v\n", err)
				os.Exit(2)
			}
			// Exit without cleanup: the kernel is still resident and
			// every driver call on this context would wait for it.
			os.Exit(0)
		}
	}
	if r.err != nil {
		rep.Status, rep.Reason = childFault, fmt.Sprintf("launch: %v", r.err)
		return rep
	}
	h := sha256.New()
	for _, b := range r.after {
		h.Write(b)
		rep.OutputBytes += len(b)
	}
	rep.OutputSHA256 = hex.EncodeToString(h.Sum(nil))
	if err := writeOutput(outputPath, r.after); err != nil {
		rep.Status, rep.Reason = childFault, fmt.Sprintf("write output: %v", err)
		rep.OutputBytes, rep.OutputSHA256 = 0, ""
		return rep
	}
	rep.Status = childCompleted
	return rep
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
	if req.Version != 1 || req.Nonce == "" || req.Launch == nil {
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

// writeReport writes rep to path atomically, so the parent never reads a
// partial report.
func writeReport(path string, rep *quarantineReport) error {
	b, err := json.Marshal(rep)
	if err != nil {
		return err
	}
	return writeAtomic(path, func(w io.Writer) error { _, err := w.Write(b); return err })
}

func writeOutput(path string, after [][]byte) error {
	return writeAtomic(path, func(w io.Writer) error {
		for _, b := range after {
			if _, err := w.Write(b); err != nil {
				return err
			}
		}
		return nil
	})
}

func writeAtomic(path string, write func(io.Writer) error) error {
	if path == "" {
		return errors.New("no path")
	}
	tmp, err := os.CreateTemp(filepath.Dir(path), ".quarantine-")
	if err != nil {
		return err
	}
	if err := write(tmp); err != nil {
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
