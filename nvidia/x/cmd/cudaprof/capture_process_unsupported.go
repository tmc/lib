//go:build windows || (!linux && !darwin) || (!amd64 && !arm64)

package main

import (
	"errors"
	"os/exec"
	"syscall"
)

var errCaptureProcessUnsupported = errors.New("capture process ownership requires Linux or Darwin amd64/arm64")

func configureCaptureProcess(*exec.Cmd, string) error    { return errCaptureProcessUnsupported }
func captureReapingPolicy() error                        { return errCaptureProcessUnsupported }
func captureChildReady(int) (bool, error)                { return false, errCaptureProcessUnsupported }
func signalCaptureChild(*exec.Cmd, syscall.Signal) error { return errCaptureProcessUnsupported }

func captureOwnsGroup(*exec.Cmd) bool { return false }
