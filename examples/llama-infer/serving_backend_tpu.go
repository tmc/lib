//go:build linux && tpu

package main

import (
	"errors"
	"time"
)

// errTPUServing reports that the TPU build cannot serve: it has no serving
// backend, scheduler or batch window.
var errTPUServing = errors.New("tpu: serving and mesh modes are unsupported")

// servingBatchWindow refuses: there is no TPU serving backend to gather
// requests for.
func servingBatchWindow() (time.Duration, error) { return 0, errTPUServing }
