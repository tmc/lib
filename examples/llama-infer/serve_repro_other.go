//go:build !linux || tpu

package main

import (
	"context"
	"errors"
	"time"
)

func runReplayReproducer(context.Context, Config, string, int, time.Duration) error {
	return errors.New("replay reproducer: needs the linux CUDA serving step")
}
