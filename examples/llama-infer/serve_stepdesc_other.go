//go:build !linux || tpu

package main

import (
	"context"
	"errors"
)

func runReplayDescriptors(context.Context, Config, string) error {
	return errors.New("replay descriptors: needs the linux CUDA serving step")
}
