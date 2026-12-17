//go:build linux && tpu

package main

import (
	"errors"
	"time"
)

// errTPUServing reports that the TPU build cannot serve: it has no serving
// backend, scheduler or batch window.
var errTPUServing = errors.New("tpu: serving and mesh modes are unsupported")

func checkTPUMode(cfg Config) error {
	if cfg.ServeMode || cfg.HTTPAddr != "" || cfg.PeerAddr != "" {
		return errTPUServing
	}
	return nil
}

// Reading trace defaults builds settings without starting a server.
// TPU has no batch window and rejects requests to serve.
func servingBatchWindow(cfg Config) (time.Duration, error) {
	return 0, checkTPUMode(cfg)
}
