//go:build !linux && !tpu

package main

import (
	"errors"

	"github.com/tmc/lib/examples/internal/continuousbatch"
	"github.com/tmc/lib/examples/internal/servesettings"
)

func newServePDRouterFor(*ModelEngine, Config, int, *servesettings.Manager, continuousbatch.Config) (*servePDRouter, servingBackend, error) {
	return nil, nil, errors.New("serve.pd_roles requires CUDA serving on linux")
}
