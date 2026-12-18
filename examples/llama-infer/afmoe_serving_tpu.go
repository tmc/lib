//go:build tpu

package main

import "errors"

func runAFMoE(_, _ string, _, _ int, _ bool, _ string) error {
	return errors.New("afmoe: serving requires a CUDA build")
}
