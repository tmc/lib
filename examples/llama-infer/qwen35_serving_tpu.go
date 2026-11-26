//go:build tpu

package main

import "errors"

func runQwen35(_, _ string, _, _ int, _ bool) error {
	return errors.New("qwen35: serving requires a CUDA build")
}

func runAFMoE(_, _ string, _, _ int, _ bool, _ string) error {
	return errors.New("afmoe: serving requires a CUDA build")
}
