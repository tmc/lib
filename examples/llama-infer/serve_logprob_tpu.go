//go:build tpu

package main

// initServeLogprobs does nothing: the TPU build records no logprobs.
func initServeLogprobs(string) error { return nil }
