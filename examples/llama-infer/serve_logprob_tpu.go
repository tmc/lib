//go:build tpu

package main

// A serveLogprobSink is empty: the TPU build records no logprobs.
type serveLogprobSink struct{}

// initServeLogprobs does nothing: the TPU build records no logprobs.
func initServeLogprobs(string) (*serveLogprobSink, error) { return nil, nil }
