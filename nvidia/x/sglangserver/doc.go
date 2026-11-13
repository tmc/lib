// Package sglangserver serves a token-ID [Engine] through a subset of
// SGLang's worker interfaces, so that an engine built on this module can
// stand where an SGLang worker does, for example behind a router or NVIDIA
// Dynamo's SGLang sidecar.
//
// [Server.GRPC] serves the native gRPC service sglang.runtime.v1.SglangService
// with the methods HealthCheck, GetServerInfo, GetModelInfo, ListModels,
// Generate, Abort, FlushCache, StartProfile and StopProfile. Other methods
// fail with status UNIMPLEMENTED. gRPC runs on net/http, and the few messages
// are encoded by hand, so the package depends only on the standard library.
//
// [Server.HTTP] serves SGLang's HTTP API: /generate, /flush_cache, /health,
// /health_generate, /model_info, /server_info, /v1/models, /start_profile,
// /stop_profile, and /metrics with SGLang's metric names.
//
// With [Config.Tracer] set, each generation request is a span, joined to
// the trace in the request's traceparent header, and the engine's context
// holds it so the engine can record its phases.
//
// The frontend owns the tokenizer. Text prompts, stop strings, log
// probabilities, guided decoding, multimodal input, LoRA adapters, sessions,
// and prefill/decode disaggregation are refused with an error naming the
// feature.
//
// testdata/sglang.proto is SGLang's definition of the service, and the
// encoded messages beside it were made from it by protoc, not by this package.
// The server follows SGLang's conventions where the proto leaves them open:
// meta_info values are JSON (finish_reason is an object such as
// {"type":"stop","matched":2}); a streamed Generate sends only the new tokens
// in each response; and an aborted Generate ends with status CANCELLED.
package sglangserver
