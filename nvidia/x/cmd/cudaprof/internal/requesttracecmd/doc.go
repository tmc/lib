// Command requesttrace maps the request traces an inference engine recorded
// onto one request schema, so that llama-infer, vLLM and SGLang can be
// compared request by request.
//
// Usage:
//
//	requesttrace -engine NAME [-o OUT.jsonl] TRACE...
//
// NAME is llama-infer, vllm or sglang. Each TRACE is OTLP/JSON, as an
// OpenTelemetry Collector file exporter writes it, or cudaotlp JSONL; see
// cudaotlp.MapRequestSpans for what each engine's trace must hold.
//
// Requesttrace prints how many requests carry each mapped field and, for
// the requests at or above the TTFT p99, the mean queue, prefill and
// remaining TTFT over the tail requests that have each. A field an engine
// does not expose is reported absent, never as zero.
//
// With -o it writes the mapped "serve.request" spans as cudaotlp JSONL,
// each with an engine attribute, for a separate sender to forward.
// Requesttrace itself sends nothing over the network.
package requesttracecmd
