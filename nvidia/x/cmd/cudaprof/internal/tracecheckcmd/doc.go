// Command tracecheck checks the claims a report makes about a trace
// against the span file it cites.
//
// Usage:
//
//	tracecheck -claims claims.json spans.jsonl
//
// The span file holds newline-delimited spans or OTLP/JSON documents, as
// cudaotlp writes them. The claims file is a JSON array of claims, as
// described by package [github.com/tmc/lib/nvidia/x/tracecheck]; each
// states a span count, attributes every selected span carries, or that
// every selected span has timings.
//
// Tracecheck prints one line for each way a claim does not hold and exits
// 1, or prints a summary and exits 0 if every claim holds. It exits 2 if
// it cannot read either file.
package tracecheckcmd
