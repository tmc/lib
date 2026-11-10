// Package otlptest provides a fake OTLP/HTTP collector for testing
// exporters, in the manner of net/http/httptest.
//
// A [Sink] records every request it receives, in arrival order, and
// answers each with the next [Response] of a script, or with its default
// once the script is used up. A Response can fail with any status,
// report partial success, return a malformed body, write its body
// slowly, or hold the request open until the client cancels it or the
// test releases it. These are the cases that decide whether an exporter
// retries, keeps, or drops a batch.
//
// For example, a sink that is down for two requests and then accepts:
//
//	s := otlptest.NewSink(otlptest.Fail(503), otlptest.Fail(503))
//	defer s.Close()
//	// export to s.URL + "/v1/metrics"
//	reqs := s.Requests() // three requests; the third got 200
//
// [NewTLSSink] serves the same over HTTPS, for exporters that require it.
//
// Sink decodes nothing it cannot check: [Request.JSON] decodes an
// OTLP/JSON body for the test to inspect, and protobuf bodies are kept
// as bytes.
package otlptest
