// SPDX-License-Identifier: Apache-2.0

// Package fallback provides resilient cloud-to-edge failover for
// OpenAI-compatible chat completion APIs.
//
// When a primary cloud endpoint returns HTTP 503 (or another configured
// transient 5xx status or transport error), [Proxy] fails over transparently
// to a local Apple Silicon MLX backend—either an HTTP mlx-lm-serve server
// ([HTTPBackend]) or a subprocess running mlx-lm-generate ([CLIBackend])—and
// rewrites the request model to the configured local edge model.
//
// A deterministic three-state circuit [Breaker] (closed, open, half-open)
// routes traffic directly to the edge during cloud outages while honoring
// Retry-After headers. When the cooldown elapses, the breaker admits exactly
// one half-open probe to the cloud and routes concurrent requests directly to
// the edge to prevent probe stampedes.
//
// Client errors (4xx) always pass through unchanged from the cloud without
// tripping the breaker or invoking the edge backend. Once a cloud 2xx
// response starts streaming, a mid-stream disconnect stops the stream rather
// than splicing edge output into the partial response.
//
// Every chat completion response carries X-Served-By ("cloud" or "edge-mlx")
// and, on failover or outage, X-Fallback-Reason.
//
// Basic usage:
//
//	edge, err := fallback.NewHTTPBackend("http://127.0.0.1:8080", "mlx-community/Qwen2.5-3B-Instruct-4bit", nil)
//	if err != nil {
//		return err
//	}
//	breaker, err := fallback.NewBreaker(fallback.BreakerConfig{
//		FailureThreshold: 3,
//		OpenCooldown:     30 * time.Second,
//	})
//	if err != nil {
//		return err
//	}
//	proxy, err := fallback.NewProxy(fallback.ProxyConfig{
//		CloudEndpoint: "https://api.openai.com",
//		Edge:          edge,
//		Breaker:       breaker,
//	})
//	if err != nil {
//		return err
//	}
//	return http.ListenAndServe(":8090", proxy)
package fallback
