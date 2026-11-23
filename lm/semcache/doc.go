// SPDX-License-Identifier: Apache-2.0

// Package semcache implements cosine-similarity semantic prompt caching and an
// OpenAI-compatible HTTP caching gateway.
//
// Requests are scoped by model and system-prompt hash so entries never
// cross-hit across different models or system instructions. A cache lookup hits
// strictly when the cosine similarity between query and cached embeddings
// exceeds the configured threshold (default 0.98, i.e. >98% similarity).
//
// [Gateway] wraps an upstream OpenAI-compatible [net/http.Handler],
// intercepting POST /v1/chat/completions. Cache hits are served without calling
// the upstream handler and replay as OpenAI Server-Sent Events when the caller
// requests stream=true. Embedder failures fail open to the upstream handler so
// an embedding outage never breaks inference.
//
// Basic usage:
//
//	cache, err := semcache.NewCache(semcache.Config{MaxEntries: 1024})
//	if err != nil {
//		log.Fatal(err)
//	}
//	embedder, err := semcache.NewHTTPEmbedder(semcache.HTTPEmbedderConfig{
//		Endpoint: "http://localhost:8081",
//		Model:    "text-embedding-3-small",
//	})
//	if err != nil {
//		log.Fatal(err)
//	}
//	gw, err := semcache.NewGateway(upstream, embedder, cache, semcache.GatewayOptions{})
//	if err != nil {
//		log.Fatal(err)
//	}
//	http.Handle("/", gw)
package semcache
