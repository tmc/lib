package spantrace

import (
	"fmt"
	"net/url"
	"os"
	"strconv"
	"strings"
	"time"
)

// Env sets c's fields from the OpenTelemetry environment variables that
// are set, as the OTLP exporter specification defines them:
//
//	OTEL_SERVICE_NAME                    Service
//	OTEL_EXPORTER_OTLP_TRACES_ENDPOINT   Endpoint, used as is
//	OTEL_EXPORTER_OTLP_ENDPOINT          Endpoint, with /v1/traces appended
//	OTEL_EXPORTER_OTLP_[TRACES_]HEADERS  Headers, as key=value,...
//	OTEL_EXPORTER_OTLP_[TRACES_]PROTOCOL JSON: http/json or http/protobuf
//	OTEL_EXPORTER_OTLP_[TRACES_]TIMEOUT  Timeout, in milliseconds
//
// A TRACES_ variable takes precedence over its general form; for
// headers, key by key. Env leaves fields alone whose variables are unset
// or empty, and returns an error for a value it cannot use, such as the
// grpc protocol.
func (c *Config) Env() error {
	if v := os.Getenv("OTEL_SERVICE_NAME"); v != "" {
		c.Service = v
	}
	if v := os.Getenv("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT"); v != "" {
		c.Endpoint = v
	} else if v := os.Getenv("OTEL_EXPORTER_OTLP_ENDPOINT"); v != "" {
		c.Endpoint = strings.TrimSuffix(v, "/") + "/v1/traces"
	}
	for _, name := range []string{"OTEL_EXPORTER_OTLP_HEADERS", "OTEL_EXPORTER_OTLP_TRACES_HEADERS"} {
		v := os.Getenv(name)
		if v == "" {
			continue
		}
		h, err := parseHeaders(v)
		if err != nil {
			return fmt.Errorf("spantrace: %s: %w", name, err)
		}
		if c.Headers == nil {
			c.Headers = make(map[string]string)
		}
		for k, v := range h {
			c.Headers[k] = v
		}
	}
	if name, v := lookup("PROTOCOL"); v != "" {
		switch v {
		case "http/protobuf":
			c.JSON = false
		case "http/json":
			c.JSON = true
		default:
			return fmt.Errorf("spantrace: %s: unsupported protocol %q", name, v)
		}
	}
	if name, v := lookup("TIMEOUT"); v != "" {
		ms, err := strconv.ParseUint(v, 10, 32)
		if err != nil {
			return fmt.Errorf("spantrace: %s: invalid milliseconds %q", name, v)
		}
		c.Timeout = time.Duration(ms) * time.Millisecond
	}
	return nil
}

// lookup returns the traces-specific variable for suffix if set, and
// otherwise the general one.
func lookup(suffix string) (name, value string) {
	name = "OTEL_EXPORTER_OTLP_TRACES_" + suffix
	if v := os.Getenv(name); v != "" {
		return name, v
	}
	name = "OTEL_EXPORTER_OTLP_" + suffix
	return name, os.Getenv(name)
}

// parseHeaders parses a comma-separated list of key=value pairs whose
// values are percent-encoded.
func parseHeaders(s string) (map[string]string, error) {
	h := make(map[string]string)
	for i, kv := range strings.Split(s, ",") {
		if strings.TrimSpace(kv) == "" {
			continue
		}
		k, v, ok := strings.Cut(kv, "=")
		k = strings.TrimSpace(k)
		if !ok || k == "" {
			// Not quoted: a header value may be a secret.
			return nil, fmt.Errorf("entry %d is not key=value", i+1)
		}
		v, err := url.PathUnescape(strings.TrimSpace(v))
		if err != nil {
			return nil, fmt.Errorf("header %s: %w", k, err)
		}
		h[k] = v
	}
	return h, nil
}
