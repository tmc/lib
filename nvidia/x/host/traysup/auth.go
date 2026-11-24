package traysup

import (
	"crypto/rand"
	"crypto/subtle"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"mime"
	"net"
	"net/http"
	"net/netip"
	"os"
	"path/filepath"
	"strconv"
	"strings"
)

const (
	// DefaultListenAddr is the default loopback-only control API bind address.
	DefaultListenAddr = "127.0.0.1:8080"

	// DefaultMaxRequestBodyBytes caps HTTP request bodies on mutating endpoints.
	DefaultMaxRequestBodyBytes int64 = 1 << 20 // 1 MiB
)

// GenerateToken returns a cryptographically random 32-byte lowercase hex token
// (64 hex characters).
func GenerateToken() (string, error) {
	var b [32]byte
	if _, err := rand.Read(b[:]); err != nil {
		return "", fmt.Errorf("generate token: %w", err)
	}
	return hex.EncodeToString(b[:]), nil
}

// WriteTokenFile atomically writes token to path with 0600 permissions.
func WriteTokenFile(path, token string) error {
	if strings.TrimSpace(path) == "" {
		return errors.New("write token file: empty path")
	}
	if strings.TrimSpace(token) == "" {
		return errors.New("write token file: empty token")
	}
	dir := filepath.Dir(path)
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return fmt.Errorf("write token file: mkdir %s: %w", dir, err)
	}
	tmp, err := os.CreateTemp(dir, ".traysup-token-*")
	if err != nil {
		return fmt.Errorf("write token file: create temp: %w", err)
	}
	tmpPath := tmp.Name()
	cleanup := true
	defer func() {
		if cleanup {
			_ = os.Remove(tmpPath)
		}
	}()
	if err := tmp.Chmod(0o600); err != nil {
		_ = tmp.Close()
		return fmt.Errorf("write token file: chmod: %w", err)
	}
	if _, err := tmp.WriteString(token + "\n"); err != nil {
		_ = tmp.Close()
		return fmt.Errorf("write token file: write: %w", err)
	}
	if err := tmp.Sync(); err != nil {
		_ = tmp.Close()
		return fmt.Errorf("write token file: sync: %w", err)
	}
	if err := tmp.Close(); err != nil {
		return fmt.Errorf("write token file: close: %w", err)
	}
	if err := os.Rename(tmpPath, path); err != nil {
		return fmt.Errorf("write token file: rename: %w", err)
	}
	cleanup = false
	return nil
}

// ValidateListenAddr verifies that addr binds to a loopback interface unless
// allowNonLoopback is explicitly true.
func ValidateListenAddr(addr string, allowNonLoopback bool) error {
	host, portStr, err := net.SplitHostPort(strings.TrimSpace(addr))
	if err != nil {
		return fmt.Errorf("invalid listen addr %q: %w", addr, err)
	}
	if port, err := strconv.Atoi(portStr); err != nil || port < 0 || port > 65535 {
		return fmt.Errorf("invalid listen port %q", portStr)
	}
	if allowNonLoopback {
		return nil
	}
	if isLoopbackBindHost(host) {
		return nil
	}
	return fmt.Errorf("refusing non-loopback listen addr %q without explicit opt-in", addr)
}

func isLoopbackBindHost(host string) bool {
	if strings.EqualFold(host, "localhost") {
		return true
	}
	ip, err := netip.ParseAddr(host)
	return err == nil && ip.IsLoopback()
}

// IsLoopbackHost reports whether an HTTP Host header is an exact loopback host:
// 127.0.0.1, 127.0.0.1:<port>, localhost, localhost:<port>, [::1], or [::1]:<port>.
func IsLoopbackHost(hostHeader string) bool {
	h := strings.TrimSpace(hostHeader)
	if h == "" {
		return false
	}
	// Bare IPv6 bracketed loopback without port.
	if h == "[::1]" {
		return true
	}
	// Bare IPv4 or localhost without port.
	if h == "127.0.0.1" || strings.EqualFold(h, "localhost") {
		return true
	}
	// Host:port form.
	host, portStr, err := net.SplitHostPort(h)
	if err != nil {
		return false
	}
	port, err := strconv.Atoi(portStr)
	if err != nil || port < 1 || port > 65535 {
		return false
	}
	return host == "127.0.0.1" || host == "::1" || strings.EqualFold(host, "localhost")
}

// Redact replaces any occurrence of token in s with "[REDACTED]".
func Redact(s, token string) string {
	if token == "" || s == "" {
		return s
	}
	return strings.ReplaceAll(s, token, "[REDACTED]")
}

func isMutatingMethod(method string) bool {
	switch method {
	case http.MethodPost, http.MethodPut, http.MethodPatch, http.MethodDelete:
		return true
	default:
		return false
	}
}

func isAllowedFetchSite(v string) bool {
	s := strings.ToLower(strings.TrimSpace(v))
	return s == "" || s == "none" || s == "same-origin"
}

// authMiddleware enforces L3 HTTP hardening and constant-time bearer auth on
// every endpoint, including read-only endpoints.
func (s *Supervisor) authMiddleware(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		// 1. Exact loopback Host header check (DNS rebinding defense).
		if !IsLoopbackHost(r.Host) {
			writeJSONError(w, http.StatusForbidden, "non-loopback Host header rejected", s.token)
			return
		}
		// 2. Reject any request carrying an Origin header.
		if _, hasOrigin := r.Header["Origin"]; hasOrigin {
			writeJSONError(w, http.StatusForbidden, "Origin header rejected", s.token)
			return
		}
		// 3. Reject cross-site Sec-Fetch-Site headers.
		for _, v := range r.Header.Values("Sec-Fetch-Site") {
			if !isAllowedFetchSite(v) {
				writeJSONError(w, http.StatusForbidden, "cross-site Sec-Fetch-Site header rejected", s.token)
				return
			}
		}
		// 4. Constant-time bearer token authentication on every endpoint.
		authz := r.Header.Get("Authorization")
		gotToken, ok := strings.CutPrefix(authz, "Bearer ")
		if !ok || gotToken == "" || subtle.ConstantTimeCompare([]byte(gotToken), []byte(s.token)) != 1 {
			w.Header().Set("WWW-Authenticate", `Bearer realm="traysup"`)
			writeJSONError(w, http.StatusUnauthorized, "missing or invalid bearer token", s.token)
			return
		}
		// 5. Mutating endpoints require Content-Type: application/json and bounded body.
		if isMutatingMethod(r.Method) {
			ct := r.Header.Get("Content-Type")
			mediaType, _, err := mime.ParseMediaType(ct)
			if err != nil || !strings.EqualFold(mediaType, "application/json") {
				writeJSONError(w, http.StatusUnsupportedMediaType, "Content-Type must be application/json", s.token)
				return
			}
			r.Body = http.MaxBytesReader(w, r.Body, s.cfg.MaxRequestBodyBytes)
		}
		next.ServeHTTP(w, r)
	})
}

func writeJSON(w http.ResponseWriter, code int, v any, token string) {
	b, err := json.Marshal(v)
	if err != nil {
		http.Error(w, `{"error":"internal marshal error"}`, http.StatusInternalServerError)
		return
	}
	// Defense in depth: never echo the bearer token in any response body.
	if token != "" {
		b = []byte(Redact(string(b), token))
	}
	w.Header().Set("Content-Type", "application/json")
	w.Header().Set("Cache-Control", "no-store")
	w.WriteHeader(code)
	_, _ = w.Write(b)
	_, _ = w.Write([]byte("\n"))
}

func writeJSONError(w http.ResponseWriter, code int, msg, token string) {
	writeJSON(w, code, map[string]string{"error": Redact(msg, token)}, token)
}
