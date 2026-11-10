package main

import (
	"bytes"
	"crypto/hmac"
	"crypto/rand"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"io/fs"
	"net"
	"os"
	"os/user"
	"path/filepath"
	"regexp"
	"slices"
	"strings"
)

// A detector finds one class of identifier. Group selects the part of the
// match to replace (0 for all of it). Valid, if set, rejects matches that
// only look like the class.
type detector struct {
	class string
	re    *regexp.Regexp
	group int
	valid func(data []byte, start, end int) bool
}

const hexRE = `[0-9A-Fa-f]`

// identifiers are replaced by redact and refused by validate. Order
// matters: a MAC or PCI bus ID is matched before IPv6 looks at it.
var identifiers = []detector{
	{class: "uuid", re: regexp.MustCompile(`\b(?:GPU-|MIG-)?` + hexRE + `{8}-` + hexRE + `{4}-` + hexRE + `{4}-` + hexRE + `{4}-` + hexRE + `{12}\b`)},
	{class: "mac", re: regexp.MustCompile(`\b` + hexRE + `{2}(?:[:-]` + hexRE + `{2}){5}\b`)},
	{class: "pci", re: regexp.MustCompile(`\b` + hexRE + `{4,8}:` + hexRE + `{2}:` + hexRE + `{2}\.[0-7]\b`)},
	{class: "ipv6", re: regexp.MustCompile(`(?:` + hexRE + `{0,4}:){2,7}` + hexRE + `{0,4}`), valid: validIPv6},
	{class: "ipv4", re: regexp.MustCompile(`\b(?:[0-9]{1,3}\.){3}[0-9]{1,3}\b`), valid: validIPv4},
	{class: "path", re: regexp.MustCompile(`/(?:home|Users)/([^/\s"'\\:\[]+)`), group: 1},
	{class: "field", re: regexp.MustCompile(`"(?i:host|hostname|node|nodename|serial|serial_number|board_serial|chassis_serial|user|username|clique_id|cliqueid)"\s*:\s*("(?:[^"\\]|\\.)*"|-?[0-9]+)`), group: 1, valid: notToken},
	{class: "serial", re: regexp.MustCompile(`(?i)\b(?:serial(?:[ _-]?(?:number|no))?|hostname|clique[ _-]?id)\s*[:=]\s*([^\s,;"'\[]+)`), group: 1},
}

// secrets are never replaced: a hit fails redaction so a person looks.
var secrets = []detector{
	{class: "secret", re: regexp.MustCompile(`-----BEGIN [A-Z ]*PRIVATE KEY-----`)},
	{class: "secret", re: regexp.MustCompile(`\bssh-(?:rsa|ed25519|dss) AAAA`)},
	{class: "secret", re: regexp.MustCompile(`\bAKIA[0-9A-Z]{16}\b`)},
	{class: "secret", re: regexp.MustCompile(`(?i)\b(?:api[_-]?key|secret|password|passwd|access[_-]?token|auth[_-]?token|bearer)["']?\s*[:= ]\s*["']?[A-Za-z0-9_\-./+=]{12,}`)},
}

var tokenRE = regexp.MustCompile(`^"?\[[a-z0-9]+-[0-9a-f]{8}\]"?$`)

func notToken(data []byte, start, end int) bool {
	v := data[start:end]
	return !tokenRE.Match(v) && string(v) != `""`
}

func isWordByte(c byte) bool {
	return c == '_' || '0' <= c && c <= '9' || 'a' <= c && c <= 'z' || 'A' <= c && c <= 'Z'
}

// bounded reports whether data[start:end] is not part of a longer token
// made of word bytes or the given separators.
func bounded(data []byte, start, end int, seps string) bool {
	if start > 0 && (isWordByte(data[start-1]) || strings.IndexByte(seps, data[start-1]) >= 0) {
		return false
	}
	if end < len(data) && (isWordByte(data[end]) || strings.IndexByte(seps, data[end]) >= 0) {
		return false
	}
	return true
}

func validIPv6(data []byte, start, end int) bool {
	s := string(data[start:end])
	if !bounded(data, start, end, ":.") {
		return false
	}
	if !strings.Contains(s, "::") && strings.Count(s, ":") != 7 {
		return false // 12:34:56 is a time
	}
	ip := net.ParseIP(s)
	return ip != nil && ip.To4() == nil
}

func validIPv4(data []byte, start, end int) bool {
	return bounded(data, start, end, ".") && net.ParseIP(string(data[start:end])) != nil
}

// A hit is one detection, by file and class; it never holds the value.
type hit struct {
	File  string `json:"file"`
	Class string `json:"class"`
	Count int    `json:"count"`
}

// A redactor replaces identifiers with keyed hashes and scans for what
// must not leave the site.
type redactor struct {
	key   []byte
	site  []string // literal values from this host, longest first
	deny  []string // lowercased
	count map[string]int
}

func (r *redactor) token(class string, v []byte) []byte {
	m := hmac.New(sha256.New, r.key)
	m.Write(v)
	return fmt.Appendf(nil, "[%s-%x]", class, m.Sum(nil)[:4])
}

// replace returns data with every identifier and site value replaced.
func (r *redactor) replace(data []byte) []byte {
	for _, v := range r.site {
		data = replaceLiteral(data, v, func(m []byte) []byte {
			r.count["site"]++
			return r.token("site", []byte(strings.ToLower(string(m))))
		})
	}
	for _, d := range identifiers {
		data = replaceDetector(data, d, func(m []byte) []byte {
			r.count[d.class]++
			if d.class == "field" && m[0] == '"' {
				return fmt.Appendf(nil, "%q", r.token(d.class, m[1:len(m)-1]))
			}
			return r.token(d.class, m)
		})
	}
	return data
}

func replaceDetector(data []byte, d detector, f func([]byte) []byte) []byte {
	var out []byte
	last := 0
	for _, loc := range d.re.FindAllSubmatchIndex(data, -1) {
		start, end := loc[2*d.group], loc[2*d.group+1]
		if start < 0 || d.valid != nil && !d.valid(data, start, end) {
			continue
		}
		out = append(out, data[last:start]...)
		out = append(out, f(data[start:end])...)
		last = end
	}
	if out == nil {
		return data
	}
	return append(out, data[last:]...)
}

// replaceLiteral replaces case-insensitive whole-word occurrences of v.
func replaceLiteral(data []byte, v string, f func([]byte) []byte) []byte {
	re := regexp.MustCompile(`(?i)` + regexp.QuoteMeta(v))
	return replaceDetector(data, detector{re: re, valid: func(data []byte, start, end int) bool {
		// A path ends at a separator; a name must not run into a word.
		return v[0] == '/' || bounded(data, start, end, "")
	}}, f)
}

// scan counts what must not appear in data, by class. Deny terms match as
// case-insensitive substrings. Site values of six or more bytes do too,
// wider than replace's whole-word rule; shorter ones (a user name such as
// "dev") match whole words only, or every "device" would fail the scan.
func (r *redactor) scan(data []byte) map[string]int {
	n := make(map[string]int)
	for _, d := range append(slices.Clip(identifiers), secrets...) {
		for _, loc := range d.re.FindAllSubmatchIndex(data, -1) {
			start, end := loc[2*d.group], loc[2*d.group+1]
			if start >= 0 && (d.valid == nil || d.valid(data, start, end)) {
				n[d.class]++
			}
		}
	}
	lower := bytes.ToLower(data)
	for _, v := range r.site {
		if len(v) >= 6 {
			n["site"] += bytes.Count(lower, []byte(strings.ToLower(v)))
			continue
		}
		replaceLiteral(data, v, func(m []byte) []byte {
			n["site"]++
			return m
		})
	}
	for _, v := range r.deny {
		n["deny"] += bytes.Count(lower, []byte(v))
	}
	for k, v := range n {
		if v == 0 {
			delete(n, k)
		}
	}
	return n
}

// Redaction is redaction.json.
type Redaction struct {
	Verdict    string         `json:"verdict"`
	Files      int            `json:"files"`
	Replaced   map[string]int `json:"replaced"`
	Hits       []hit          `json:"hits"`
	SiteValues int            `json:"site_values"`
	DenyTerms  int            `json:"deny_terms"`
	Key        string         `json:"key"`
}

// scanTree scans every file and file name under dir.
func (r *redactor) scanTree(dir string) ([]hit, int, error) {
	files, err := listFiles(dir)
	if err != nil {
		return nil, 0, err
	}
	var hits []hit
	for _, f := range files {
		name := f
		inName := r.scan([]byte(f))
		if len(inName) > 0 {
			name = "(file name withheld)"
		}
		for class, n := range inName {
			hits = append(hits, hit{File: name, Class: class + " in file name", Count: n})
		}
		data, err := os.ReadFile(filepath.Join(dir, filepath.FromSlash(f)))
		if err != nil {
			return nil, 0, err
		}
		for class, n := range r.scan(data) {
			hits = append(hits, hit{File: name, Class: class, Count: n})
		}
	}
	slices.SortFunc(hits, func(a, b hit) int {
		return strings.Compare(a.File+"\x00"+a.Class, b.File+"\x00"+b.Class)
	})
	return hits, len(files), nil
}

type redactConfig struct {
	results string
	bundle  string
	deny    string
	key     string
}

// redact rewrites the results in place and writes redaction.json.
func redact(c redactConfig) (*Redaction, error) {
	r := &redactor{count: make(map[string]int)}
	rep := &Redaction{Key: "ephemeral"}
	if c.key != "" {
		rep.Key = "file"
	}
	var err error
	if r.key, err = loadKey(c.key); err != nil {
		return nil, err
	}
	r.site = siteValues(c.results, c.bundle)
	if c.deny != "" {
		data, err := os.ReadFile(c.deny)
		if err != nil {
			return nil, fmt.Errorf("read deny list: %w", err)
		}
		for _, line := range strings.Split(string(data), "\n") {
			if line = strings.TrimSpace(line); line != "" && !strings.HasPrefix(line, "#") {
				r.deny = append(r.deny, strings.ToLower(line))
			}
		}
	}
	os.Remove(filepath.Join(c.results, "redaction.json"))
	err = filepath.WalkDir(c.results, func(p string, d fs.DirEntry, err error) error {
		if err != nil || !d.Type().IsRegular() {
			return err
		}
		data, err := os.ReadFile(p)
		if err != nil {
			return err
		}
		if out := r.replace(data); !bytes.Equal(out, data) {
			return os.WriteFile(p, out, 0o644)
		}
		return nil
	})
	if err != nil {
		return nil, fmt.Errorf("redact: %w", err)
	}
	rep.Replaced = r.count
	rep.SiteValues, rep.DenyTerms = len(r.site), len(r.deny)
	if rep.Hits, rep.Files, err = r.scanTree(c.results); err != nil {
		return nil, fmt.Errorf("scan: %w", err)
	}
	rep.Verdict = "pass"
	if len(rep.Hits) > 0 {
		rep.Verdict = "fail"
	}
	if rep.Hits == nil {
		rep.Hits = []hit{}
	}
	if err := writeJSON(filepath.Join(c.results, "redaction.json"), rep); err != nil {
		return nil, err
	}
	return rep, nil
}

func loadKey(file string) ([]byte, error) {
	if file != "" {
		data, err := os.ReadFile(file)
		if err == nil {
			key, err := hex.DecodeString(strings.TrimSpace(string(data)))
			if err != nil || len(key) < 16 {
				return nil, fmt.Errorf("key file: want at least 16 hex bytes")
			}
			return key, nil
		}
		if !errors.Is(err, fs.ErrNotExist) {
			return nil, fmt.Errorf("read key: %w", err)
		}
	}
	key := make([]byte, 32)
	rand.Read(key)
	if file != "" {
		if err := os.WriteFile(file, []byte(hex.EncodeToString(key)+"\n"), 0o600); err != nil {
			return nil, fmt.Errorf("write key: %w", err)
		}
	}
	return key, nil
}

// siteValues returns the literal values of this host that must not leave
// it: host name, user, home, the results and bundle paths, and the run-time
// weights directory and launcher template.
func siteValues(results, bundle string) []string {
	var vs []string
	if h, err := os.Hostname(); err == nil {
		short, _, _ := strings.Cut(h, ".")
		vs = append(vs, h, short)
	}
	if u, err := user.Current(); err == nil {
		vs = append(vs, u.Username, u.HomeDir)
	}
	for _, k := range []string{"USER", "LOGNAME", "HOME", "RUNBOOK_WEIGHTS", "RUNBOOK_LAUNCHER"} {
		vs = append(vs, os.Getenv(k))
	}
	for _, p := range []string{results, bundle} {
		if p == "" {
			continue
		}
		if abs, err := filepath.Abs(p); err == nil {
			vs = append(vs, abs)
		}
		if real, err := filepath.EvalSymlinks(p); err == nil {
			if abs, err := filepath.Abs(real); err == nil {
				vs = append(vs, abs)
			}
		}
	}
	var out []string
	for _, v := range vs {
		v = strings.TrimRight(strings.TrimSpace(v), "/")
		if len(v) >= 3 && !slices.Contains(out, v) {
			out = append(out, v)
		}
	}
	slices.SortFunc(out, func(a, b string) int { return len(b) - len(a) })
	return out
}
