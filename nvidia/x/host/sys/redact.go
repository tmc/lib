package sys

import (
	"bytes"
	"crypto/hmac"
	"crypto/rand"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"io/fs"
	"maps"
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

// identifiers are replaced by Replace and counted by Scan. Order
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

// secrets are never replaced: Scan counts them so that a person looks.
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

// A Hit is one detection, by file and class; it never holds the value.
type Hit struct {
	File  string `json:"file"`
	Class string `json:"class"`
	Count int    `json:"count"`
}

// A Redactor replaces identifiers with keyed hashes and scans for what
// must not leave the site. A Redactor is not safe for concurrent use.
type Redactor struct {
	key   []byte
	site  []string // literal values from this host, longest first
	deny  []string // lowercased
	count map[string]int
}

// New returns a Redactor whose tokens are keyed by key. Site values are
// literal strings from this host, such as its name and the paths of its
// files, that must not leave it; values shorter than three bytes are
// ignored. Deny terms are never replaced: Scan reports them, matching
// case-insensitively. A Redactor used only to Scan needs no key.
func NewRedactor(key []byte, site, deny []string) *Redactor {
	r := &Redactor{key: key, count: make(map[string]int)}
	for _, v := range site {
		v = strings.TrimRight(strings.TrimSpace(v), "/")
		if len(v) >= 3 && !slices.Contains(r.site, v) {
			r.site = append(r.site, v)
		}
	}
	slices.SortStableFunc(r.site, func(a, b string) int { return len(b) - len(a) })
	for _, v := range deny {
		if v = strings.TrimSpace(v); v != "" {
			r.deny = append(r.deny, strings.ToLower(v))
		}
	}
	return r
}

func (r *Redactor) token(class string, v []byte) []byte {
	m := hmac.New(sha256.New, r.key)
	m.Write(v)
	return fmt.Appendf(nil, "[%s-%x]", class, m.Sum(nil)[:4])
}

// Replace returns data with every identifier and site value replaced by
// a token of the form [class-xxxxxxxx], a keyed hash of the value, so
// equal values get equal tokens. Replacing a token leaves it unchanged.
func (r *Redactor) Replace(data []byte) []byte {
	for _, v := range r.site {
		data = replaceLiteral(data, v, func(m []byte) []byte {
			r.count["site"]++
			return r.token("site", []byte(strings.ToLower(string(m))))
		})
	}
	for _, d := range identifiers {
		data = replaceDetector(data, d, func(m []byte) []byte {
			r.count[d.class]++
			if d.class == "field" {
				// Quote the token even for a number, so JSON
				// stays JSON.
				return fmt.Appendf(nil, "%q", r.token(d.class, bytes.Trim(m, `"`)))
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

// Scan counts what must not appear in data, by class: identifiers that
// Replace would replace, secrets such as private keys and API tokens,
// site values, and deny terms. Deny terms match as
// case-insensitive substrings. Site values of six or more bytes do too,
// wider than replace's whole-word rule; shorter ones (a user name such as
// "dev") match whole words only, or every "device" would fail the scan.
func (r *Redactor) Scan(data []byte) map[string]int {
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

// SiteValues returns the site values r replaces, after New dropped short
// and duplicate values, longest first.
func (r *Redactor) SiteValues() []string {
	return slices.Clone(r.site)
}

// Replaced returns the number of values Replace has replaced, by class.
func (r *Redactor) Replaced() map[string]int {
	return maps.Clone(r.count)
}

// ScanTree scans every file and file name under dir, and returns the hits
// sorted by file and class, and the number of files. A file whose name
// holds a hit is reported as "(file name withheld)". Every file under dir
// must be a regular file.
func (r *Redactor) ScanTree(dir string) ([]Hit, int, error) {
	files, err := listFiles(dir)
	if err != nil {
		return nil, 0, err
	}
	var hits []Hit
	for _, f := range files {
		name := f
		inName := r.Scan([]byte(f))
		if len(inName) > 0 {
			name = "(file name withheld)"
		}
		for class, n := range inName {
			hits = append(hits, Hit{File: name, Class: class + " in file name", Count: n})
		}
		data, err := os.ReadFile(filepath.Join(dir, filepath.FromSlash(f)))
		if err != nil {
			return nil, 0, err
		}
		for class, n := range r.Scan(data) {
			hits = append(hits, Hit{File: name, Class: class, Count: n})
		}
	}
	slices.SortFunc(hits, func(a, b Hit) int {
		return strings.Compare(a.File+"\x00"+a.Class, b.File+"\x00"+b.Class)
	})
	return hits, len(files), nil
}

// listFiles returns the slash-separated paths of the files under dir, sorted.
func listFiles(dir string) ([]string, error) {
	dir, err := filepath.EvalSymlinks(dir)
	if err != nil {
		return nil, err
	}
	var files []string
	err = filepath.WalkDir(dir, func(p string, d fs.DirEntry, err error) error {
		if err != nil || d.IsDir() {
			return err
		}
		rel, err := filepath.Rel(dir, p)
		if err != nil {
			return err
		}
		if !d.Type().IsRegular() {
			return fmt.Errorf("%s: not a regular file", rel)
		}
		files = append(files, filepath.ToSlash(rel))
		return nil
	})
	slices.Sort(files)
	return files, err
}

// LoadKey returns the key in file, a hex string of at least 16 bytes. If
// file does not exist, LoadKey creates it with a new random 32-byte key,
// readable only by its owner, so later runs share the key and the tokens
// for equal values stay equal. If file is "", the key is random and
// lasts only as long as the caller keeps it.
func LoadKey(file string) ([]byte, error) {
	if file != "" {
		data, err := os.ReadFile(file)
		if err == nil {
			key, err := hex.DecodeString(strings.TrimSpace(string(data)))
			if err != nil || len(key) < 16 {
				return nil, errors.New("redact: key file: want at least 16 hex bytes")
			}
			return key, nil
		}
		if !errors.Is(err, fs.ErrNotExist) {
			return nil, fmt.Errorf("redact: read key: %w", err)
		}
	}
	key := make([]byte, 32)
	rand.Read(key)
	if file != "" {
		if err := os.WriteFile(file, []byte(hex.EncodeToString(key)+"\n"), 0o600); err != nil {
			return nil, fmt.Errorf("redact: write key: %w", err)
		}
	}
	return key, nil
}

// ReadDenyFile returns the deny terms in file, one per line. Blank lines
// and lines beginning with # are skipped.
func ReadDenyFile(file string) ([]string, error) {
	data, err := os.ReadFile(file)
	if err != nil {
		return nil, fmt.Errorf("redact: read deny list: %w", err)
	}
	var terms []string
	for _, line := range strings.Split(string(data), "\n") {
		if line = strings.TrimSpace(line); line != "" && !strings.HasPrefix(line, "#") {
			terms = append(terms, line)
		}
	}
	return terms, nil
}

// HostValues returns the literal values of this host that identify it:
// its name, short and full, and the current user's name and home
// directory, from the system and from USER, LOGNAME and HOME.
func HostValues() []string {
	var vs []string
	if h, err := os.Hostname(); err == nil {
		short, _, _ := strings.Cut(h, ".")
		vs = append(vs, h, short)
	}
	if u, err := user.Current(); err == nil {
		vs = append(vs, u.Username, u.HomeDir)
	}
	for _, k := range []string{"USER", "LOGNAME", "HOME"} {
		vs = append(vs, os.Getenv(k))
	}
	return vs
}
