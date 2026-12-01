// offlinevm runs a pinned paired-window adapter in a disposable Linux guest.
package main

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"path"
	"regexp"
	"strings"
)

const (
	maxManifest = 2 << 20
	maxFile     = 512 << 20
	maxTotal    = 8 << 30
	maxResult   = 8192
)

var gpuUUID = regexp.MustCompile(`^GPU-[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}$`)

type projection struct {
	Source     string `json:"source"`
	Target     string `json:"target"`
	SHA256     string `json:"sha256"`
	Executable bool   `json:"executable"`
}

type job struct {
	Schema       string       `json:"schema"`
	UID          int          `json:"uid"`
	GID          int          `json:"gid"`
	Adapter      string       `json:"adapter"`
	Interpreter  string       `json:"interpreter"`
	Campaign     string       `json:"campaign"`
	SignedWindow string       `json:"signed_window"`
	GPUUUID      string       `json:"gpu_uuid"`
	Files        []projection `json:"files"`
}

func digest(b []byte) string { return fmt.Sprintf("%x", sha256.Sum256(b)) }

func isDigest(s string) bool {
	if len(s) != 64 || strings.ToLower(s) != s {
		return false
	}
	_, err := hex.DecodeString(s)
	return err == nil
}

func decodeJob(b []byte, pin string) (job, error) {
	var j job
	if !isDigest(pin) || digest(b) != pin {
		return j, errors.New("job manifest digest mismatch")
	}
	d := json.NewDecoder(bytes.NewReader(b))
	d.DisallowUnknownFields()
	if err := d.Decode(&j); err != nil {
		return j, err
	}
	if _, err := d.Token(); err != io.EOF {
		return j, errors.New("trailing job manifest content")
	}
	return j, j.validate()
}

func validGuestPath(s string) bool {
	if !path.IsAbs(s) || path.Clean(s) != s || s == "/" || strings.ContainsAny(s, "\x00\n\r") {
		return false
	}
	for _, base := range []string{"/proc", "/sys", "/dev", "/tmp"} {
		if s == base || strings.HasPrefix(s, base+"/") {
			return false
		}
	}
	return true
}

func (j job) validate() error {
	if j.Schema != "agy-offline-replay-job/v1" || j.UID < 1 || j.GID < 1 || j.UID >= 65534 || j.GID >= 65534 || !gpuUUID.MatchString(j.GPUUUID) || len(j.Files) == 0 || len(j.Files) > 2056 {
		return errors.New("invalid job schema, identity or projection count")
	}
	projected := make(map[string]projection)
	for _, f := range j.Files {
		if !validGuestPath(f.Target) || !isDigest(f.SHA256) || !validGuestPath("/"+f.Source) || len(f.Source) == 0 {
			return fmt.Errorf("invalid projection %q", f.Target)
		}
		if _, ok := projected[f.Target]; ok {
			return fmt.Errorf("duplicate projection %q", f.Target)
		}
		projected[f.Target] = f
	}
	for p := range projected {
		for q := path.Dir(p); q != "/"; q = path.Dir(q) {
			if _, ok := projected[q]; ok {
				return fmt.Errorf("projection %q overlaps %q", p, q)
			}
		}
	}
	for _, p := range []string{j.Interpreter, "/replay-tools/ssh_keygen", "/replay-tools/cudaprof", "/replay-tools/cudavet"} {
		if !projected[p].Executable {
			return fmt.Errorf("required executable %q has no executable projection", p)
		}
	}
	for _, p := range []string{j.Adapter, j.Campaign, j.SignedWindow} {
		f, ok := projected[p]
		if !ok || f.Executable {
			return fmt.Errorf("required file %q has no non-executable projection", p)
		}
	}
	return nil
}

type replayResult struct {
	Campaign string `json:"campaign_sha256"`
	GPU      string `json:"gpu_uuid"`
	Evidence string `json:"paired_load_evidence_sha256"`
	Plan     string `json:"plan_sha256"`
	Schema   string `json:"schema"`
}

func resultLine(b []byte, j job) ([]byte, error) {
	var r replayResult
	if len(b) > maxResult || bytes.Count(b, []byte{'\n'}) != 1 || !bytes.HasSuffix(b, []byte{'\n'}) {
		return nil, errors.New("adapter output must be one bounded JSON line")
	}
	d := json.NewDecoder(bytes.NewReader(b))
	d.DisallowUnknownFields()
	if err := d.Decode(&r); err != nil {
		return nil, err
	}
	if _, err := d.Token(); err != io.EOF {
		return nil, errors.New("trailing result data")
	}
	if r.Schema != "cudaprof-site-paired-load/v1" || r.GPU != j.GPUUUID || !isDigest(r.Plan) || !isDigest(r.Evidence) {
		return nil, errors.New("invalid adapter result")
	}
	for _, f := range j.Files {
		if f.Target == j.Campaign && r.Campaign != f.SHA256 {
			return nil, errors.New("result names different campaign bytes")
		}
	}
	// The bound adapter encoder emits exactly one of these two key orders.
	raw, _ := json.Marshal(r)
	if !bytes.Equal(bytes.TrimSuffix(b, []byte{'\n'}), raw) {
		return nil, errors.New("adapter result is not canonical")
	}
	return append(append([]byte("AGY_OFFLINE_RESULT "), raw...), '\n'), nil
}
