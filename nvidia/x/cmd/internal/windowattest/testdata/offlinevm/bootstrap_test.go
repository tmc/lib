package main

import (
	"bytes"
	"encoding/json"
	"strings"
	"testing"
)

func testJob() job {
	j := job{Schema: "agy-offline-replay-job/v1", UID: 1001, GID: 1001, GPUUUID: "GPU-11111111-2222-3333-4444-555555555555", Campaign: "/evidence/campaign.json", SignedWindow: "/evidence/signed.json", Adapter: "/run/adapter.py", Interpreter: "/usr/bin/python3"}
	for _, file := range []string{j.Adapter, j.Campaign, j.SignedWindow, j.Interpreter, "/replay-tools/ssh_keygen", "/replay-tools/cudaprof", "/replay-tools/cudavet"} {
		j.Files = append(j.Files, projection{Source: "file-" + strings.NewReplacer("/", "-").Replace(file), Target: file, SHA256: digest([]byte(file)), Executable: file == j.Interpreter || strings.HasPrefix(file, "/replay-tools/")})
	}
	return j
}

func TestManifest(t *testing.T) {
	for _, tc := range []struct {
		name   string
		mutate func(*job)
		pass   bool
	}{
		{"pinned", func(*job) {}, true},
		{"root", func(j *job) { j.UID = 0 }, false},
		{"symlink-path", func(j *job) { j.Files[0].Source = "../file" }, false},
		{"missing-tool", func(j *job) { j.Files = j.Files[:6] }, false},
		{"not-executable", func(j *job) { j.Files[3].Executable = false }, false},
		{"collision", func(j *job) { j.Files = append(j.Files, j.Files[0]) }, false},
		{"overlap", func(j *job) { f := j.Files[0]; f.Target = "/run"; j.Files = append(j.Files, f) }, false},
		{"temp-escape", func(j *job) { f := j.Files[0]; f.Target = "/tmp/extra"; j.Files = append(j.Files, f) }, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			j := testJob()
			tc.mutate(&j)
			b, err := json.Marshal(j)
			if err != nil {
				t.Fatal(err)
			}
			if _, err = decodeJob(b, digest(b)); (err == nil) != tc.pass {
				t.Fatalf("got %v, success want %v", err, tc.pass)
			}
			if _, err = decodeJob(b, digest(nil)); err == nil {
				t.Fatal("accepted wrong digest")
			}
		})
	}
}

func TestResult(t *testing.T) {
	j := testJob()
	result := replayResult{Campaign: j.Files[1].SHA256, GPU: j.GPUUUID, Evidence: digest(nil), Plan: digest([]byte("plan")), Schema: "cudaprof-site-paired-load/v1"}
	b, err := json.Marshal(result)
	if err != nil {
		t.Fatal(err)
	}
	prefix := []byte("AGY_OFFLINE_RESULT ")
	got, err := resultLine(append(bytes.Clone(b), '\n'), j)
	if err != nil || !bytes.Equal(got, append(append(prefix, b...), '\n')) {
		t.Fatalf("result %s %v", got, err)
	}
	for _, bad := range [][]byte{append([]byte("\n"), b...), append([]byte(" "), b...), []byte(`{"schema":"cudaprof-site-paired-load/v1"}`),
		bytes.Replace(b, []byte(j.GPUUUID), []byte("wrong"), 1), bytes.Replace(b, []byte(j.Files[1].SHA256), []byte(digest(nil)), 1),
		bytes.Replace(b, []byte(`"schema":`), []byte(`"schema":null,"schema":`), 1),
	} {
		if _, err := resultLine(append(bytes.Clone(bad), '\n'), j); err == nil {
			t.Errorf("accepted %q", bad)
		}
	}
}
