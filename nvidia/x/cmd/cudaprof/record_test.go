package main

import (
	"context"
	"encoding/json"
	"errors"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"testing"
	"time"
)

func TestRawArgs(t *testing.T) {
	for _, kind := range []string{"record", "stream"} {
		endpoint := "--socket"
		if kind == "record" {
			endpoint = "--dir"
		}
		args := []string{endpoint, "/out", "--inject", "/agent", "--modules=off", "--window-ms=25", "--api-records=all", "--", "echo", "x; echo y"}
		o, err := parseRawArgs(kind, args)
		if err != nil || o.modules != "off" || !o.modulesSet || o.windowMS != 25 || !o.windowSet || o.apiRecords != "all" ||
			len(o.command) != 2 || o.command[1] != "x; echo y" {
			t.Fatalf("%s: options=%+v error=%v", kind, o, err)
		}
		for _, flag := range []string{"--modules=unknown", "--window-ms=0", "--window-ms=-1", "--api-records=bad", "--inject-mode=bad"} {
			if _, err := parseRawArgs(kind, []string{endpoint, "/out", flag, "--", "echo"}); err == nil {
				t.Errorf("%s accepted %s", kind, flag)
			}
		}
		for _, args := range [][]string{nil, {endpoint, "/out"}, {"--", "echo"}} {
			if _, err := parseRawArgs(kind, args); err == nil {
				t.Errorf("%s accepted missing destination/command: %v", kind, args)
			}
		}
	}
	if _, err := parseRawArgs("stream", []string{"--socket", "/s", "--modules=on", "--", "echo"}); err == nil {
		t.Fatal("stream accepted image collection")
	}
}

func TestRawCollectionPolicy(t *testing.T) {
	base := []string{"CUDAPROF_MODULES=1", "CUDAPROF_STREAM=/old-socket", "CUDAPROF_TRANSPORT=/old-dir", "CUDAPROF_WINDOW_MS=77", "CUDAPROF_API_RECORDS=all"}
	before := strings.Join(base, "\n")
	for _, kind := range []string{"record", "stream"} {
		endpoint := "--socket"
		if kind == "record" {
			endpoint = "--dir"
		}
		o, err := parseRawArgs(kind, []string{endpoint, "/out", "--modules=off", "--window-ms=1000", "--api-records=referenced", "--", "target"})
		if err != nil {
			t.Fatal(err)
		}
		env, _, err := o.environment(base, "/out", "/agent")
		if err != nil {
			t.Fatal(err)
		}
		for key, want := range map[string]string{"CUDAPROF_MODULES": "0", "CUDAPROF_WINDOW_MS": "1000", "CUDAPROF_API_RECORDS": "referenced"} {
			if got := lookupEnv(env, key); got != want {
				t.Errorf("%s %s=%q, want %q", kind, key, got, want)
			}
		}
		if kind == "record" && (lookupEnv(env, "CUDAPROF_STREAM") != "" || lookupEnv(env, "CUDAPROF_TRANSPORT") != "/out") ||
			kind == "stream" && (lookupEnv(env, "CUDAPROF_TRANSPORT") != "" || lookupEnv(env, "CUDAPROF_STREAM") != "/out") {
			t.Fatalf("%s inherited competing transport: %v", kind, env)
		}
	}
	o, err := parseRawArgs("record", []string{"--dir", "/out", "--", "target"})
	if err != nil {
		t.Fatal(err)
	}
	// Without --api-records, the inherited CUDAPROF_API_RECORDS=all would
	// decide the arm, so record refuses it.
	if _, _, err := o.environment(base, "/out", "/agent"); err == nil || !strings.Contains(err.Error(), "CUDAPROF_API_RECORDS") {
		t.Fatalf("inherited CUDAPROF_API_RECORDS=all: error %v, want a refusal naming it", err)
	}
	rest := base[:len(base)-1]
	env, _, err := o.environment(rest, "/out", "/agent")
	if err != nil || lookupEnv(env, "CUDAPROF_MODULES") != "0" || lookupEnv(env, "CUDAPROF_WINDOW_MS") != "77" {
		t.Fatalf("record default privacy/inherited period: %v, %v", env, err)
	}
	o, err = parseRawArgs("record", []string{"--dir", "/out", "--modules=on", "--", "target"})
	if err != nil {
		t.Fatal(err)
	}
	env, _, err = o.environment(rest, "/out", "/agent")
	if err != nil || lookupEnv(env, "CUDAPROF_MODULES") != "1" {
		t.Fatalf("explicit module opt-in refused: %v, %v", env, err)
	}
	profile := captureEnvironment(captureOptions{Env: base}, "profile-session", "/profile")
	if lookupEnv(profile, "CUDAPROF_MODULES") != "1" || lookupEnv(profile, "CUDAPROF_STREAM") != "" {
		t.Fatal("existing profile capture policy changed")
	}
	if strings.Join(base, "\n") != before {
		t.Fatal("caller environment changed")
	}
	for _, kind := range []string{"record", "stream"} {
		o := rawOptions{kind: kind, modules: "off", windowMS: 1000, injectMode: injectModePreload}
		env, _, err := o.environment(nil, "/out", "/agent")
		if err != nil || lookupEnv(env, "CUDAPROF_WINDOW_MS") != "1000" || lookupEnv(env, "CUDAPROF_API_RECORDS") != "" {
			t.Fatalf("%s changed native defaults: %v, %v", kind, env, err)
		}
	}
}

func TestRawInheritedPolicyRefusals(t *testing.T) {
	for _, kind := range []string{"record", "stream"} {
		endpoint := "--socket"
		if kind == "record" {
			endpoint = "--dir"
		}
		for _, value := range []string{"0", "-1", "bad", "1ms", "9999999999999999999999"} {
			base := []string{"CUDAPROF_WINDOW_MS=" + value}
			o, err := parseRawArgs(kind, []string{endpoint, "/out", "--modules=off", "--", "target"})
			if err != nil {
				t.Fatal(err)
			}
			if _, _, err := o.environment(base, "/out", "/agent"); err == nil || !strings.Contains(err.Error(), "CUDAPROF_WINDOW_MS") {
				t.Errorf("%s accepted invalid inherited period %q: %v", kind, value, err)
			}
			o.windowMS, o.windowSet = 25, true
			env, _, err := o.environment(base, "/out", "/agent")
			if err != nil || lookupEnv(env, "CUDAPROF_WINDOW_MS") != "25" {
				t.Errorf("%s explicit period did not override %q: %v, %v", kind, value, env, err)
			}
		}
		o, err := parseRawArgs(kind, []string{endpoint, "/out", "--modules=off", "--inject-mode=cuda-injection", "--", "target"})
		if err != nil {
			t.Fatal(err)
		}
		if _, _, err := o.environment([]string{"CUDA_INJECTION64_PATH=/other"}, "/out", "/agent"); err == nil || !strings.Contains(err.Error(), "CUDA_INJECTION64_PATH") {
			t.Errorf("%s replaced an inherited CUDA injection library: %v", kind, err)
		}
		env, _, err := o.environment(nil, "/out", "/agent")
		if err != nil || lookupEnv(env, "CUDA_INJECTION64_PATH") != "/agent" {
			t.Errorf("%s CUDA injection not configured: %v, %v", kind, env, err)
		}
	}
}

// The fake writes intentionally invalid journal bytes. Successful target
// exit with those exact bytes proves no post-exit decoder/projection ran.
// Equal launcher/target PID also excludes a supervising conversion process.
func TestRawRecordCommand(t *testing.T) {
	if runtime.GOOS != "linux" {
		t.Skip("exec launcher requires Linux")
	}
	for _, exit := range []int{0, 23} {
		dir := filepath.Join(t.TempDir(), "raw")
		c := rawRecordHelper(t, dir, exit)
		out, err := c.CombinedOutput()
		var e *exec.ExitError
		if exit == 0 && err != nil || exit != 0 && (!errors.As(err, &e) || e.ExitCode() != exit) {
			t.Fatalf("target exit %d: %v: %s", exit, err, out)
		}
		b, err := os.ReadFile(filepath.Join(dir, "process-fake", "capture.journal"))
		if err != nil || string(b) != "invalid CDW1 preserved verbatim\n" {
			t.Fatalf("raw bytes changed: %q, %v", b, err)
		}
		var info struct {
			PID       int    `json:"pid"`
			Modules   string `json:"modules"`
			WindowMS  string `json:"window_ms"`
			APIRecord string `json:"api_records"`
			Stream    string `json:"stream"`
		}
		b, err = os.ReadFile(filepath.Join(dir, "target.json"))
		if err != nil || json.Unmarshal(b, &info) != nil || info.PID != c.Process.Pid || info.Modules != "0" || info.WindowMS != "25" || info.APIRecord != "referenced" || info.Stream != "" {
			t.Fatalf("target was not exec'd with images off: %s, %v", b, err)
		}
		var files []string
		if err := filepath.WalkDir(dir, func(path string, d os.DirEntry, err error) error {
			if err != nil {
				return err
			}
			if !d.IsDir() {
				name, _ := filepath.Rel(dir, path)
				files = append(files, name)
			}
			return nil
		}); err != nil {
			t.Fatal(err)
		}
		// The journals, the helper's own note, and the knob receipt.
		if len(files) != 3 || files[0] != nativeKnobsFile {
			t.Fatalf("unexpected projection/artifact files: %v", files)
		}
		var receipt struct {
			Session     string                     `json:"session"`
			NativeKnobs map[string]nativeKnobValue `json:"native_knobs"`
		}
		b, err = os.ReadFile(filepath.Join(dir, nativeKnobsFile))
		if err != nil || json.Unmarshal(b, &receipt) != nil || receipt.Session == "" || len(receipt.NativeKnobs) != len(nativeKnobs) {
			t.Fatalf("knob receipt %s: %v", b, err)
		}
		for name, want := range map[string]nativeKnobValue{
			"CUDAPROF_WINDOW_MS":  {Value: "25", Set: true, Source: "flag"},
			"CUDAPROF_ARGS_QUEUE": {Value: "2048", Set: true, Source: "default"},
			"CUDAPROF_MODULES":    {Value: "0", Set: true, Source: "launcher", Policy: "pin"},
		} {
			if got := receipt.NativeKnobs[name]; got != want {
				t.Errorf("receipt %s = %+v, want %+v", name, got, want)
			}
		}
		if info, err := os.Stat(dir); err != nil || info.Mode().Perm() != 0700 {
			t.Fatalf("raw directory permissions: %v, %v", info, err)
		}
	}
	dir := t.TempDir()
	sentinel := filepath.Join(dir, "sentinel")
	if err := os.WriteFile(sentinel, []byte("keep"), 0600); err != nil {
		t.Fatal(err)
	}
	if out, err := rawRecordHelper(t, dir, 0).CombinedOutput(); err == nil {
		t.Fatalf("existing directory accepted: %s", out)
	}
	if _, err := os.Stat(filepath.Join(dir, "target.json")); !os.IsNotExist(err) {
		t.Fatal("target ran before existing directory was refused")
	}
	if b, err := os.ReadFile(sentinel); err != nil || string(b) != "keep" {
		t.Fatal("existing output changed")
	}
}

func rawRecordHelper(t *testing.T, dir string, exit int) *exec.Cmd {
	t.Helper()
	agent := filepath.Join(t.TempDir(), "fake-agent.so")
	if err := os.WriteFile(agent, []byte("not a library"), 0600); err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	t.Cleanup(cancel)
	c := exec.CommandContext(ctx, os.Args[0], "-test.run=^TestRawRecordHelper$")
	c.Env = append(os.Environ(), "CUDAPROF_TEST_RAW_STAGE=launcher", "CUDAPROF_TEST_RAW_DIR="+dir,
		"CUDAPROF_TEST_RAW_AGENT="+agent, "CUDAPROF_TEST_RAW_EXIT="+strconv.Itoa(exit),
		"CUDAPROF_MODULES=1", "CUDAPROF_STREAM=/inherited", "CUDAPROF_WINDOW_MS=77", "CUDAPROF_API_RECORDS=all")
	return c
}

func TestRawRecordHelper(t *testing.T) {
	switch os.Getenv("CUDAPROF_TEST_RAW_STAGE") {
	case "launcher":
		os.Setenv("CUDAPROF_TEST_RAW_STAGE", "target")
		args := []string{"--dir", os.Getenv("CUDAPROF_TEST_RAW_DIR"), "--modules=off", "--window-ms=25", "--api-records=referenced", "--inject", os.Getenv("CUDAPROF_TEST_RAW_AGENT"), "--", os.Args[0], "-test.run=^TestRawRecordHelper$"}
		if err := runRecordCommand(args); err != nil {
			fmtErr := err.Error()
			if !strings.Contains(fmtErr, "create raw journal directory") {
				t.Fatalf("launcher preflight: %v", err)
			}
			os.Exit(1)
		}
		t.Fatal("launcher returned instead of replacing itself")
	case "target":
		dir := os.Getenv("CUDAPROF_TRANSPORT")
		if err := os.MkdirAll(filepath.Join(dir, "process-fake"), 0700); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(dir, "process-fake", "capture.journal"), []byte("invalid CDW1 preserved verbatim\n"), 0600); err != nil {
			t.Fatal(err)
		}
		b, _ := json.Marshal(map[string]any{"pid": os.Getpid(), "modules": os.Getenv("CUDAPROF_MODULES"),
			"window_ms": os.Getenv("CUDAPROF_WINDOW_MS"), "api_records": os.Getenv("CUDAPROF_API_RECORDS"), "stream": os.Getenv("CUDAPROF_STREAM")})
		if err := os.WriteFile(filepath.Join(dir, "target.json"), b, 0600); err != nil {
			t.Fatal(err)
		}
		exit, _ := strconv.Atoi(os.Getenv("CUDAPROF_TEST_RAW_EXIT"))
		os.Exit(exit)
	default:
		t.Skip("subprocess helper")
	}
}
