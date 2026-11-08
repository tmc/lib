//go:build linux

package ncclinspector

import (
	"bufio"
	"bytes"
	"cmp"
	"context"
	"encoding/json"
	"fmt"
	"net"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/nccl"
	"github.com/tmc/lib/nvidia/x/cudalock"
	"github.com/tmc/lib/nvidia/x/nccldev/ncclboot"
)

// nativeOTLPIterations is the number of AllReduce calls each rank submits.
const nativeOTLPIterations = 20

// TestNativeOTLPCollectiveCounts runs one two-rank NCCL communicator as two
// processes of this test binary, one per GPU, with the Inspector plugin
// loaded in both. The Inspector exports OTLP or JSON Lines, never both, in
// one process (inspectorStateDump prefers OTLP), so rank 0 exports verbose
// OTLP to an httptest server running OTLPHandler and rank 1 writes JSON
// Lines. Both ranks take part in the same collectives, so the per-operation
// OTLP points of rank 0 must name the same communicator and the same
// collective sequence numbers as the JSON Lines records of rank 1.
//
// Environment:
//
//	NCCLINSPECTOR_NATIVE_TEST=1      run the test
//	NCCLINSPECTOR_PLUGIN             absolute path of libnccl-profiler-inspector.so
//	NCCLINSPECTOR_DEVICES            two device ordinals (default "0,1")
//	NCCLINSPECTOR_OUT                optional directory to keep the capture in
//	NCCLINSPECTOR_REQUIRE_OTLP=1     fail, not skip, when no OTLP point arrives
//
// The test must run under gpu-lock.
func TestNativeOTLPCollectiveCounts(t *testing.T) {
	if os.Getenv("NCCLINSPECTOR_NATIVE_TEST") != "1" {
		t.Skip("set NCCLINSPECTOR_NATIVE_TEST=1 to run the native Inspector OTLP test")
	}
	if os.Getenv(nativeRankEnv) != "" {
		t.Skip("rank process")
	}
	if _, err := cudalock.Inherited(os.Getenv); err != nil {
		t.Fatal(err)
	}
	plugin := os.Getenv("NCCLINSPECTOR_PLUGIN")
	if !filepath.IsAbs(plugin) {
		t.Fatal("NCCLINSPECTOR_PLUGIN must name the Inspector plugin by absolute path")
	}
	if _, err := os.Stat(plugin); err != nil {
		t.Fatal(err)
	}
	devices := strings.Split(cmp.Or(os.Getenv("NCCLINSPECTOR_DEVICES"), "0,1"), ",")
	if len(devices) != 2 || devices[0] == devices[1] {
		t.Fatal("NCCLINSPECTOR_DEVICES must name two distinct device ordinals")
	}
	out := os.Getenv("NCCLINSPECTOR_OUT")
	if out == "" {
		out = t.TempDir()
	} else if err := os.MkdirAll(out, 0o755); err != nil {
		t.Fatal(err)
	}
	jsonDir := filepath.Join(out, "inspector-rank1")
	if err := os.MkdirAll(jsonDir, 0o755); err != nil {
		t.Fatal(err)
	}

	var (
		mu     sync.Mutex
		points []OTLPPoint
		posts  int
	)
	h := &OTLPHandler{Deliver: func(_ context.Context, p []OTLPPoint) error {
		mu.Lock()
		defer mu.Unlock()
		points = append(points, p...)
		posts++
		return nil
	}}
	srv := httptest.NewServer(h)
	defer srv.Close()

	l, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	root := l.Addr().String()
	l.Close()

	common := []string{
		"NCCLBOOT_NRANKS=2",
		"NCCLBOOT_ROOT_ADDR=" + root,
		"NCCLBOOT_LISTEN_ADDR=" + root,
		"NCCLBOOT_LAUNCH_ID=otlp-" + strconv.Itoa(os.Getpid()),
		"NCCLBOOT_TIMEOUT=60s",
		"NCCL_PROFILER_PLUGIN=" + plugin,
		"NCCL_INSPECTOR_ENABLE=1",
		"NCCL_INSPECTOR_DUMP_THREAD_ENABLE=1",
		"NCCL_INSPECTOR_DUMP_THREAD_INTERVAL_MICROSECONDS=100000",
		"NCCL_INSPECTOR_DUMP_MIN_SIZE_BYTES=0",
		"NCCL_INSPECTOR_PROM_DUMP=0",
		"NCCL_INSPECTOR_DUMP_VERBOSE=0",
	}
	rankEnv := [][]string{
		{
			"NCCL_INSPECTOR_OTEL_EXPORT=1",
			"NCCL_INSPECTOR_OTEL_VERBOSE=1",
			"OTEL_EXPORTER_OTLP_METRICS_ENDPOINT=" + srv.URL + "/v1/metrics",
			"NCCL_INSPECTOR_DUMP_DIR=" + filepath.Join(out, "inspector-rank0"),
		},
		{
			"NCCL_INSPECTOR_OTEL_EXPORT=0",
			"NCCL_INSPECTOR_DUMP_DIR=" + jsonDir,
		},
	}
	ctx, cancel := context.WithTimeout(context.Background(), 3*time.Minute)
	defer cancel()
	cmds := make([]*exec.Cmd, 2)
	logs := make([]bytes.Buffer, 2)
	for r := range cmds {
		cmd := exec.CommandContext(ctx, os.Args[0], "-test.run=^TestNativeOTLPRank$", "-test.v", "-test.count=1")
		cmd.Env = append(os.Environ(), common...)
		cmd.Env = append(cmd.Env, rankEnv[r]...)
		cmd.Env = append(cmd.Env,
			nativeRankEnv+"=1",
			"NCCLBOOT_RANK="+strconv.Itoa(r),
			"NCCLBOOT_LOCAL_RANK="+devices[r],
		)
		cmd.Stdout = &logs[r]
		cmd.Stderr = &logs[r]
		if err := cmd.Start(); err != nil {
			t.Fatal(err)
		}
		cmds[r] = cmd
	}
	for r, cmd := range cmds {
		err := cmd.Wait()
		os.WriteFile(filepath.Join(out, fmt.Sprintf("rank%d.log", r)), logs[r].Bytes(), 0o644)
		if err != nil {
			t.Fatalf("rank %d: %v\n%s", r, err, logs[r].Bytes())
		}
	}
	srv.Close()

	mu.Lock()
	defer mu.Unlock()
	t.Logf("OTLP: %d posts accepted, %d rejected, %d points", posts, h.Rejected(), len(points))
	if b, err := json.Marshal(points); err == nil {
		os.WriteFile(filepath.Join(out, "otlp-points.json"), b, 0o644)
	}
	if h.Rejected() != 0 {
		t.Errorf("OTLPHandler rejected %d requests", h.Rejected())
	}
	if len(points) == 0 {
		if os.Getenv("NCCLINSPECTOR_REQUIRE_OTLP") == "1" {
			t.Fatal("no OTLP points arrived (NCCLINSPECTOR_REQUIRE_OTLP=1)")
		}
		t.Skip("no OTLP points arrived")
	}

	otlpComm := ""
	var otlpSeq []uint64
	for i := range points {
		p := &points[i]
		if p.Metric != "nccl_collective_exec_time_microseconds" || p.Collective != "AllReduce" {
			continue
		}
		if !p.PerOperation {
			t.Fatalf("aggregated point in verbose export: %+v", *p)
		}
		if otlpComm != "" && p.CommID != otlpComm {
			t.Fatalf("OTLP communicators %q and %q", otlpComm, p.CommID)
		}
		otlpComm = p.CommID
		otlpSeq = append(otlpSeq, p.Sequence)
	}

	jsonComm, jsonSeq, jsonLines := readNativeJSONL(t, jsonDir)
	slices.Sort(otlpSeq)
	slices.Sort(jsonSeq)
	t.Logf("OTLP rank 0: comm %s, %d AllReduce points, sequences %v", otlpComm, len(otlpSeq), otlpSeq)
	t.Logf("JSONL rank 1: comm %s, %d lines, %d AllReduce records, sequences %v", jsonComm, jsonLines, len(jsonSeq), jsonSeq)
	if len(otlpSeq) != nativeOTLPIterations {
		t.Errorf("OTLP: %d AllReduce points, want %d", len(otlpSeq), nativeOTLPIterations)
	}
	if !slices.Equal(otlpSeq, jsonSeq) {
		t.Errorf("OTLP sequences %v differ from JSONL sequences %v", otlpSeq, jsonSeq)
	}
	if otlpComm != jsonComm {
		t.Errorf("OTLP comm_id %q differs from JSONL header id %q", otlpComm, jsonComm)
	}
}

const nativeRankEnv = "NCCLINSPECTOR_NATIVE_RANK"

// TestNativeOTLPRank is one rank process of TestNativeOTLPCollectiveCounts.
func TestNativeOTLPRank(t *testing.T) {
	if os.Getenv(nativeRankEnv) != "1" {
		t.Skip("run by TestNativeOTLPCollectiveCounts")
	}
	cfg, err := ncclboot.ConfigFromEnv(os.Getenv)
	if err != nil {
		t.Fatal(err)
	}
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	r, err := ncclboot.InitComm(context.Background(), cfg)
	if err != nil {
		t.Fatal(err)
	}
	const n = 1 << 18 // 1 MiB of float32
	buf, err := driver.MemAllocBytes(4 * n)
	if err != nil {
		t.Fatal(err)
	}
	if err := buf.MemsetD32(0x3f800000, n); err != nil { // 1.0
		t.Fatal(err)
	}
	var stream driver.Stream
	for range nativeOTLPIterations {
		if err := r.Comm.AllReduce(buf, buf, n, nccl.Float32, nccl.Sum, stream); err != nil {
			t.Fatal(err)
		}
	}
	if err := stream.Synchronize(); err != nil {
		t.Fatal(err)
	}
	// The OTLP exporter drains only live communicators (inspector.cc,
	// inspectorStateDumpOtel), so completions after the last dump of a
	// destroyed communicator would be discarded. Keep the communicator alive
	// for many dump intervals. (A no-sleep build on 2xL4 still exported all
	// 20; the sleep guards a race that run did not hit.)
	time.Sleep(2 * time.Second)
	if err := buf.Free(); err != nil {
		t.Error(err)
	}
	if err := r.Close(); err != nil {
		t.Fatal(err)
	}
	t.Logf("rank %d: %d AllReduce calls", cfg.Rank, nativeOTLPIterations)
}

// readNativeJSONL returns the communicator and AllReduce sequence numbers of
// every collective record in the JSON Lines files under dir. It decodes only
// the fields it needs: the pinned NCCL 2.31.2 producer writes format v4.0,
// which Read refuses.
func readNativeJSONL(t *testing.T, dir string) (comm string, seq []uint64, lines int) {
	t.Helper()
	files, err := filepath.Glob(filepath.Join(dir, "*"))
	if err != nil || len(files) == 0 {
		t.Fatalf("no JSON Lines output in %s: %v", dir, err)
	}
	for _, name := range files {
		f, err := os.Open(name)
		if err != nil {
			t.Fatal(err)
		}
		s := bufio.NewScanner(f)
		s.Buffer(nil, 1<<20)
		for s.Scan() {
			lines++
			var rec struct {
				Header struct {
					ID string `json:"id"`
				} `json:"header"`
				Metadata struct {
					Version string `json:"inspector_output_format_version"`
				} `json:"metadata"`
				Coll *struct {
					Name     string `json:"coll"`
					Sequence uint64 `json:"coll_sn"`
				} `json:"coll_perf"`
			}
			if err := json.Unmarshal(s.Bytes(), &rec); err != nil {
				t.Fatalf("%s: line %d: %v", name, lines, err)
			}
			if lines == 1 {
				t.Logf("JSONL format %s", rec.Metadata.Version)
			}
			if rec.Coll == nil || rec.Coll.Name != "AllReduce" {
				continue
			}
			if comm != "" && rec.Header.ID != comm {
				t.Fatalf("JSONL communicators %q and %q", comm, rec.Header.ID)
			}
			comm = rec.Header.ID
			seq = append(seq, rec.Coll.Sequence)
		}
		f.Close()
		if err := s.Err(); err != nil {
			t.Fatal(err)
		}
	}
	return comm, seq, lines
}
