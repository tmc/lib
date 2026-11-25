package nativecontrol_test

import (
	"encoding/json"
	"os"
	"path/filepath"
	"testing"
)

type hostThreadExtended struct {
	TID           uint64  `json:"tid"`
	State         string  `json:"state"`
	UTime         uint64  `json:"utime_ticks"`
	STime         uint64  `json:"stime_ticks"`
	MinFlt        uint64  `json:"minflt"`
	MajFlt        uint64  `json:"majflt"`
	CPU           *int    `json:"cpu"`
	Wchan         string  `json:"wchan"`
	VolCtxt       *uint64 `json:"vol_ctxt"`
	NonVolCtxt    *uint64 `json:"nonvol_ctxt"`
	RunqWaitNanos *uint64 `json:"runq_wait_ns"`
}

type hostSampleExtended struct {
	Kind    string               `json:"kind"`
	Sample  uint64               `json:"sample"`
	Wall    uint64               `json:"wall"`
	Threads []hostThreadExtended `json:"threads"`
}

func TestHostSampleExtendedProcFields(t *testing.T) {
	root := t.TempDir()

	// Full 39+ field /proc/<pid>/task/<tid>/stat line:
	// field 10 (minflt) = 2048, field 12 (majflt) = 5, field 14 (utime) = 300,
	// field 15 (stime) = 75, field 39 (processor) = 19.
	statFull := "7001 (python3) S 1 7001 7001 0 -1 4194304 2048 0 5 0 300 75 0 0 20 0 8 0 987654 1234567890 4567 18446744073709551615 1 1 0 0 0 0 0 0 0 0 0 0 17 19 0 0 0\n"
	statusFull := "Name:\tpython3\nState:\tS (sleeping)\nPid:\t7001\nvoluntary_ctxt_switches:\t420\nnonvoluntary_ctxt_switches:\t17\n"
	wchanFull := "futex_wait_queue\n"
	schedstatFull := "9800000 350000 29\n"

	// Thread 7002: epoll wait, CPU 3, no schedstat.
	statEpoll := "7002 (io-loop) S 1 7001 7001 0 -1 4194304 99 0 0 0 10 20 0 0 20 0 8 0 987655 1234567890 4567 18446744073709551615 1 1 0 0 0 0 0 0 0 0 0 0 17 3 0 0 0\n"
	wchanEpoll := "do_epoll_wait\n"

	// Thread 7003: short stat only (<39 fields), wchan "0" (running).
	statShort := "7003 (worker) R 1 7001 7001 0 -1 4194304 12 0 1 0 50 60 0 0 20 0 8 0 987656 1 2 3\n"
	wchanZero := "0\n"

	writeTask := func(tid string, files map[string]string) {
		dir := filepath.Join(root, tid)
		if err := os.MkdirAll(dir, 0o755); err != nil {
			t.Fatal(err)
		}
		for name, body := range files {
			if err := os.WriteFile(filepath.Join(dir, name), []byte(body), 0o644); err != nil {
				t.Fatal(err)
			}
		}
	}
	writeTask("7001", map[string]string{
		"stat":      statFull,
		"status":    statusFull,
		"wchan":     wchanFull,
		"schedstat": schedstatFull,
	})
	writeTask("7002", map[string]string{
		"stat":  statEpoll,
		"wchan": wchanEpoll,
	})
	writeTask("7003", map[string]string{
		"stat":  statShort,
		"wchan": wchanZero,
	})

	_, status, captures := runEnv(t, hostEnv(200, root), "host-sample", "100")
	c := only(t, captures)
	if !status.Exited() || status.ExitStatus() != 0 {
		t.Fatalf("status = %v, want clean exit", status)
	}
	if len(c.hosts) == 0 {
		t.Fatal("no host sample records in journal")
	}

	var decoded []hostSampleExtended
	for _, raw := range c.hostRaw {
		var rec hostSampleExtended
		if err := json.Unmarshal(raw, &rec); err != nil {
			t.Fatalf("unmarshal host sample: %v", err)
		}
		decoded = append(decoded, rec)
	}
	if len(decoded) == 0 {
		t.Fatal("no raw host sample payloads captured")
	}

	byTID := make(map[uint64]hostThreadExtended)
	for _, th := range decoded[0].Threads {
		byTID[th.TID] = th
	}
	if len(byTID) != 3 {
		t.Fatalf("got %d threads, want 3: %+v", len(byTID), byTID)
	}

	t1 := byTID[7001]
	if t1.MinFlt != 2048 || t1.MajFlt != 5 {
		t.Errorf("tid 7001 faults = (min=%d, maj=%d), want (2048, 5)", t1.MinFlt, t1.MajFlt)
	}
	if t1.CPU == nil || *t1.CPU != 19 {
		t.Errorf("tid 7001 cpu = %v, want 19", t1.CPU)
	}
	if t1.Wchan != "futex_wait_queue" {
		t.Errorf("tid 7001 wchan = %q, want futex_wait_queue", t1.Wchan)
	}
	if t1.VolCtxt == nil || *t1.VolCtxt != 420 || t1.NonVolCtxt == nil || *t1.NonVolCtxt != 17 {
		t.Errorf("tid 7001 ctxt = (%v, %v), want (420, 17)", t1.VolCtxt, t1.NonVolCtxt)
	}
	if t1.RunqWaitNanos == nil || *t1.RunqWaitNanos != 350000 {
		t.Errorf("tid 7001 runq_wait_ns = %v, want 350000", t1.RunqWaitNanos)
	}

	t2 := byTID[7002]
	if t2.MinFlt != 99 || t2.MajFlt != 0 {
		t.Errorf("tid 7002 faults = (min=%d, maj=%d), want (99, 0)", t2.MinFlt, t2.MajFlt)
	}
	if t2.CPU == nil || *t2.CPU != 3 {
		t.Errorf("tid 7002 cpu = %v, want 3", t2.CPU)
	}
	if t2.Wchan != "do_epoll_wait" {
		t.Errorf("tid 7002 wchan = %q, want do_epoll_wait", t2.Wchan)
	}
	if t2.VolCtxt != nil || t2.RunqWaitNanos != nil {
		t.Errorf("tid 7002 unexpected optional fields: vol=%v runq=%v", t2.VolCtxt, t2.RunqWaitNanos)
	}

	t3 := byTID[7003]
	if t3.MinFlt != 12 || t3.MajFlt != 1 {
		t.Errorf("tid 7003 faults = (min=%d, maj=%d), want (12, 1)", t3.MinFlt, t3.MajFlt)
	}
	if t3.CPU != nil {
		t.Errorf("tid 7003 cpu = %d, want nil for short stat", *t3.CPU)
	}
	if t3.Wchan != "" {
		t.Errorf("tid 7003 wchan = %q, want empty for wchan \"0\"", t3.Wchan)
	}
}
