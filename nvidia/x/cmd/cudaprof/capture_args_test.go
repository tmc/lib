package main

import (
	"bytes"
	"encoding/binary"
	"encoding/hex"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/internal/cudainject/wire"
	"github.com/tmc/lib/nvidia/x/cudacapture"
)

// argsImage is the device-side layout of M, N, K (int32), alpha (float32),
// an int64 above 2^32 and a pointer.
func argsImage() []byte {
	b := make([]byte, 32)
	binary.LittleEndian.PutUint32(b[0:], 1024)
	binary.LittleEndian.PutUint32(b[4:], 2048)
	binary.LittleEndian.PutUint32(b[8:], 4097)
	binary.LittleEndian.PutUint32(b[12:], math.Float32bits(1.5))
	binary.LittleEndian.PutUint64(b[16:], 0x123456789)
	binary.LittleEndian.PutUint64(b[24:], 0x7f0012345678)
	return b
}

const argsLayout = `[{"index":0,"offset":0,"size":4},{"index":1,"offset":4,"size":4},{"index":2,"offset":8,"size":4},{"index":3,"offset":12,"size":4},{"index":4,"offset":16,"size":8},{"index":5,"offset":24,"size":8}]`

// TestObserveJournalJoinsArgs reads a journal holding args records the way
// the agent writes them -- one launch split across parts, one through extra,
// one whose sizes were unknown, and one with a part missing -- and checks that
// each kernel record carries exactly its own launch's bytes, which decode by
// layout to the values passed; that the profile labels the samples; and that
// the join reports its denominator, counts as covered only the kernels whose
// record holds bytes, says why each other kernel has none, and names every
// reason bytes are missing.
func TestObserveJournalJoinsArgs(t *testing.T) {
	img := hex.EncodeToString(argsImage())
	head := func(corr uint32, path, rest string) string {
		return fmt.Sprintf(`{"kind":"args","correlation":%d,"domain":"driver","cbid":307,"path":%q,%s`, corr, path, rest)
	}
	kernel := func(corr uint32) string {
		return fmt.Sprintf(`{"kind":"activity","subtype":"kernel","name":"k","valid":true,"start":%d,"end":%d,"correlation":%d}`, 100*corr, 100*corr+50, corr)
	}
	args := []string{
		// 1: the params path, split across two parts.
		head(1, "params", `"size":32,"full_size":32,"params":`+argsLayout+`,"params_beyond":false,"part":0,"offset":0,"hex":"`+img[:20]+`","last":false}`),
		`{"kind":"args","correlation":1,"part":1,"offset":10,"hex":"` + img[20:] + `","last":true}`,
		// 2: the extra path.
		head(2, "extra", `"size":32,"full_size":32,"params":`+argsLayout+`,"params_beyond":false,"part":0,"offset":0,"hex":"`+img+`","last":true}`),
		// 3: no size could be learned.
		head(3, "params", `"size":0,"full_size":0,"params":null,"absent":"no_param_info","part":0,"offset":0,"hex":"","last":true}`),
		// 4: a part is missing.
		head(4, "params", `"size":32,"full_size":32,"params":`+argsLayout+`,"params_beyond":false,"part":0,"offset":0,"hex":"`+img[:20]+`","last":false}`),
		`{"kind":"args","correlation":4,"part":2,"offset":30,"hex":"` + img[60:] + `","last":true}`,
		// 5: a parameter past the per-launch bound.
		head(5, "params", `"size":4,"full_size":8200,"params":[{"index":0,"offset":0,"size":4},{"index":1,"offset":8,"size":8192,"absent":"launch_bound"}],"params_beyond":false,"part":0,"offset":0,"hex":"00040000","last":true}`),
		// 9: no kernel record names it.
		head(9, "params", `"size":0,"full_size":0,"params":[],"params_beyond":false,"part":0,"offset":0,"hex":"","last":true}`),
		// 10 and 11: launched into a capturing stream and one whose
		// capture was invalidated, so no kernel ran; 12: the agent could
		// not ask, which is not evidence of capture.
		head(10, "params", `"size":0,"full_size":0,"capture":"active","params":[],"params_beyond":false,"part":0,"offset":0,"hex":"","last":true}`),
		head(11, "params", `"size":0,"full_size":0,"capture":"invalidated","params":[],"params_beyond":false,"part":0,"offset":0,"hex":"","last":true}`),
		head(12, "params", `"size":0,"full_size":0,"capture":"unknown","capture_result":400,"params":[],"params_beyond":false,"part":0,"offset":0,"hex":"","last":true}`),
	}
	const final = `{"state":"collected","activity":6,"args":{"launches":7,"recorded":6,"params":5,"extra":1,"nested":0,"bytes":100,"truncated":1,"capture_bound":1,"records":8,"uncached":0,"absent":{"no_param_info":1,"launch_bound":1}}}`

	dir := t.TempDir()
	records := []wire.Record{
		{Kind: wire.KindBootstrap, Payload: []byte(`{"kind":"bootstrap"}`)},
		{Kind: wire.KindCapability, Payload: []byte(`{"kind":"capability","arg_capture":"collected"}`)},
	}
	for _, a := range args {
		records = append(records, wire.Record{Kind: wire.KindArgs, Payload: []byte(a)})
	}
	for _, c := range []uint32{1, 2, 3, 4, 5, 6} {
		records = append(records, wire.Record{Kind: wire.KindActivity, Payload: []byte(kernel(c))})
	}
	records = append(records, wire.Record{Kind: wire.KindFinalized, Payload: []byte(final)})
	path := filepath.Join(dir, "capture.journal")
	appendRecords(t, path, moduleSessionID(t), 1234, 1, records)

	_, _, metrics, activities, _, _, err := observeJournal(path, moduleSession, 1234, 0)
	if err != nil {
		t.Fatal(err)
	}
	byCorr := map[uint32]*cudacapture.KernelArgs{}
	for _, a := range activities {
		byCorr[a.Correlation] = a.Args
	}
	for _, c := range []uint32{1, 2} {
		a := byCorr[c]
		if a == nil {
			t.Fatalf("correlation %d carries no args", c)
		}
		if want := map[uint32]string{1: "params", 2: "extra"}[c]; a.Path != want {
			t.Errorf("correlation %d: path %q, want %q", c, a.Path, want)
		}
		if a.Hex != img {
			t.Errorf("correlation %d: hex %s, want %s", c, a.Hex, img)
		}
		le := binary.LittleEndian
		vals := make([][]byte, 6)
		for i := range vals {
			if vals[i], err = a.Param(i); err != nil {
				t.Fatalf("correlation %d: %v", c, err)
			}
		}
		if le.Uint32(vals[0]) != 1024 || le.Uint32(vals[1]) != 2048 || le.Uint32(vals[2]) != 4097 ||
			math.Float32frombits(le.Uint32(vals[3])) != 1.5 || le.Uint64(vals[4]) != 0x123456789 || le.Uint64(vals[5]) != 0x7f0012345678 {
			t.Errorf("correlation %d decodes to %x", c, vals)
		}
	}
	if a := byCorr[3]; a == nil || a.Absent != "no_param_info" || a.Hex != "" || a.Params != nil {
		t.Errorf("correlation 3: %+v, want absent no_param_info and no bytes", a)
	} else if _, err := a.Param(0); err == nil {
		t.Error("correlation 3: Param(0) of an unknown layout returned bytes")
	}
	if a := byCorr[4]; a != nil {
		t.Errorf("correlation 4, whose record lost a part, carries args %+v", a)
	}
	if a := byCorr[5]; a == nil {
		t.Error("correlation 5 carries no args")
	} else if _, err := a.Param(1); err == nil || !strings.Contains(err.Error(), "launch_bound") {
		t.Errorf("correlation 5: Param(1) error %v, want launch_bound", err)
	}
	if a := byCorr[6]; a != nil {
		t.Errorf("correlation 6 had no args record, carries %+v", a)
	}

	j := metrics.args
	if j == nil {
		t.Fatal("no args join for a capture with args")
	}
	want := captureArgsJoin{
		Kernels:     6,
		WithArgs:    3,
		WithoutArgs: map[string]uint64{"no_param_info": 1, "incomplete": 1, "no_record": 1},
		Paths:       map[string]uint64{"params": 2, "extra": 1},
		Absent:      map[string]uint64{"launch_bound": 1},
		Incomplete:  1,
		CaptureOnly: 2,
		Unjoined:    2,
	}
	producer := j.Producer
	j.Producer = nil
	if !reflect.DeepEqual(*j, want) {
		t.Errorf("join = %+v, want %+v", *j, want)
	}
	without := uint64(0)
	for _, n := range j.WithoutArgs {
		without += n
	}
	if j.WithArgs+without != j.Kernels {
		t.Errorf("with_args %d and without_args %v do not partition %d kernels", j.WithArgs, j.WithoutArgs, j.Kernels)
	}
	if producer == nil || producer.Launches != 7 || producer.CaptureBound != 1 || producer.Truncated != 1 {
		t.Errorf("producer totals = %+v", producer)
	}
	j.Producer = producer

	// The bytes reach the profile as labels on each kernel's sample.
	p := cudacapture.BuildActivityProfile(moduleSession, 1234, activities, nil)
	labelled := 0
	for _, s := range p.Sample {
		if v := s.Label["args_hex"]; len(v) == 1 {
			labelled++
			if s.Label["args_path"] == nil {
				t.Errorf("sample with args_hex %q has no args_path", v[0])
			}
		}
	}
	if labelled != int(want.WithArgs) {
		t.Errorf("%d samples carry args_hex, want %d", labelled, want.WithArgs)
	}

	head1 := captureHeadline(captureResult{RunCompleteness: runComplete, ChildrenFollowed: true, Args: j})
	for _, w := range []string{
		"3 of 6 kernel record(s) carry their argument bytes (params 2, extra 1); 3 without: 1 incomplete, 1 no_param_info, 1 no_record",
		"absent: 1 launch_bound", "1 args record(s) missing a part",
		"1 launch(es) past the capture's argument budget", "1 launch(es) cut by the per-launch bound",
	} {
		if !strings.Contains(head1, w) {
			t.Errorf("headline does not say %q:\n%s", w, head1)
		}
	}
}

// TestObserveJournalWithoutArgs checks that a capture that did not ask for
// arguments reports no args join, so a kernel without bytes says nothing.
func TestObserveJournalWithoutArgs(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "capture.journal")
	appendRecords(t, path, moduleSessionID(t), 1234, 1, []wire.Record{
		{Kind: wire.KindBootstrap, Payload: []byte(`{"kind":"bootstrap"}`)},
		{Kind: wire.KindCapability, Payload: []byte(`{"kind":"capability","arg_capture":"off"}`)},
		{Kind: wire.KindActivity, Payload: []byte(`{"kind":"activity","subtype":"kernel","name":"k","valid":true,"start":100,"end":200,"correlation":1}`)},
		{Kind: wire.KindFinalized, Payload: []byte(`{"state":"collected","activity":1,"args":null}`)},
	})
	_, _, metrics, activities, _, _, err := observeJournal(path, moduleSession, 1234, 0)
	if err != nil {
		t.Fatal(err)
	}
	if metrics.args != nil || activities[0].Args != nil {
		t.Errorf("args join %+v, kernel args %+v for a capture without args", metrics.args, activities[0].Args)
	}
}

// TestCaptureEnvironmentExportsArgs pins arguments as opt-in: capture always
// exports CUDAPROF_ARGS, 1 only for --args, so an inherited value cannot turn
// the copy on.
func TestCaptureEnvironmentExportsArgs(t *testing.T) {
	for _, tc := range []struct {
		name string
		args []string
		env  []string
		want string
	}{
		{"default", nil, nil, "0"},
		{"inherited", nil, []string{"CUDAPROF_ARGS=1"}, "0"},
		{"flag", []string{"--args"}, nil, "1"},
		{"false", []string{"--args=false"}, []string{"CUDAPROF_ARGS=1"}, "0"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			o, err := parseCaptureArgs(append(tc.args, "--", "true"))
			if err != nil {
				t.Fatal(err)
			}
			o.Env = tc.env
			if got := lookupEnv(captureEnvironment(o, "session", "dir"), "CUDAPROF_ARGS"); got != tc.want {
				t.Errorf("CUDAPROF_ARGS = %q, want %q", got, tc.want)
			}
		})
	}
}

// TestRawEnvironmentExportsArgs is the same rule for record and stream.
func TestRawEnvironmentExportsArgs(t *testing.T) {
	for _, kind := range []string{"record", "stream"} {
		endpoint := map[string]string{"record": "--dir", "stream": "--socket"}[kind]
		for _, tc := range []struct {
			flags []string
			want  string
		}{
			{nil, "0"},
			{[]string{"--args=off"}, "0"},
			{[]string{"--args=on"}, "1"},
		} {
			o, err := parseRawArgs(kind, append(append([]string{endpoint, "/out"}, tc.flags...), "--", "target"))
			if err != nil {
				t.Fatal(err)
			}
			env, _, err := o.environment([]string{"CUDAPROF_ARGS=1"}, "/out", "/agent")
			if err != nil {
				t.Fatal(err)
			}
			if got := lookupEnv(env, "CUDAPROF_ARGS"); got != tc.want {
				t.Errorf("%s %v: CUDAPROF_ARGS = %q, want %q", kind, tc.flags, got, tc.want)
			}
		}
		if _, err := parseRawArgs(kind, []string{endpoint, "/out", "--args=yes", "--", "target"}); err == nil {
			t.Errorf("%s accepted --args=yes", kind)
		}
	}
}

// TestStreamSinkCarriesArgs checks that the sink accepts and archives args
// records: a sink that refused the kind would end every stream that asked
// for arguments.
func TestStreamSinkCarriesArgs(t *testing.T) {
	records := streamFixture(t)
	last := records[len(records)-1]
	arg := wire.Record{Kind: wire.KindArgs, Identity: last.Identity, Sequence: last.Sequence,
		Payload: []byte(`{"kind":"args","correlation":1,"domain":"driver","cbid":307,"path":"params","size":0,"full_size":0,"params":[],"part":0,"offset":0,"hex":"","last":true}`)}
	last.Sequence++
	records = append(records[:len(records)-1], arg, last)
	dir := filepath.Join(t.TempDir(), "archive")
	receipt, err := receiveStream(bytes.NewReader(streamBytes(t, records)), sinkOptions{maxBytes: 1 << 20, maxRecords: 100, journalDir: dir}, func(streamReceipt) error { return nil })
	if err != nil || !receipt.DeliveryComplete || receipt.Records != uint64(len(records)) {
		t.Fatalf("receipt=%+v error=%v", receipt, err)
	}
	paths, err := filepath.Glob(filepath.Join(dir, "*.journal"))
	if err != nil || len(paths) != 1 {
		t.Fatalf("archive: %v %v", paths, err)
	}
	f, err := os.Open(paths[0])
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	d := wire.NewDecoder(f, wire.Limits{MaxPayload: 4096, MaxRecords: 100})
	found := false
	for {
		r, err := d.Next()
		if err == io.EOF {
			break
		}
		if err != nil {
			t.Fatal(err)
		}
		found = found || r.Kind == wire.KindArgs
	}
	if !found {
		t.Error("archive holds no args record")
	}
}

// TestCaptureArgsEndToEnd runs the agent's args scenario under a real
// capture: the producer copies the launches' arguments against a stub CUPTI
// and the controller joins them to its kernel records. Every kernel must
// carry its launch's record, the coverage must match the producer's account,
// and without --args the same run must carry none.
func TestCaptureArgsEndToEnd(t *testing.T) {
	target := stubAgentTarget(t)
	for _, on := range []bool{true, false} {
		result, err := runCapture(t.Context(), captureOptions{
			command:      []string{target, "args"},
			Env:          []string{"PATH=" + os.Getenv("PATH")},
			NoInject:     true,
			Args:         on,
			Stdout:       io.Discard,
			DrainTimeout: time.Second,
		})
		if err != nil {
			t.Fatal(err)
		}
		if !on {
			if result.Args != nil {
				t.Errorf("capture without --args reports args %+v", result.Args)
			}
			for _, a := range result.Activities {
				if a.Args != nil {
					t.Errorf("kernel %d carries args without --args", a.Correlation)
				}
			}
			continue
		}
		j := result.Args
		if j == nil {
			t.Fatalf("capture with --args reports no args (capture error %q)", result.CaptureError)
		}
		// Every launch has a record; those holding no bytes are the ones
		// the scenario makes absent, and the parameterless kernel.
		wantWithout := map[string]uint64{"unresolved": 1, "param_info_error": 2, "extra_malformed": 1, "unclassified": 1, "no_params": 1}
		if j.Kernels != 21 || j.WithArgs != 15 || !reflect.DeepEqual(j.WithoutArgs, wantWithout) || j.Incomplete != 0 || j.Unjoined != 0 {
			t.Errorf("join = %+v, want 15 of 21 kernels with args and %v without", j, wantWithout)
		}
		if p := j.Producer; p == nil || p.Recorded != j.Kernels {
			t.Errorf("producer %+v recorded other than the %d kernels", p, j.Kernels)
		}
		var a *cudacapture.KernelArgs
		for _, rec := range result.Activities {
			if rec.Correlation == 302 {
				a = rec.Args
			}
		}
		if a == nil || a.Path != "extra" {
			t.Fatalf("correlation 302 args = %+v, want the extra path", a)
		}
		b, err := a.Bytes()
		if err != nil {
			t.Fatal(err)
		}
		if want := argsImage()[:24]; !bytes.Equal(b[:24], want) {
			t.Errorf("correlation 302 scalars = %x, want %x", b[:24], want)
		}
	}
}

// TestCaptureArgsMerge checks that merging the joins of several processes
// sums every count: each counter of captureArgsJoin is set in the joins
// merged, so one add leaves out reads as half its sum.
func TestCaptureArgsMerge(t *testing.T) {
	var o captureArgsJoin
	v := reflect.ValueOf(&o).Elem()
	var counters []string
	for i := 0; i < v.NumField(); i++ {
		if f := v.Field(i); f.Kind() == reflect.Uint64 {
			f.SetUint(uint64(i + 1))
			counters = append(counters, v.Type().Field(i).Name)
		}
	}
	if len(counters) < 5 {
		t.Fatalf("counters %v: the join has fewer than this test assumes", counters)
	}
	var j captureArgsJoin
	j.add(&o)
	j.add(&o)
	got := reflect.ValueOf(j)
	for i := 0; i < got.NumField(); i++ {
		if f := got.Field(i); f.Kind() == reflect.Uint64 && f.Uint() != 2*uint64(i+1) {
			t.Errorf("%s = %d after merging two joins of %d", got.Type().Field(i).Name, f.Uint(), i+1)
		}
	}
}

// TestCaptureArgsStreamCaptureEndToEnd reads the agent's launches into
// capturing streams: their records name no kernel, because a launch into a
// capturing stream runs nothing, and the join counts them as capture_only,
// apart from the records that are unjoined for any other reason.
func TestCaptureArgsStreamCaptureEndToEnd(t *testing.T) {
	target := stubAgentTarget(t)
	result, err := runCapture(t.Context(), captureOptions{
		command:      []string{target, "args-capture"},
		Env:          []string{"PATH=" + os.Getenv("PATH")},
		NoInject:     true,
		Args:         true,
		Stdout:       io.Discard,
		DrainTimeout: time.Second,
	})
	if err != nil {
		t.Fatal(err)
	}
	j := result.Args
	if j == nil {
		t.Fatalf("capture with --args reports no args (capture error %q)", result.CaptureError)
	}
	// 402, 403, 405, 408 and 409 were captured; 404 (the query failed),
	// 406 (the legacy stream) and 407 (not capturing) are unjoined.
	if j.Kernels != 1 || j.WithArgs != 1 || j.Incomplete != 0 || j.CaptureOnly != 5 || j.Unjoined != 3 {
		t.Errorf("join = %+v, want 1 of 1 kernels with args, 5 capture_only, 3 unjoined", j)
	}
	if p := j.Producer; p == nil || p.Recorded != 9 {
		t.Errorf("producer %+v, want 9 recorded", p)
	}
}

// TestCaptureArgsNestedEndToEnd reads the agent's cuBLASLt-style launches:
// each kernel joins exactly one args record by its runtime launch's
// correlation id, the ones recorded through their nested driver launch with
// bytes, the rest absent as unresolved, and nothing is left unjoined.
func TestCaptureArgsNestedEndToEnd(t *testing.T) {
	target := stubAgentTarget(t)
	result, err := runCapture(t.Context(), captureOptions{
		command:      []string{target, "args-nested"},
		Env:          []string{"PATH=" + os.Getenv("PATH")},
		NoInject:     true,
		Args:         true,
		Stdout:       io.Discard,
		DrainTimeout: time.Second,
	})
	if err != nil {
		t.Fatal(err)
	}
	j := result.Args
	if j == nil {
		t.Fatalf("capture with --args reports no args (capture error %q)", result.CaptureError)
	}
	wantWithout := map[string]uint64{"unresolved": 2}
	if j.Kernels != 6 || j.WithArgs != 4 || !reflect.DeepEqual(j.WithoutArgs, wantWithout) || j.Incomplete != 0 || j.Unjoined != 0 {
		t.Errorf("join = %+v, want 4 of 6 kernels with args and %v without", j, wantWithout)
	}
	if p := j.Producer; p == nil || p.Recorded != 6 || p.NestedCaptured != 3 || p.NestedAbsent != 1 {
		t.Errorf("producer %+v, want 6 recorded, 3 nested captured, 1 nested absent", p)
	}
	for _, rec := range result.Activities {
		if rec.Correlation != 402 {
			continue
		}
		b, err := rec.Args.Bytes()
		if err != nil {
			t.Fatal(err)
		}
		if want := argsImage()[:24]; !bytes.Equal(b[:24], want) {
			t.Errorf("correlation 402 scalars = %x, want %x", b[:24], want)
		}
	}
}

// TestCaptureArgsQueueFullEndToEnd reads a capture whose args queue of eight
// slots filled: the launches it had no room for are kernels without
// arguments for that reason, those past its drop list too are no_record,
// and with and without arguments still account for every kernel. The size
// comes from --args-queue; the receipt and the capability record agree.
func TestCaptureArgsQueueFullEndToEnd(t *testing.T) {
	target := stubAgentTarget(t)
	result, err := runCapture(t.Context(), captureOptions{
		command:      []string{target, "args-queue"},
		Env:          []string{"PATH=" + os.Getenv("PATH")},
		NoInject:     true,
		Args:         true,
		Budgets:      map[string]string{"CUDAPROF_ARGS_QUEUE": "8"},
		Stdout:       io.Discard,
		DrainTimeout: time.Second,
	})
	if err != nil {
		t.Fatal(err)
	}
	if k := result.NativeKnobs["CUDAPROF_ARGS_QUEUE"]; k.Value != "8" || k.Source != "flag" || len(result.NativeKnobMismatch) != 0 {
		t.Errorf("receipt CUDAPROF_ARGS_QUEUE = %+v, mismatches %q; want 8 from the flag and none", k, result.NativeKnobMismatch)
	}
	j := result.Args
	if j == nil {
		t.Fatalf("capture with --args reports no args (capture error %q)", result.CaptureError)
	}
	var without uint64
	for _, n := range j.WithoutArgs {
		without += n
	}
	wantWithout := map[string]uint64{"queue_full": 9, "no_record": 3}
	if j.Kernels != 20 || j.WithArgs != 8 || j.WithArgs+without != j.Kernels || !reflect.DeepEqual(j.WithoutArgs, wantWithout) || j.Incomplete != 0 || j.Unjoined != 0 {
		t.Errorf("join = %+v, want 8 of 20 kernels with args and %v without", j, wantWithout)
	}
	p := j.Producer
	if p == nil || p.Absent["queue_full"] != 12 || p.QueueFullUnlisted != 3 || p.Queue != 8 || p.Recorded+p.CaptureBound+p.Absent["queue_full"] != p.Launches {
		t.Errorf("producer %+v, want 12 queue_full of which 3 unlisted, in a queue of 8", p)
	}
	if note := argsNote(j); !strings.Contains(note, "9 queue_full") || !strings.Contains(note, "12 launch(es) the args queue of 8 had no room for") {
		t.Errorf("args note %q does not name the queue_full launches", note)
	}
}
