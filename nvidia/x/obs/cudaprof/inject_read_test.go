package cudaprof_test

import (
	"bytes"
	"encoding/binary"
	"errors"
	"io"
	"os"
	"path/filepath"
	"testing"

	"github.com/google/pprof/profile"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
)

func frame(t *testing.T, sequence, dropped uint64) []byte {
	t.Helper()
	var buf bytes.Buffer
	if err := cudaprof.WriteRecord(&buf, cudaprof.InjectRecord{Kind: cudaprof.KindActivity, Sequence: sequence, Dropped: dropped, Payload: []byte(`{}`)}, cudaprof.InjectLimits{}); err != nil {
		t.Fatal(err)
	}
	return buf.Bytes()
}

func TestCaptureReaderUsesCaptureFormat(t *testing.T) {
	var stream bytes.Buffer
	capture := &cudaprof.Capture{Profile: &profile.Profile{SampleType: []*profile.ValueType{{Type: "gpu_time", Unit: "nanoseconds"}}}, Files: map[string][]byte{"note": []byte("retained")}, CodeUnavailable: map[string]string{"source": "unavailable", "ptx": "unavailable", "cubin": "unavailable", "sass": "unavailable"}}
	if err := cudaprof.Write(&stream, capture); err != nil {
		t.Fatal(err)
	}
	read, err := cudaprof.ReadCapture(&stream, cudaprof.Limits{})
	if err != nil || string(read.Files["note"]) != "retained" {
		t.Fatalf("%v %v", read, err)
	}
	if _, err := cudaprof.ReadCapture(bytes.NewReader(frame(t, 1, 0)), cudaprof.Limits{}); err == nil {
		t.Fatal("wire record accepted as capture")
	}
}

func TestProtocolVersionRejectedWhenUnknown(t *testing.T) {
	b := frame(t, 1, 0)
	binary.BigEndian.PutUint16(b[4:6], cudaprof.WireVersion+1)
	_, err := cudaprof.NewDecoder(bytes.NewReader(b), cudaprof.InjectLimits{}).Next()
	if !errors.Is(err, cudaprof.ErrBadVersion) {
		t.Fatalf("version: %v", err)
	}
}

func TestReaderWireErrorRefusals(t *testing.T) {
	t.Run("bad magic", func(t *testing.T) {
		b := frame(t, 1, 0)
		b[0] ^= 0xff
		_, err := cudaprof.NewDecoder(bytes.NewReader(b), cudaprof.InjectLimits{}).Next()
		if !errors.Is(err, cudaprof.ErrBadMagic) {
			t.Fatalf("magic: %v", err)
		}
	})

	t.Run("duplicate sequence", func(t *testing.T) {
		b := append(frame(t, 1, 0), frame(t, 1, 0)...)
		d := cudaprof.NewDecoder(bytes.NewReader(b), cudaprof.InjectLimits{})
		if _, err := d.Next(); err != nil {
			t.Fatal(err)
		}
		if _, err := d.Next(); !errors.Is(err, cudaprof.ErrDuplicate) {
			t.Fatalf("duplicate: %v", err)
		}
	})

	t.Run("session mismatch", func(t *testing.T) {
		var buf bytes.Buffer
		id1 := cudaprof.InjectIdentity{Process: 10, Generation: 1}
		id1.Session[0] = 1
		id2 := id1
		id2.Session[0] = 2
		if err := cudaprof.WriteRecord(&buf, cudaprof.InjectRecord{Kind: cudaprof.KindActivity, Sequence: 1, Identity: id1, Payload: []byte(`{}`)}, cudaprof.InjectLimits{}); err != nil {
			t.Fatal(err)
		}
		if err := cudaprof.WriteRecord(&buf, cudaprof.InjectRecord{Kind: cudaprof.KindActivity, Sequence: 2, Identity: id2, Payload: []byte(`{}`)}, cudaprof.InjectLimits{}); err != nil {
			t.Fatal(err)
		}
		d := cudaprof.NewDecoder(&buf, cudaprof.InjectLimits{})
		d.ExpectSession(id1.Session)
		if _, err := d.Next(); err != nil {
			t.Fatal(err)
		}
		if _, err := d.Next(); !errors.Is(err, cudaprof.ErrSession) {
			t.Fatalf("session: %v", err)
		}
	})

	t.Run("record limit", func(t *testing.T) {
		b := append(frame(t, 1, 0), frame(t, 2, 0)...)
		d := cudaprof.NewDecoder(bytes.NewReader(b), cudaprof.InjectLimits{MaxRecords: 1})
		if _, err := d.Next(); err != nil {
			t.Fatal(err)
		}
		if _, err := d.Next(); !errors.Is(err, cudaprof.ErrRecordLimit) {
			t.Fatalf("record limit: %v", err)
		}
	})
}

func TestDrainReportsDropsNotSilence(t *testing.T) {
	d := cudaprof.NewDecoder(bytes.NewReader(frame(t, 1, 7)), cudaprof.InjectLimits{})
	r, err := d.Next()
	if err != nil {
		t.Fatal(err)
	}
	if r.Dropped != 7 || d.Stats().Dropped != 7 {
		t.Fatalf("loss hidden: %v %v", r, d.Stats())
	}
	if _, err = d.Next(); err != io.EOF {
		t.Fatal(err)
	}
}

func TestSequenceGapDetected(t *testing.T) {
	d := cudaprof.NewDecoder(bytes.NewReader(append(frame(t, 1, 0), frame(t, 4, 0)...)), cudaprof.InjectLimits{})
	for range 2 {
		if _, err := d.Next(); err != nil {
			t.Fatal(err)
		}
	}
	if d.Stats().Gaps != 2 {
		t.Fatal(d.Stats())
	}
}

func TestInputBoundsAndTornJournal(t *testing.T) {
	b := frame(t, 1, 0)
	for _, n := range []int{1, 79, len(b) - 1} {
		if _, err := cudaprof.NewDecoder(bytes.NewReader(b[:n]), cudaprof.InjectLimits{}).Next(); !errors.Is(err, io.ErrUnexpectedEOF) {
			t.Fatalf("n=%d: %v", n, err)
		}
	}
	if _, err := cudaprof.NewDecoder(bytes.NewReader(b), cudaprof.InjectLimits{MaxPayload: 1}).Next(); !errors.Is(err, cudaprof.ErrOversize) {
		t.Fatal(err)
	}
	path := filepath.Join(t.TempDir(), "journal")
	if err := os.WriteFile(path, append(b, b[:10]...), 0600); err != nil {
		t.Fatal(err)
	}
	recovery, err := cudaprof.ReadJournal(path, cudaprof.InjectLimits{})
	if err != nil || !recovery.Truncated || recovery.Complete || len(recovery.Records) != 1 {
		t.Fatalf("%+v %v", recovery, err)
	}
}

func TestCorrelationIdJoinsLaunchToKernel(t *testing.T) {
	records := []cudaprof.InjectRecord{
		{Kind: cudaprof.KindAPI, Payload: []byte(`{"domain":"driver","callback_id":211,"thread_id":91,"correlation":37}`)},
		{Kind: cudaprof.KindActivity, Payload: []byte(`{"subtype":"kernel","name":"vector","valid":true,"start":3,"end":9,"correlation":37}`)},
	}
	r, err := cudaprof.JoinCorrelations(records)
	if err != nil || len(r.Matched) != 1 || r.Matched[0].HostThreadID != 91 || r.Matched[0].CorrelationID != 37 || r.APIs[0].CallbackID != 211 || r.APIs[0].Domain != "driver" {
		t.Fatalf("%+v %v", r, err)
	}
	duplicate := append(append([]cudaprof.InjectRecord{}, records...), records[0])
	r, err = cudaprof.JoinCorrelations(duplicate)
	if err != nil || len(r.Matched) != 0 || len(r.Ambiguous) != 1 {
		t.Fatalf("%+v %v", r, err)
	}
	records[0].Identity.Process = 1
	if _, err = cudaprof.JoinCorrelations(records); err == nil {
		t.Fatal("cross-process join accepted")
	}
	r, err = cudaprof.JoinCorrelations(records[1:])
	if err != nil || len(r.MissingAPI) != 1 || r.MissingAPI[0] != 37 {
		t.Fatalf("%+v %v", r, err)
	}
}

func TestExternalCorrelationReportsMissingStackAndAmbiguity(t *testing.T) {
	records := []cudaprof.InjectRecord{
		{Kind: cudaprof.KindAPI, Payload: []byte(`{"domain":"runtime","callback_id":0,"thread_id":5,"correlation":8}`)},
		{Kind: cudaprof.KindActivity, Payload: []byte(`{"subtype":"kernel","name":"k","valid":true,"start":1,"end":2,"correlation":8}`)},
		{Kind: cudaprof.KindExternal, Payload: []byte(`{"external_kind":1,"external_id":17,"correlation":8}`)},
	}
	r, err := cudaprof.JoinCorrelations(records)
	if err != nil || len(r.Matched) != 1 || !r.Matched[0].HasExternalID || r.Matched[0].ExternalID != 17 || !r.Matched[0].CallstackMissing {
		t.Fatalf("%+v %v", r, err)
	}
	records = append(records, cudaprof.InjectRecord{Kind: cudaprof.KindExternal, Payload: []byte(`{"external_kind":1,"external_id":18,"correlation":8}`)})
	r, err = cudaprof.JoinCorrelations(records)
	if err != nil || len(r.Matched) != 0 || len(r.Ambiguous) != 1 {
		t.Fatalf("%+v %v", r, err)
	}
}
