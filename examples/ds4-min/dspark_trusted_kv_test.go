package main

import (
	"bytes"
	"testing"
)

func TestDSparkTrustedCaptureIdentity(t *testing.T) {
	j, err := newDSparkFeatureJournal(2, 1)
	if err != nil {
		t.Fatal(err)
	}
	appendCapture := func(j *dsparkFeatureJournal, pos, token int) dsparkFeatureRow {
		t.Helper()
		if err := j.appendCapture(pos, token, j.epoch, true); err != nil {
			t.Fatal(err)
		}
		row, err := j.row(pos, j.epoch)
		if err != nil {
			t.Fatal(err)
		}
		if row.capture == nil {
			t.Fatal("missing capture identity")
		}
		return row
	}
	first := appendCapture(j, 0, 4)
	snapshot := j.clone()
	next := appendCapture(j, 1, 5)
	appendCapture(j, 2, 6)
	restored := snapshot.clone()
	row, err := restored.row(0, restored.epoch)
	if err != nil || row != first {
		t.Fatalf("restored row = %+v, %v, want %+v", row, err, first)
	}
	replayed := appendCapture(restored, 1, 5)
	if replayed.prefix != next.prefix || replayed.capture == next.capture {
		t.Fatal("same token prefix did not get a new identity on replay")
	}
}

func TestDSparkTrustedCapturePortableCodec(t *testing.T) {
	v, position, generation := supportCodecFixture(t, true, false)
	var baseline, stamped bytes.Buffer
	if err := writeDSparkSupport(&baseline, v, position, generation); err != nil {
		t.Fatal(err)
	}
	v.journal.rows[0].capture = new(dsparkFeatureCapture)
	if err := writeDSparkSupport(&stamped, v, position, generation); err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(baseline.Bytes(), stamped.Bytes()) {
		t.Fatal("portable encoding changed with a process-local capture")
	}
	got, err := readDSparkSupport(stamped.Bytes(), v, position, generation)
	if err != nil {
		t.Fatal(err)
	}
	row, err := got.journal.row(0, got.journal.epoch)
	if err != nil || row.capture != nil || row.prefix != v.journal.rows[0].prefix {
		t.Fatalf("portable row = %+v, %v", row, err)
	}
}

func TestDSparkTrustedCaptureOptIn(t *testing.T) {
	j, err := newDSparkFeatureJournal(2, 1)
	if err != nil {
		t.Fatal(err)
	}
	for pos, identify := range []bool{true, false, false} {
		if err := j.appendCapture(pos, pos, j.epoch, identify); err != nil {
			t.Fatal(err)
		}
		row, err := j.row(pos, j.epoch)
		if err != nil || (row.capture != nil) != identify {
			t.Fatalf("position %d: capture identity = %v, error = %v", pos, row.capture, err)
		}
	}
}
