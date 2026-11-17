package telemetry_test

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/tracecontract"
	"github.com/tmc/lib/nvidia/x/obs/telemetry"
	"strings"
	"testing"
)

func movementSource() telemetry.WorkloadSource {
	return telemetry.WorkloadSource{Provider: "application", Version: "movement-context-v1", RunID: "run"}
}

func movementDigest(s string) string {
	h := sha256.Sum256([]byte(s))
	return hex.EncodeToString(h[:])
}

func movementFixture() telemetry.MovementContext {
	n := uint64(1<<53 + 1)
	enq, start, done, unc := int64(100), int64(110), int64(200), int64(5)
	return telemetry.MovementContext{
		Version: 1, RunID: "run", Producer: "app", ProducerVersion: "1", ProducerSchema: "app.movement.v1", SourceClass: "imported",
		LossByFamily: map[string]tracecontract.Loss{"cuda_memcpy": {Total: 1}},
		Transfers: []telemetry.MovementTransfer{{
			ID: "t1", Family: "cuda_memcpy", RawSHA256: movementDigest("raw t1"), RequestID: "r1", Attempt: "a1", OpID: 9,
			Source:      telemetry.MovementEndpoint{Entity: "GPU-0", Kind: "device"},
			Destination: telemetry.MovementEndpoint{Entity: "GPU-1", Kind: "device"},
			Direction:   "peer_to_peer", Bytes: &n, Unit: "bytes", State: "completed",
			EnqueueNanos: &enq, StartNanos: &start, CompleteNanos: &done,
			ClockDomain: "monotonic", ClockEpoch: "boot", UncertaintyNS: &unc, TopologyEpoch: "topo",
			Path: telemetry.MovementPath{Mechanism: "nvlink", Basis: "independent_artifact", Evidence: movementDigest("path")},
		}},
	}
}

func TestMovementContextRoundTrip(t *testing.T) {
	var b bytes.Buffer
	c := movementFixture()
	if err := telemetry.WriteMovementContext(&b, c, telemetry.WorkloadLimits{}); err != nil {
		t.Fatal(err)
	}
	e, got, err := telemetry.ReadMovementContext(bytes.NewReader(b.Bytes()), movementSource(), telemetry.WorkloadLimits{})
	if err != nil {
		t.Fatal(err)
	}
	if *got.Transfers[0].Bytes != 1<<53+1 || got.Transfers[0].OpID != 9 || got.Transfers[0].Attempt != "a1" {
		t.Fatalf("exact transfer identity lost: %+v", got.Transfers[0])
	}
	h := sha256.Sum256(b.Bytes())
	if e.RawSHA256 != hex.EncodeToString(h[:]) || !bytes.Equal(e.Raw, b.Bytes()) {
		t.Fatal("raw lineage lost")
	}
	var again bytes.Buffer
	if err := telemetry.WriteMovementContext(&again, got, telemetry.WorkloadLimits{}); err != nil || !bytes.Equal(again.Bytes(), b.Bytes()) {
		t.Fatalf("round trip changed bytes: %v", err)
	}
}

func TestMovementContextRefusals(t *testing.T) {
	var b bytes.Buffer
	if err := telemetry.WriteMovementContext(&b, movementFixture(), telemetry.WorkloadLimits{}); err != nil {
		t.Fatal(err)
	}
	good := b.String()
	if _, _, err := telemetry.ReadMovementContext(strings.NewReader(good), movementSource(), telemetry.WorkloadLimits{}); err != nil {
		t.Fatalf("control fixture refused: %v", err)
	}
	raw := []struct {
		name, data string
	}{
		{"future version", strings.Replace(good, `"version":1`, `"version":2`, 1)},
		{"duplicate key", strings.Replace(good, `"run_id":"run"`, `"run_id":"run","run_id":"run"`, 1)},
		{"unknown field", strings.Replace(good, `"run_id":"run"`, `"run_id":"run","extra":1`, 1)},
		{"fractional bytes", strings.Replace(good, `"bytes":9007199254740993`, `"bytes":1.5`, 1)},
		{"negative bytes", strings.Replace(good, `"bytes":9007199254740993`, `"bytes":-1`, 1)},
		{"scaled unit", strings.Replace(good, `"unit":"bytes"`, `"unit":"KiB"`, 1)},
		{"trailing", good + "{}"},
	}
	for _, tt := range raw {
		if tt.data == good {
			t.Fatalf("%s mutation did not apply", tt.name)
		}
		if _, _, err := telemetry.ReadMovementContext(strings.NewReader(tt.data), movementSource(), telemetry.WorkloadLimits{}); err == nil {
			t.Errorf("%s accepted", tt.name)
		}
	}
	mutations := []struct {
		name string
		edit func(*telemetry.MovementContext)
	}{
		{"duplicate transfer", func(c *telemetry.MovementContext) { c.Transfers = append(c.Transfers, c.Transfers[0]) }},
		{"missing raw lineage", func(c *telemetry.MovementContext) { c.Transfers[0].RawSHA256 = "" }},
		{"missing family", func(c *telemetry.MovementContext) { c.Transfers[0].Family = "" }},
		{"attempt without request", func(c *telemetry.MovementContext) { c.Transfers[0].RequestID = "" }},
		{"completion without completed state", func(c *telemetry.MovementContext) { c.Transfers[0].State = "enqueued" }},
		{"completed without completion time", func(c *telemetry.MovementContext) { c.Transfers[0].CompleteNanos = nil }},
		{"unordered time", func(c *telemetry.MovementContext) { v := int64(300); c.Transfers[0].StartNanos = &v }},
		{"times without clock", func(c *telemetry.MovementContext) { c.Transfers[0].ClockEpoch = "" }},
		{"bytes without unit", func(c *telemetry.MovementContext) { c.Transfers[0].Unit = "" }},
		{"progress beyond bytes", func(c *telemetry.MovementContext) {
			p, n := uint64(1<<60), int64(150)
			c.Transfers[0].ProgressBytes, c.Transfers[0].ProgressNanos = &p, &n
		}},
		{"path without evidence", func(c *telemetry.MovementContext) { c.Transfers[0].Path.Evidence = "" }},
		{"unknown path with evidence", func(c *telemetry.MovementContext) { c.Transfers[0].Path.Mechanism = "unknown" }},
		{"invented mechanism", func(c *telemetry.MovementContext) { c.Transfers[0].Path.Mechanism = "vclock" }},
		{"endpoint kind", func(c *telemetry.MovementContext) { c.Transfers[0].Source.Kind = "gpu" }},
		{"direction", func(c *telemetry.MovementContext) { c.Transfers[0].Direction = "sideways" }},
		{"source class", func(c *telemetry.MovementContext) { c.SourceClass = "vendor" }},
		{"loss", func(c *telemetry.MovementContext) {
			c.LossByFamily["cuda_memcpy"] = tracecontract.Loss{Total: 1, Dropped: 2}
		}},
		{"null transfers", func(c *telemetry.MovementContext) { c.Transfers = nil }},
		{"loss total below transfers", func(c *telemetry.MovementContext) { c.LossByFamily["cuda_memcpy"] = tracecontract.Loss{} }},
		{"invalid utf-8 id", func(c *telemetry.MovementContext) { c.Transfers[0].ID = "a\xff" }},
	}
	for _, tt := range mutations {
		c := movementFixture()
		tt.edit(&c)
		if err := telemetry.WriteMovementContext(&bytes.Buffer{}, c, telemetry.WorkloadLimits{}); err == nil {
			t.Errorf("%s written", tt.name)
		}
	}
	if _, _, err := telemetry.ReadMovementContext(strings.NewReader(good), telemetry.WorkloadSource{Provider: "application", Version: "operator-context-v1", RunID: "run"}, telemetry.WorkloadLimits{}); err == nil {
		t.Error("wrong source schema accepted")
	}
	if _, _, err := telemetry.ReadMovementContext(strings.NewReader(good), telemetry.WorkloadSource{Provider: "application", Version: "movement-context-v1", RunID: "other"}, telemetry.WorkloadLimits{}); err == nil {
		t.Error("wrong run accepted")
	}
	if err := telemetry.WriteMovementContext(&bytes.Buffer{}, movementFixture(), telemetry.WorkloadLimits{MaxBytes: int64(len(good) - 1)}); err == nil {
		t.Error("byte budget ignored")
	}
}

func TestMovementContextOptionalFieldsStayAbsent(t *testing.T) {
	c := movementFixture()
	tr := &c.Transfers[0]
	tr.Bytes, tr.Unit, tr.RequestID, tr.Attempt, tr.OpID = nil, "", "", "", 0
	tr.State, tr.CompleteNanos = "enqueued", nil
	var b bytes.Buffer
	if err := telemetry.WriteMovementContext(&b, c, telemetry.WorkloadLimits{}); err != nil {
		t.Fatal(err)
	}
	for _, field := range []string{`"bytes"`, `"request_id"`, `"op_id"`, `"complete_nanos"`} {
		if strings.Contains(b.String(), field) {
			t.Errorf("absent %s synthesized", field)
		}
	}
	_, got, err := telemetry.ReadMovementContext(&b, movementSource(), telemetry.WorkloadLimits{})
	if err != nil || got.Transfers[0].Bytes != nil || got.Transfers[0].CompleteNanos != nil {
		t.Fatalf("unreported value became zero: %+v %v", got.Transfers[0], err)
	}
}
