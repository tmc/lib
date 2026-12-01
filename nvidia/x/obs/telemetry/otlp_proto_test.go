package telemetry

import (
	"bytes"
	"encoding/binary"
	"testing"
)

func c2Gauge() Reading {
	return Reading{Name: "power_milliwatts", Unit: "milliwatts", DeviceUUID: "GPU-a", Evidence: EvidenceMeasured, IsInt: true, IntValue: 12500, TimestampUnix: 100}
}

func protoTestField(t *testing.T, b []byte, field, wire int) [][]byte {
	t.Helper()
	var values [][]byte
	if err := walkProto(b, func(n, w int, v []byte) error {
		if n == field {
			if w != wire {
				t.Fatalf("field %d wire=%d want %d", field, w, wire)
			}
			values = append(values, v)
		}
		return nil
	}); err != nil {
		t.Fatal(err)
	}
	return values
}

func protoTestOne(t *testing.T, b []byte, field, wire int) []byte {
	t.Helper()
	v := protoTestField(t, b, field, wire)
	if len(v) != 1 {
		t.Fatalf("field %d has %d values", field, len(v))
	}
	return v[0]
}

func TestMarshalOTLPMetricsProto(t *testing.T) {
	counter := c2Gauge()
	counter.Name, counter.Unit, counter.IntValue = "total_energy_millijoules", "millijoules", 9007199254740993
	b, err := MarshalOTLPMetricsProto([]Reading{c2Gauge(), counter}, ExportOptions{HasCounterStart: true, CounterStartUnixNanos: 10}, map[string]K8sAttribution{"GPU-a": {PodUID: c2PodUID, PodName: "pod", Namespace: "ns", Container: "app", Node: "node"}})
	if err != nil {
		t.Fatal(err)
	}
	rm := protoTestOne(t, b, 1, 2)
	res := protoTestOne(t, rm, 1, 2)
	scope := protoTestOne(t, rm, 2, 2)
	ms := protoTestField(t, scope, 2, 2)
	if len(ms) != 2 {
		t.Fatalf("metrics=%d", len(ms))
	}
	gauge := protoTestOne(t, ms[0], 5, 2)
	gp := protoTestOne(t, gauge, 1, 2)
	if got := binary.LittleEndian.Uint64(protoTestOne(t, gp, 6, 1)); got != 12500 {
		t.Fatalf("gauge=%d", got)
	}
	sum := protoTestOne(t, ms[1], 7, 2)
	if !bytes.Equal(protoTestOne(t, sum, 2, 0), []byte{2}) || !bytes.Equal(protoTestOne(t, sum, 3, 0), []byte{1}) {
		t.Fatal("non-cumulative or non-monotonic sum")
	}
	point := protoTestOne(t, sum, 1, 2)
	if got := binary.LittleEndian.Uint64(protoTestOne(t, point, 6, 1)); got != uint64(counter.IntValue) {
		t.Fatalf("counter=%d", got)
	}
	for _, entry := range []struct {
		payload []byte
		field   int
	}{{res, 1}, {point, 7}} {
		values := map[string]string{}
		for _, attr := range protoTestField(t, entry.payload, entry.field, 2) {
			key := string(protoTestOne(t, attr, 1, 2))
			if key == "gpu.uuid" || len(key) >= 4 && key[:4] == "k8s." {
				values[key] = string(protoTestOne(t, protoTestOne(t, attr, 2, 2), 1, 2))
			}
		}
		for k, v := range map[string]string{"gpu.uuid": "GPU-a", "k8s.pod.uid": c2PodUID, "k8s.pod.name": "pod", "k8s.namespace.name": "ns", "k8s.container.name": "app", "k8s.node.name": "node"} {
			if values[k] != v {
				t.Errorf("%s=%q want %q", k, values[k], v)
			}
		}
	}
}

func TestMarshalOTLPLogsProto(t *testing.T) {
	reading := Reading{Name: MetricXIDEvent, Unit: "code", DeviceUUID: "GPU-a", Evidence: EvidenceMeasured, IsInt: true, IntValue: 43, TimestampUnix: 1000}
	b, err := MarshalOTLPLogsProto([]Reading{reading}, ExportOptions{})
	if err != nil {
		t.Fatal(err)
	}
	record := protoTestOne(t, protoTestOne(t, protoTestOne(t, b, 1, 2), 2, 2), 2, 2)
	list := protoTestOne(t, protoTestOne(t, record, 5, 2), 6, 2)
	for _, attr := range protoTestField(t, list, 1, 2) {
		if string(protoTestOne(t, attr, 1, 2)) == "value_uint64" && string(protoTestOne(t, protoTestOne(t, attr, 2, 2), 1, 2)) == "43" {
			return
		}
	}
	t.Fatal("XID code missing")
}
