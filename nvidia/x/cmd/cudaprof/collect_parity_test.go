package main

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/obs/telemetry"
)

const parityDD = `{"series":[{"metric":"gpu.power.usage","gpu_uuid":"GPU-fixture","value":35000},{"metric":"gpu.clock.throttle_reasons.sw_power_cap","tags":["gpu_uuid:GPU-fixture"],"points":[[1,1]]},{"metric":"gpu.errors.xid","gpu_uuid":"GPU-fixture","value":43}]}`

const parityProm = `DCGM_FI_DEV_POWER_USAGE{UUID="GPU-fixture"} 35
DCGM_FI_DEV_CLOCKS_EVENT_REASONS{UUID="GPU-fixture"} 4
DCGM_FI_DEV_XID_ERRORS{UUID="GPU-fixture"} 43
`

func parityFixture(t *testing.T) string {
	t.Helper()
	const gpu = "GPU-fixture"
	o := telemetry.ExportOptions{}
	var b bytes.Buffer
	if err := telemetry.WriteOTLPMetrics(&b, []telemetry.Reading{
		{Name: telemetry.MetricPowerUsageMW, Unit: "milliwatts", DeviceUUID: gpu, Evidence: telemetry.EvidenceMeasured, IsInt: true, IntValue: 35000, TimestampUnix: 10},
	}, o); err != nil {
		t.Fatal(err)
	}
	b.WriteByte('\n')
	if err := telemetry.WriteOTLPLogs(&b, []telemetry.Reading{
		{Name: telemetry.MetricXIDEvent, Unit: "code", DeviceUUID: gpu, Evidence: telemetry.EvidenceMeasured, IsInt: true, IntValue: 43, TimestampUnix: 10},
		{Name: telemetry.MetricThrottleReasons, Unit: "bitmask", DeviceUUID: gpu, Evidence: telemetry.EvidenceMeasured, IsInt: true, IntValue: 4, TimestampUnix: 10},
	}, o); err != nil {
		t.Fatal(err)
	}
	return b.String()
}

func parityTestExit(err error) int {
	if err == nil {
		return 0
	}
	var e *exitCodeError
	if errors.As(err, &e) {
		return e.Code
	}
	return -1
}

func TestCollectParity(t *testing.T) {
	obs := parityFixture(t)
	attr := func(key, value string) string {
		return fmt.Sprintf(`{"key":%q,"value":{"stringValue":%q}}`, key, value)
	}
	k8s := strings.Join([]string{attr("gpu.uuid", "GPU-fixture"), attr("k8s.pod.uid", "uid"), attr("k8s.pod.name", "pod"), attr("k8s.namespace.name", "ns"), attr("k8s.container.name", "container"), attr("k8s.node.name", "node")}, ",")
	insert := func(values string) string {
		return strings.Replace(obs, `"resource":{"attributes":[`, `"resource":{"attributes":[`+values+",", 1)
	}
	for _, tc := range []struct {
		name, observed, reference string
		exit                      int
		missing, unsupported      int
	}{
		{"datadog", obs, parityDD, 0, 0, 0},
		{"dcgm", obs, parityProm, 0, 0, 0},
		{"attributed", insert(k8s), parityProm, 0, 0, 0},
		{"unallocated", insert(attr("gpu.allocation.state", "unallocated")), parityProm, 0, 0, 0},
		{"unsupported", obs + "\n" + `{"capabilities":[{"gpu_uuid":"GPU-fixture","metric":"ecc_uncorrected_errors","status":"unsupported_on_hw"},{"gpu_uuid":"GPU-fixture","metric":"nvlink_dl_replay_errors","status":"unsupported_on_hw"}]}`,
			parityProm + "DCGM_FI_DEV_ECC_DBE_AGG_TOTAL{UUID=\"GPU-fixture\"} 0\nDCGM_FI_DEV_NVLINK_REPLAY_ERROR_COUNT_TOTAL{UUID=\"GPU-fixture\"} 0\n", 0, 0, 2},
		{"missing", obs, parityProm + "DCGM_FI_DEV_GPU_TEMP{UUID=\"GPU-fixture\"} 30\n", 1, 1, 0},
		{"value", obs, strings.Replace(parityProm, "} 35", "} 45", 1), 1, 0, 0},
		{"wrong-throttle", obs, strings.Replace(parityProm, "} 4\n", "} 8\n", 1), 1, 1, 0},
		{"wrong-xid", obs, strings.Replace(parityProm, "} 43", "} 44", 1), 1, 1, 0},
		{"extra-xid", obs, strings.Replace(parityProm, "DCGM_FI_DEV_XID_ERRORS{UUID=\"GPU-fixture\"} 43\n", "", 1), 1, 0, 0},
		{"missing-uid", insert(strings.Replace(k8s, attr("k8s.pod.uid", "uid")+",", "", 1)), parityProm, 1, 0, 0},
		{"unknown-reference", obs, "unrelated_metric 0\n", 2, 0, 0},
	} {
		t.Run(tc.name, func(t *testing.T) {
			dir := t.TempDir()
			op, rp := filepath.Join(dir, "otlp"), filepath.Join(dir, "reference")
			writeParityFixture(t, op, tc.observed)
			writeParityFixture(t, rp, tc.reference)
			var out bytes.Buffer
			args := []string{"-otlp", op, "-ref", rp}
			err := collectParity(args, &out, &out)
			if code := parityTestExit(err); code != tc.exit {
				t.Fatalf("exit=%d want %d (%v)\n%s", code, tc.exit, err, &out)
			}
			if tc.exit == 2 {
				return
			}
			var r parityReceipt
			if err := json.Unmarshal(out.Bytes(), &r); err != nil {
				t.Fatal(err)
			}
			missing, unsupported := 0, 0
			for _, f := range r.Families {
				missing += len(f.Missing)
				unsupported += len(f.Unsupported)
			}
			if missing != tc.missing || unsupported != tc.unsupported {
				t.Fatalf("missing=%d unsupported=%d\n%s", missing, unsupported, &out)
			}
		})
	}
}

func writeParityFixture(t *testing.T, path, data string) {
	t.Helper()
	if err := os.WriteFile(path, []byte(data), 0600); err != nil {
		t.Fatal(err)
	}
}

func abbaFixture(cupti bool, a, b float64) string {
	return fmt.Sprintf(`{"provenance":{"gpu_sm":"sm_121","driver":"fixture","cuda":"fixture","workload":"fixture","metric":"latency"},"cupti_injection_ok":%t,"blocks":[{"a1_ms":100,"b1_ms":%g,"b2_ms":%g,"a2_ms":100},{"a1_ms":%g,"b1_ms":%g,"b2_ms":%g,"a2_ms":%g}]}`, cupti, b, b, a, b, b, a)
}

func TestABBA(t *testing.T) {
	for _, tc := range []struct {
		name, input string
		code        int
	}{
		{"pass", abbaFixture(true, 100, 100.2), 0},
		{"cap", abbaFixture(true, 100, 101), 1},
		{"cupti", abbaFixture(false, 100, 100), 1},
		{"bimodal", abbaFixture(true, 120, 130), 3},
		{"under-split-threshold", abbaFixture(true, 101, 99), 0},
		{"unknown", strings.Replace(abbaFixture(true, 100, 100), `"a1_ms":100`, `"unknown":1,"a1_ms":100`, 1), 2},
		{"zero", abbaFixture(true, 100, 0), 2},
		{"duplicate-cupti", strings.Replace(abbaFixture(true, 100, 100), `"cupti_injection_ok":true`, `"cupti_injection_ok":false,"cupti_injection_ok":true`, 1), 2},
	} {
		t.Run(tc.name, func(t *testing.T) {
			dir := t.TempDir()
			op, rp, mp := filepath.Join(dir, "otlp"), filepath.Join(dir, "ref"), filepath.Join(dir, "abba")
			writeParityFixture(t, op, parityFixture(t))
			writeParityFixture(t, rp, parityProm)
			writeParityFixture(t, mp, tc.input)
			var out bytes.Buffer
			err := collectParity([]string{"-otlp", op, "-ref", rp, "-abba-manifest", mp}, &out, &out)
			if code := parityTestExit(err); code != tc.code {
				t.Fatalf("exit=%d want=%d: %v\n%s", code, tc.code, err, &out)
			}
		})
	}
}

func TestCollectParityMarkdownExclusive(t *testing.T) {
	dir := t.TempDir()
	op, rp, mp := filepath.Join(dir, "otlp"), filepath.Join(dir, "ref"), filepath.Join(dir, "receipt.md")
	writeParityFixture(t, op, parityFixture(t))
	writeParityFixture(t, rp, parityProm)
	var out bytes.Buffer
	args := []string{"-otlp", op, "-ref", rp, "-markdown", mp}
	if err := collectParity(args, &out, &out); err != nil {
		t.Fatal(err)
	}
	before, err := os.ReadFile(mp)
	if err != nil || !bytes.Contains(before, []byte("Collector parity — PASS")) {
		t.Fatalf("first receipt: %q %v", before, err)
	}
	err = collectParity(args, &out, &out)
	if parityTestExit(err) != 2 || !strings.Contains(err.Error(), "file exists") {
		t.Fatalf("second write: %v", err)
	}
	after, err := os.ReadFile(mp)
	if err != nil || !bytes.Equal(before, after) {
		t.Fatalf("existing receipt changed: %v", err)
	}
}

func Example_evaluateABBA() {
	result, err := evaluateABBA([]byte(abbaFixture(true, 100, 100.2)), 0.5)
	if err != nil {
		panic(err)
	}
	fmt.Printf("%s %.1f%%\n", result.Verdict, result.Median)
	// Output: PASS 0.2%
}

func TestCollectParityFamilies(t *testing.T) {
	// Equivalent exporter values exercise the unit scales and series joins.
	const attrs = `[{"key":"gpu.uuid","value":{"stringValue":"GPU-fixture"}},{"key":"k8s.pod.uid","value":{"stringValue":"uid"}},{"key":"k8s.pod.name","value":{"stringValue":"pod"}},{"key":"k8s.namespace.name","value":{"stringValue":"ns"}},{"key":"k8s.container.name","value":{"stringValue":"app"}},{"key":"k8s.node.name","value":{"stringValue":"node"}},{"key":"process.pid","value":{"intValue":"42"}}]`
	const points = `{"resourceMetrics":[{"resource":{"attributes":%s},"scopeMetrics":[{"metrics":[%s]}]}]}`
	rows := []struct {
		name, unit string
		value      float64
		ref        string
	}{
		{"hw.gpu.utilization", "1", 0.35, `{"metric":"gpu.sm_utilization","value":35}`},
		{"hw.gpu.clock.frequency", "MHz", 1200, `{"metric":"gpu.clock.speed.sm","value":1200}`},
		{"hw.power", "W", 35, `{"metric":"gpu.power.usage","value":35000}`},
		{"hw.temperature", "Cel", 44, `{"metric":"gpu.temperature","value":44}`},
		{"hw.gpu.memory.limit", "By", 800, `{"metric":"gpu.memory.limit","value":800}`},
		{"hw.gpu.memory.usage", "By", 300, `{"metric":"gpu.memory.free","value":500}`},
		{"hw.errors", "{error}", 5, `{"metric":"gpu.errors.ecc.uncorrected.total","value":5}`},
		{"hw.gpu.nvlink.links", "1", 2, `{"metric":"gpu.nvlink.count.active","value":2}`},
		{"hw.gpu.pcie.replays", "1", 2, `{"metric":"gpu.pci.replay_counter","value":2}`},
		{"hw.gpu.process.utilization", "1", 0.22, `{"metric":"gpu.process.sm_active","value":22}`},
	}
	var otlp, ref []string
	for _, row := range rows {
		otlp = append(otlp, fmt.Sprintf(`{"name":%q,"unit":%q,"gauge":{"dataPoints":[{"timeUnixNano":"2","asDouble":%g}]}}`, row.name, row.unit, row.value))
		ref = append(ref, strings.TrimSuffix(row.ref, "}")+`,"tags":["gpu_uuid:GPU-fixture","pid:42"]}`)
	}
	obs, err := parseParityOTLP([]byte(fmt.Sprintf(points, attrs, strings.Join(otlp, ","))))
	if err != nil {
		t.Fatal(err)
	}
	expected, err := parseParityReference([]byte("["+strings.Join(ref, ",")+"]"), "datadog-json")
	if err != nil {
		t.Fatal(err)
	}
	r := compareParity(obs, expected, 0.0001, 0)
	if r.Verdict != "PASS" {
		b, _ := json.Marshal(r)
		t.Fatal(string(b))
	}
	for _, family := range parityFamilies {
		if r.Families[family].Match == 0 {
			t.Errorf("no matches: %s", family)
		}
	}
}
