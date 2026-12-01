package telemetry

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"maps"
	"math"
	"slices"
	"strconv"
)

func protoBytes(b []byte, field int, value []byte) []byte {
	b = binary.AppendUvarint(b, uint64(field<<3|2))
	b = binary.AppendUvarint(b, uint64(len(value)))
	return append(b, value...)
}

func walkProto(b []byte, visit func(field, wire int, value []byte) error) error {
	for len(b) > 0 {
		key, n := binary.Uvarint(b)
		if n <= 0 || key>>3 == 0 || key>>3 >= 1<<29 {
			return fmt.Errorf("invalid protobuf field")
		}
		b = b[n:]
		wire := int(key & 7)
		var length int
		switch wire {
		case 0:
			_, length = binary.Uvarint(b)
		case 1:
			length = 8
		case 2:
			size, m := binary.Uvarint(b)
			if m <= 0 || size > uint64(len(b)-m) {
				return io.ErrUnexpectedEOF
			}
			b = b[m:]
			length = int(size)
		case 5:
			length = 4
		default:
			return fmt.Errorf("unsupported protobuf wire type %d", wire)
		}
		if length < 0 || length > len(b) || (wire == 0 && length == 0) {
			return io.ErrUnexpectedEOF
		}
		if err := visit(int(key>>3), wire, b[:length]); err != nil {
			return err
		}
		b = b[length:]
	}
	return nil
}

type protoField struct {
	number   int
	encoding string
	message  protoMessage
}

type protoMessage map[string]protoField

var (
	protoAny = protoMessage{
		"stringValue": {1, "string", nil}, "boolValue": {2, "bool", nil}, "intValue": {3, "varint", nil},
	}
	protoAttribute = protoMessage{
		"key": {1, "string", nil}, "value": {2, "message", protoAny},
	}
	protoResource    = protoMessage{"attributes": {1, "message", protoAttribute}}
	protoScope       = protoMessage{"name": {1, "string", nil}}
	protoNumberPoint = protoMessage{
		"attributes": {7, "message", protoAttribute}, "startTimeUnixNano": {2, "fixed", nil},
		"timeUnixNano": {3, "fixed", nil}, "asDouble": {4, "double", nil}, "asInt": {6, "fixed", nil},
	}
	protoMetric = protoMessage{
		"name": {1, "string", nil}, "unit": {3, "string", nil},
		"gauge": {5, "message", protoMessage{"dataPoints": {1, "message", protoNumberPoint}}},
		"sum":   {7, "message", protoMessage{"dataPoints": {1, "message", protoNumberPoint}, "aggregationTemporality": {2, "varint", nil}, "isMonotonic": {3, "bool", nil}}},
	}
	protoMetrics = protoMessage{"resourceMetrics": {1, "message", protoMessage{
		"resource":     {1, "message", protoResource},
		"scopeMetrics": {2, "message", protoMessage{"scope": {1, "message", protoScope}, "metrics": {2, "message", protoMetric}}},
	}}}
	protoLogs = protoMessage{"resourceLogs": {1, "message", protoMessage{
		"resource": {1, "message", protoResource},
		"scopeLogs": {2, "message", protoMessage{"scope": {1, "message", protoScope}, "logRecords": {2, "message", protoMessage{
			"timeUnixNano": {1, "fixed", nil}, "observedTimeUnixNano": {11, "fixed", nil},
			"attributes": {6, "message", protoAttribute}, "body": {5, "message", protoAny},
		}}}},
	}}}
)

func init() {
	protoAny["arrayValue"] = protoField{5, "message", protoMessage{"values": {1, "message", protoAny}}}
	protoAny["kvlistValue"] = protoField{6, "message", protoMessage{"values": {1, "message", protoAttribute}}}
}

// MarshalOTLPMetricsProto encodes OTLP gauges and cumulative monotonic sums.
// Optional GPU metadata is keyed by device UUID.
func MarshalOTLPMetricsProto(readings []Reading, o ExportOptions, attribution ...map[string]K8sAttribution) ([]byte, error) {
	if len(o.HistogramBindings) != 0 {
		return nil, fmt.Errorf("otlp protobuf: histogram bindings unsupported")
	}
	return marshalOTLPProto(readings, o, attribution, writeScalarOTLPMetrics, protoMetrics)
}

// MarshalOTLPLogsProto encodes OTLP diagnostic logs, including XID events.
// Optional GPU metadata is keyed by device UUID.
func MarshalOTLPLogsProto(readings []Reading, o ExportOptions, attribution ...map[string]K8sAttribution) ([]byte, error) {
	return marshalOTLPProto(readings, o, attribution, WriteOTLPLogs, protoLogs)
}

func marshalOTLPProto(readings []Reading, o ExportOptions, attribution []map[string]K8sAttribution, project func(io.Writer, []Reading, ExportOptions) error, schema protoMessage) ([]byte, error) {
	if len(attribution) > 1 {
		return nil, fmt.Errorf("otlp protobuf: multiple attribution maps")
	}
	// Reuse the existing admission, scalar precision, and resource grouping.
	var buf bytes.Buffer
	if err := project(&buf, readings, o); err != nil {
		return nil, err
	}
	d := json.NewDecoder(&buf)
	d.UseNumber()
	var object map[string]any
	if err := d.Decode(&object); err != nil {
		return nil, err
	}
	var lookup map[string]K8sAttribution
	if len(attribution) == 1 {
		lookup = attribution[0]
	}
	b, err := encodeProtoMessage(object, schema, lookup)
	if err != nil {
		return nil, err
	}
	_, limit, err := exportLimits(o)
	if err != nil {
		return nil, err
	}
	if len(b) > limit {
		return nil, fmt.Errorf("otlp protobuf: byte limit")
	}
	return b, nil
}

func encodeProtoMessage(object map[string]any, schema protoMessage, attribution map[string]K8sAttribution) ([]byte, error) {
	var b []byte
	// A device allocation establishes pod identity for device-scoped points.
	// Process-scoped points need the process ownership already admitted by
	// the entity exporter before adding the allocation's pod names.
	if resource, ok := object["resource"].(map[string]any); ok {
		attrs, _ := resource["attributes"].([]any)
		if protoAttrText(attrs, "nvtelemetry.observation.scope") == "process" {
			uuid := protoAttrText(attrs, "nvtelemetry.device.uuid")
			a := attribution[uuid]
			uid := podUID(protoAttrText(attrs, "nvtelemetry.owner.pod_uid"))
			cid := runtimeID(protoAttrText(attrs, "nvtelemetry.owner.container_id"))
			attribution = nil
			if uid != "" && uid == a.PodUID && cid != "" && cid == a.ContainerID {
				attribution = map[string]K8sAttribution{uuid: a}
			}
		}
	}
	for _, key := range slices.Sorted(maps.Keys(object)) {
		f, ok := schema[key]
		if !ok {
			return nil, fmt.Errorf("otlp protobuf: unsupported field %q", key)
		}
		v := object[key]
		if v == nil {
			continue
		}
		values, ok := v.([]any)
		if !ok {
			values = []any{v}
		}
		if key == "attributes" {
			values = appendK8sProtoAttributes(values, attribution)
		}
		for _, value := range values {
			var err error
			b, err = f.append(b, value, attribution)
			if err != nil {
				return nil, fmt.Errorf("otlp protobuf: %s: %w", key, err)
			}
		}
	}
	return b, nil
}

func (f protoField) append(b []byte, value any, attribution map[string]K8sAttribution) ([]byte, error) {
	switch f.encoding {
	case "message":
		p, err := encodeProtoMessage(value.(map[string]any), f.message, attribution)
		if err != nil {
			return nil, err
		}
		return protoBytes(b, f.number, p), nil
	case "string":
		return protoBytes(b, f.number, []byte(value.(string))), nil
	case "bool":
		if value.(bool) {
			return binary.AppendUvarint(binary.AppendUvarint(b, uint64(f.number<<3)), 1), nil
		}
		return binary.AppendUvarint(binary.AppendUvarint(b, uint64(f.number<<3)), 0), nil
	case "double":
		n, err := value.(json.Number).Float64()
		if err != nil {
			return nil, err
		}
		return binary.LittleEndian.AppendUint64(binary.AppendUvarint(b, uint64(f.number<<3|1)), math.Float64bits(n)), nil
	default:
		n, err := strconv.ParseInt(fmt.Sprint(value), 10, 64)
		if err != nil {
			return nil, err
		}
		if f.encoding == "fixed" {
			return binary.LittleEndian.AppendUint64(binary.AppendUvarint(b, uint64(f.number<<3|1)), uint64(n)), nil
		}
		return binary.AppendUvarint(binary.AppendUvarint(b, uint64(f.number<<3)), uint64(n)), nil
	}
}

func protoAttrText(values []any, key string) string {
	for _, raw := range values {
		kv := raw.(map[string]any)
		if kv["key"] == key {
			s, _ := kv["value"].(map[string]any)["stringValue"].(string)
			return s
		}
	}
	return ""
}

func appendK8sProtoAttributes(values []any, lookup map[string]K8sAttribution) []any {
	uuid := protoAttrText(values, "nvtelemetry.device.uuid")
	if uuid == "" {
		return values
	}
	a := lookup[uuid]
	for _, pair := range [][2]string{
		{"gpu.uuid", uuid}, {"k8s.pod.uid", a.PodUID}, {"k8s.pod.name", a.PodName}, {"k8s.namespace.name", a.Namespace},
		{"k8s.container.name", a.Container}, {"k8s.node.name", a.Node}, {"container.id", a.ContainerID},
	} {
		if pair[1] != "" && exportText(pair[1]) {
			values = append(values, map[string]any{"key": pair[0], "value": map[string]any{"stringValue": pair[1]}})
		}
	}
	return values
}

func validateProtoDelivery(b []byte, limit int, logs bool) error {
	count := 0
	walk := func(b []byte, field int, visit func([]byte) error) error {
		return walkProto(b, func(n, w int, v []byte) error {
			if n != field {
				return nil
			}
			if w != 2 {
				return fmt.Errorf("telemetry delivery: invalid protobuf batch")
			}
			return visit(v)
		})
	}
	point := func(p []byte) error {
		count++
		if count > limit || len(p) == 0 {
			return fmt.Errorf("telemetry delivery: protobuf point limit or empty point")
		}
		return walkProto(p, func(int, int, []byte) error { return nil })
	}
	err := walk(b, 1, func(resource []byte) error {
		return walk(resource, 2, func(scope []byte) error {
			return walk(scope, 2, func(item []byte) error {
				if logs {
					return point(item)
				}
				kinds := 0
				err := walkProto(item, func(n, w int, v []byte) error {
					if n != 5 && n != 7 {
						return nil
					}
					if w != 2 || kinds != 0 {
						return fmt.Errorf("telemetry delivery: invalid protobuf metric kind")
					}
					kinds++
					before := count
					if err := walk(v, 1, point); err != nil {
						return err
					}
					if before == count {
						return fmt.Errorf("telemetry delivery: empty protobuf metric")
					}
					return nil
				})
				if err == nil && kinds == 0 {
					return fmt.Errorf("telemetry delivery: missing protobuf metric kind")
				}
				return err
			})
		})
	})
	if err == nil && count == 0 {
		return fmt.Errorf("telemetry delivery: empty protobuf batch")
	}
	return err
}

func deliveryProtoResponse(b []byte) (partial bool, rejected uint64, valid bool) {
	var seenPartial bool
	err := walkProto(b, func(n, w int, v []byte) error {
		if n != 1 {
			return nil
		}
		if w != 2 || seenPartial {
			return fmt.Errorf("invalid protobuf partial success")
		}
		seenPartial = true
		var seenCount, seenMessage bool
		return walkProto(v, func(n, w int, v []byte) error {
			if n == 2 {
				if w != 2 || seenMessage {
					return fmt.Errorf("invalid protobuf partial success message")
				}
				seenMessage = true
				partial = partial || len(v) > 0
				return nil
			}
			if n != 1 {
				return nil
			}
			if w != 0 || seenCount {
				return fmt.Errorf("invalid protobuf rejected count")
			}
			seenCount = true
			rejected, _ = binary.Uvarint(v)
			if rejected > math.MaxInt64 {
				return fmt.Errorf("negative protobuf rejected count")
			}
			return nil
		})
	})
	return partial || rejected != 0, rejected, err == nil
}
