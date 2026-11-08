package ncclinspector

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"strconv"
)

// An OTLPAttribute is one OTLP key-value attribute. The Inspector sends
// every attribute value as an OTLP stringValue.
type OTLPAttribute struct {
	Key   string
	Value string
}

// An OTLPPoint is one gauge data point from an NCCL Inspector OTLP metrics
// export, flattened with its metric and resource.
//
// Attributes holds every data-point attribute in wire order, including ones
// this package does not know. The remaining fields are parsed from the
// attributes the Inspector writes and are zero when the attribute is absent.
// Use [OTLPPoint.Attr] to tell an absent attribute from a zero value.
//
// The Inspector does not export the communicator rank. Points of different
// ranks of one communicator differ in GPU ("GPU%d", the CUDA device ordinal)
// and, across processes, in Node or resource attributes.
type OTLPPoint struct {
	Metric      string // for example "nccl_collective_exec_time_microseconds"
	Description string
	Unit        string
	Scope       string // instrumentation scope name, "nccl-inspector"

	// Resource holds the resource attributes, shared by every point of one
	// resource. Callers must not modify it.
	Resource   []OTLPAttribute
	Attributes []OTLPAttribute

	TimeUnixNano uint64
	Value        float64

	Version  string // "version": "v5.1" aggregated, "v5.2" per operation
	Node     string // "node": host name
	GPU      string // "gpu"
	CommName string // "comm_name"
	CommID   string // "comm_id": communicator hash, per-operation points only
	Ranks    int    // "nranks"
	Nodes    int    // "n_nodes"

	Collective   string // "collective", for example "AllReduce"
	AlgoProto    string // "algo_proto", for example "RING_LL128"
	PointToPoint string // "p2p_operation", for example "Send"

	// MessageSize is the bucket range of an aggregated point
	// ("message_size", for example "1-2MB").
	MessageSize string

	// PerOperation reports whether the point describes one completed
	// operation (NCCL_INSPECTOR_OTEL_VERBOSE=1), identified by Sequence.
	PerOperation bool
	Sequence     uint64 // "coll_sn" or "p2p_sn"
	Bytes        uint64 // "coll_msg_size_bytes" or "p2p_msg_size_bytes"
	Peer         int    // "p2p_peer"
}

// Attr returns the value of the data-point attribute key and whether it is
// present.
func (p *OTLPPoint) Attr(key string) (string, bool) {
	for _, a := range p.Attributes {
		if a.Key == key {
			return a.Value, true
		}
	}
	return "", false
}

// The wire structs follow the OTLP/HTTP JSON encoding of
// ExportMetricsServiceRequest, restricted to the fields the Inspector
// writes (inspector_otel.cc, inspectorOtelAppendBody).
type otlpRequest struct {
	ResourceMetrics []struct {
		Resource *struct {
			Attributes []otlpKeyValue `json:"attributes"`
		} `json:"resource"`
		ScopeMetrics []struct {
			Scope *struct {
				Name string `json:"name"`
			} `json:"scope"`
			Metrics []struct {
				Name        string `json:"name"`
				Description string `json:"description"`
				Unit        string `json:"unit"`
				Gauge       *struct {
					DataPoints []otlpDataPoint `json:"dataPoints"`
				} `json:"gauge"`
			} `json:"metrics"`
		} `json:"scopeMetrics"`
	} `json:"resourceMetrics"`
}

type otlpKeyValue struct {
	Key   string `json:"key"`
	Value *struct {
		StringValue *string `json:"stringValue"`
	} `json:"value"`
}

type otlpDataPoint struct {
	Attributes   []otlpKeyValue `json:"attributes"`
	TimeUnixNano *string        `json:"timeUnixNano"`
	AsDouble     *float64       `json:"asDouble"`
}

// DecodeOTLPMetrics decodes the body of an NCCL Inspector OTLP/HTTP metrics
// export. The Inspector encodes ExportMetricsServiceRequest as JSON
// (Content-Type: application/json); protobuf is not supported.
//
// Decoding accepts exactly the shape the Inspector writes: gauge metrics
// whose data points carry string attributes, a string timeUnixNano and an
// asDouble value. Unknown metric names and attribute keys are kept. Any
// other field, value type or metric kind, a missing value or timestamp, an
// unparsable known attribute, a repeated known attribute, or trailing data
// is an error.
func DecodeOTLPMetrics(body []byte) ([]OTLPPoint, error) {
	var req otlpRequest
	d := json.NewDecoder(bytes.NewReader(body))
	d.DisallowUnknownFields()
	if err := d.Decode(&req); err != nil {
		return nil, fmt.Errorf("decode metrics: %w", err)
	}
	if _, err := d.Token(); err != io.EOF {
		return nil, errors.New("decode metrics: trailing data after request")
	}
	var points []OTLPPoint
	for i, rm := range req.ResourceMetrics {
		var resource []OTLPAttribute
		if rm.Resource != nil {
			var err error
			if resource, err = otlpAttributes(rm.Resource.Attributes); err != nil {
				return nil, fmt.Errorf("decode metrics: resource %d: %w", i, err)
			}
		}
		for _, sm := range rm.ScopeMetrics {
			scope := ""
			if sm.Scope != nil {
				scope = sm.Scope.Name
			}
			for _, m := range sm.Metrics {
				if m.Name == "" {
					return nil, errors.New("decode metrics: metric without name")
				}
				if m.Gauge == nil {
					return nil, fmt.Errorf("decode metrics: metric %q: not a gauge", m.Name)
				}
				for j, dp := range m.Gauge.DataPoints {
					p := OTLPPoint{
						Metric:      m.Name,
						Description: m.Description,
						Unit:        m.Unit,
						Scope:       scope,
						Resource:    resource,
					}
					if err := p.decode(dp); err != nil {
						return nil, fmt.Errorf("decode metrics: metric %q point %d: %w", m.Name, j, err)
					}
					points = append(points, p)
				}
			}
		}
	}
	return points, nil
}

func otlpAttributes(kvs []otlpKeyValue) ([]OTLPAttribute, error) {
	attrs := make([]OTLPAttribute, 0, len(kvs))
	for _, kv := range kvs {
		if kv.Value == nil || kv.Value.StringValue == nil {
			return nil, fmt.Errorf("attribute %q: not a string value", kv.Key)
		}
		attrs = append(attrs, OTLPAttribute{kv.Key, *kv.Value.StringValue})
	}
	return attrs, nil
}

func (p *OTLPPoint) decode(dp otlpDataPoint) error {
	if dp.AsDouble == nil {
		return errors.New("missing asDouble")
	}
	p.Value = *dp.AsDouble
	if dp.TimeUnixNano == nil {
		return errors.New("missing timeUnixNano")
	}
	t, err := strconv.ParseUint(*dp.TimeUnixNano, 10, 64)
	if err != nil || t == 0 {
		return fmt.Errorf("invalid timeUnixNano %q", *dp.TimeUnixNano)
	}
	p.TimeUnixNano = t
	if p.Attributes, err = otlpAttributes(dp.Attributes); err != nil {
		return err
	}
	seen := make(map[string]bool)
	for _, a := range p.Attributes {
		if err := p.known(a, seen); err != nil {
			return err
		}
	}
	return nil
}

// known parses a into the typed field it names, if any.
func (p *OTLPPoint) known(a OTLPAttribute, seen map[string]bool) error {
	var err error
	switch a.Key {
	case "version":
		p.Version = a.Value
	case "node":
		p.Node = a.Value
	case "gpu":
		p.GPU = a.Value
	case "comm_name":
		p.CommName = a.Value
	case "comm_id":
		p.CommID = a.Value
	case "nranks":
		p.Ranks, err = strconv.Atoi(a.Value)
	case "n_nodes":
		p.Nodes, err = strconv.Atoi(a.Value)
	case "collective":
		p.Collective = a.Value
	case "algo_proto":
		p.AlgoProto = a.Value
	case "p2p_operation":
		p.PointToPoint = a.Value
	case "message_size":
		p.MessageSize = a.Value
	case "coll_sn", "p2p_sn":
		p.PerOperation = true
		p.Sequence, err = strconv.ParseUint(a.Value, 10, 64)
	case "coll_msg_size_bytes", "p2p_msg_size_bytes":
		p.Bytes, err = strconv.ParseUint(a.Value, 10, 64)
	case "p2p_peer":
		p.Peer, err = strconv.Atoi(a.Value)
	default:
		return nil
	}
	if err != nil {
		return fmt.Errorf("attribute %q: invalid value %q", a.Key, a.Value)
	}
	if seen[a.Key] {
		return fmt.Errorf("attribute %q: repeated", a.Key)
	}
	seen[a.Key] = true
	return nil
}
