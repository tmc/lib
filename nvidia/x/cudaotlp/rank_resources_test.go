package cudaotlp

import (
	"encoding/hex"
	"encoding/json"
	"fmt"
	"testing"
)

func resourceRanks() []RankStep {
	a := RankClock{Rank: 0, Device: 2, Domain: "host/unix", Calibration: "receipt0", UncertaintyNs: 1}
	b := RankClock{Rank: 1, Device: 3, Domain: "host/unix", Calibration: "receipt1", UncertaintyNs: 1}
	return []RankStep{{Clock: a, Operations: []RankOperation{{"compute", 100, 200}}}, {Clock: b, Operations: []RankOperation{{"compute", 100, 240}}}}
}

func TestRankResources(t *testing.T) {
	ranks := resourceRanks()
	opts := &EncodeOptions{ResourceAttrs: map[string]any{"rank": 99, "device": 99, "service.name": "test"}}
	binary, err := MarshalRankStep("0123456789abcdef0123456789abcdef", "", "capture", 7, ranks, opts)
	if err != nil {
		t.Fatal(err)
	}
	resources := 0
	err = walk(binary, func(field, wt int, body []byte, u uint64) error {
		if field != fieldResourceSpans {
			t.Fatalf("unexpected request field %d", field)
		}
		rank := resources
		resources++
		attrs := map[string]any{}
		var decoded []decodedSpan
		err := walk(body, func(field, wt int, body []byte, u uint64) error {
			if field == fieldRSResource {
				return walk(body, func(field, wt int, body []byte, u uint64) error {
					if field == fieldResourceAttrs {
						key, value := decodeKV(t, body)
						attrs[key] = value
					}
					return nil
				})
			}
			if field == fieldRSScope {
				return walk(body, func(field, wt int, body []byte, u uint64) error {
					if field == fieldSSSpans {
						decoded = append(decoded, decodeSpanWire(t, body))
					}
					return nil
				})
			}
			return nil
		})
		if err != nil {
			return err
		}
		if attrs["rank"] != int64(rank) || attrs["device"] != int64(rank+2) {
			t.Fatalf("resource attrs %v", attrs)
		}
		if len(decoded) != 2 {
			t.Fatalf("rank %d spans %d", rank, len(decoded))
		}
		for _, span := range decoded {
			if hex.EncodeToString(span.traceID) != "0123456789abcdef0123456789abcdef" || span.attrs["rank"] != int64(rank) {
				t.Fatalf("bad span identity %+v", span)
			}
		}
		if hex.EncodeToString(decoded[1].parentID) != hex.EncodeToString(decoded[0].spanID) {
			t.Fatal("operation parent mismatch")
		}
		if decoded[0].attrs["step.index"] != "7" {
			t.Fatal("step identity lost")
		}
		return nil
	})
	if err != nil || resources != 2 {
		t.Fatalf("resources=%d err=%v", resources, err)
	}
	encoded, err := MarshalRankStepJSON("0123456789abcdef0123456789abcdef", "", "capture", 7, ranks, opts)
	if err != nil {
		t.Fatal(err)
	}
	var request struct {
		ResourceSpans []struct {
			Resource struct {
				Attributes []struct {
					Key   string
					Value struct {
						IntValue string `json:"intValue"`
					}
				}
			}
			ScopeSpans []struct {
				Spans []struct {
					TraceID string `json:"traceId"`
				}
			}
		} `json:"resourceSpans"`
	}
	if err := json.Unmarshal(encoded, &request); err != nil {
		t.Fatal(err)
	}
	if len(request.ResourceSpans) != 2 {
		t.Fatal("missing resources")
	}
	for i, resource := range request.ResourceSpans {
		values := map[string]string{}
		for _, a := range resource.Resource.Attributes {
			values[a.Key] = a.Value.IntValue
		}
		if values["rank"] != fmt.Sprint(i) || values["device"] != fmt.Sprint(i+2) {
			t.Fatal(values)
		}
		if len(resource.ScopeSpans) != 1 || len(resource.ScopeSpans[0].Spans) != 2 {
			t.Fatal("missing rank spans")
		}
		for _, span := range resource.ScopeSpans[0].Spans {
			if span.TraceID != "0123456789abcdef0123456789abcdef" {
				t.Fatal("trace identity lost")
			}
		}
	}
	if opts.ResourceAttrs["rank"] != 99 || opts.ResourceAttrs["device"] != 99 {
		t.Fatal("options mutated")
	}
	ranks[1].Clock.Calibration = ""
	if _, err := MarshalRankStep("0123456789abcdef0123456789abcdef", "", "capture", 7, ranks, nil); err == nil {
		t.Fatal("missing calibration admitted")
	}
}

func ExampleMarshalRankStep() {
	data, err := MarshalRankStep("0123456789abcdef0123456789abcdef", "", "capture", 0, resourceRanks(), nil)
	fmt.Println(err, len(data) > 0)
	// Output: <nil> true
}

func ExampleMarshalRankStepJSON() {
	data, err := MarshalRankStepJSON("0123456789abcdef0123456789abcdef", "", "capture", 0, resourceRanks(), nil)
	fmt.Println(err, json.Valid(data))
	// Output: <nil> true
}
