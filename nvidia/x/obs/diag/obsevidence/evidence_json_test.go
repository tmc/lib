package obsevidence_test

import (
	"encoding/json"
	"github.com/tmc/lib/nvidia/x/obs/diag/obsevidence"
	"reflect"
	"strings"
	"testing"
)

func TestEvidenceStandardJSONRoundTrip(t *testing.T) {
	for _, class := range []obsevidence.Class{obsevidence.EvidenceMeasured, obsevidence.Derived, obsevidence.Inferred, obsevidence.Modeled} {
		v, err := obsevidence.NewEvidence(record(class))
		if err != nil {
			t.Fatal(err)
		}
		data, err := json.Marshal(struct {
			Value obsevidence.EvidenceValue `json:"value"`
		}{v})
		if err != nil {
			t.Fatal(err)
		}
		var got struct {
			Value obsevidence.EvidenceValue `json:"value"`
		}
		if err := json.Unmarshal(data, &got); err != nil {
			t.Fatal(err)
		}
		if !reflect.DeepEqual(v.Record(), got.Value.Record()) {
			t.Fatalf("class %q lost: %s", class, data)
		}
		before := got.Value.Record()
		if err := json.Unmarshal([]byte(`{"class":"measured","number":null}`), &got.Value); err == nil {
			t.Fatal("accepted invalid replacement")
		}
		if !reflect.DeepEqual(before, got.Value.Record()) {
			t.Fatal("failed decoding changed destination")
		}
	}
}

func TestEvidenceDuplicateJSONFields(t *testing.T) {
	v, err := obsevidence.NewEvidence(record(obsevidence.Inferred))
	if err != nil {
		t.Fatal(err)
	}
	data, err := json.Marshal(v)
	if err != nil {
		t.Fatal(err)
	}
	for _, bad := range []string{
		strings.Replace(string(data), `"class":"inferred"`, `"class":"inferred","Class":"measured"`, 1),
		strings.Replace(string(data), `"source":`, `"\u017fource":`, 1),
		strings.Replace(string(data), `"class":"inferred"`, `"class":"inferred","class":"measured"`, 1),
		strings.Replace(string(data), `"number":0`, `"number":4,"number":0`, 1),
		strings.Replace(string(data), `"entry":"kernel"`, `"entry":"other","entry":"kernel"`, 1),
	} {
		if _, err := obsevidence.DecodeEvidence([]byte(bad)); err == nil {
			t.Fatalf("accepted duplicate fields: %s", bad)
		}
	}
}

func TestEvidenceAliasUnmarshalLeavesValueUnchanged(t *testing.T) {
	v, err := obsevidence.NewEvidence(record(obsevidence.Inferred))
	if err != nil {
		t.Fatal(err)
	}
	before := v.Record()
	data, err := json.Marshal(v)
	if err != nil {
		t.Fatal(err)
	}
	data = []byte(strings.Replace(string(data), `"class":"inferred"`, `"class":"inferred","Class":"measured"`, 1))
	if err := json.Unmarshal(data, &v); err == nil {
		t.Fatal("accepted class alias")
	}
	if !reflect.DeepEqual(before, v.Record()) {
		t.Fatal("bad decode changed value")
	}
	if v.CheckClaim(obsevidence.EvidenceMeasured, identity()) == nil {
		t.Fatal("promoted inference")
	}
}
