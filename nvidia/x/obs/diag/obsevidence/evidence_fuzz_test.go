package obsevidence_test

import (
	"encoding/json"
	"github.com/tmc/lib/nvidia/x/obs/diag/obsevidence"
	"reflect"
	"testing"
)

func FuzzEvidenceJSON(f *testing.F) {
	f.Add([]byte(`{"class":"unread","number":null,"reason":"no provider"}`))
	f.Add([]byte(`{"class":"inferred","Class":"measured"}`))
	f.Add([]byte(`null`))
	f.Fuzz(func(t *testing.T, data []byte) {
		value, err := obsevidence.DecodeEvidence(data)
		if err != nil {
			return
		}
		encoded, err := json.Marshal(value)
		if err != nil {
			t.Fatal(err)
		}
		round, err := obsevidence.DecodeEvidence(encoded)
		if err != nil {
			t.Fatal(err)
		}
		if !reflect.DeepEqual(value.Record(), round.Record()) {
			t.Fatal("JSON changed evidence")
		}
	})
}
