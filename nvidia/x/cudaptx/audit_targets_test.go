package cudaptx_test

import (
	"testing"

	"github.com/tmc/lib/nvidia/x/cudaptx"
)

func TestTensormapTargetSets(t *testing.T) {
	const replace = "tensormap.replace.tile.global_address.shared::cta.b1024.b64 [%rd1], %rd2;"
	const alloc = "tensormap.replace.tile.global_address.alloc_large.shared::cta.b1024.b64 [%rd1], %rd2;"
	const query = "tensormap.query.alloc_class_large.global.b1024 %p1, [%rd1];"
	for _, body := range []string{replace, alloc, query} {
		for _, target := range []string{"sm_90a", "sm_100a", "sm_103a", "sm_110a", "sm_120a", "sm_121a", "sm_100f", "sm_110f", "sm_120f", "sm_121f"} {
			t.Run(body+"/"+target, func(t *testing.T) {
				m, err := cudaptx.ParseString(ptxModule("9.5", target, body))
				if err != nil {
					t.Fatal(err)
				}
				if err := m.AuditVersion(""); err != nil {
					t.Fatal(err)
				}
				if err := m.AuditArchitecture(""); err != nil {
					t.Fatal(err)
				}
			})
		}
		for _, target := range []string{"sm_80", "sm_90", "sm_90f", "sm_100", "sm_121", "sm_130a", "sm_130f"} {
			t.Run("reject/"+body+"/"+target, func(t *testing.T) {
				m, err := cudaptx.ParseString(ptxModule("9.5", target, body))
				if err != nil {
					t.Fatal(err)
				}
				if err := m.AuditArchitecture(""); err == nil {
					t.Fatalf("accepted %s", target)
				}
			})
		}
	}
	for _, tc := range []struct {
		version, target, body string
		want                  bool
	}{
		{"8.2", "sm_90a", replace, false}, {"8.3", "sm_90a", replace, true},
		{"8.7", "sm_100f", replace, false}, {"8.8", "sm_100f", replace, true},
		{"8.7", "sm_121a", replace, false}, {"8.8", "sm_121a", replace, true},
		{"8.8", "sm_110f", replace, false}, {"9.0", "sm_110f", replace, true},
		{"9.4", "sm_100a", alloc, false}, {"9.5", "sm_100a", alloc, true},
		{"9.4", "sm_121a", query, false}, {"9.5", "sm_121a", query, true},
	} {
		t.Run(tc.version+"/"+tc.target+"/"+tc.body, func(t *testing.T) {
			m, err := cudaptx.ParseString(ptxModule(tc.version, tc.target, tc.body))
			if err != nil {
				t.Fatal(err)
			}
			if err := m.AuditVersion(""); (err == nil) != tc.want {
				t.Fatalf("AuditVersion = %v, want success %v", err, tc.want)
			}
		})
	}
}
