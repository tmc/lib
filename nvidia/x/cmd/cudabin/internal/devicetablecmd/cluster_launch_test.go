package devicetablecmd

import (
	"context"
	"encoding/json"
	"flag"
	"os"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda/cudatest"
)

var clusterOut = flag.String("cluster.out", "", "file to write one JSON line per cluster launch to; created or truncated")

func TestCheckClusters(t *testing.T) {
	tests := []struct {
		name string
		got  []uint32
		size int
		want string // substring of the error; "" for none
	}{
		{"two clusters of two", []uint32{2<<16 | 0, 2<<16 | 1, 2<<16 | 1, 2<<16 | 0}, 2, ""},
		{"one cluster of three", []uint32{3<<16 | 2, 3<<16 | 0, 3<<16 | 1}, 3, ""},
		{"block did not run", []uint32{2<<16 | 0, clusterUnwritten}, 2, "did not run"},
		{"cluster smaller than asked", []uint32{1<<16 | 0, 1<<16 | 0}, 2, "cluster of 1 blocks"},
		{"rank repeated", []uint32{2<<16 | 0, 2<<16 | 0}, 2, "already holds"},
		{"rank out of range", []uint32{2<<16 | 0, 2<<16 | 2}, 2, "cannot hold"},
		{"grid not a multiple", []uint32{2<<16 | 0, 2<<16 | 1, 2<<16 | 0}, 2, "do not divide"},
		{"zero size", []uint32{}, 0, "do not divide"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			err := checkClusters(tt.got, tt.size)
			switch {
			case tt.want == "" && err != nil:
				t.Errorf("checkClusters = %v, want nil", err)
			case tt.want != "" && (err == nil || !strings.Contains(err.Error(), tt.want)):
				t.Errorf("checkClusters = %v, want an error containing %q", err, tt.want)
			}
		})
	}
}

// TestClusterLaunch confirms the cluster sizes the occupancy query reports
// by launching them: the portable size without the non-portable attribute,
// the opt-in size with it, both of which must run with every block in a
// cluster of that size, and one block more than the opt-in size with the
// attribute, which the driver must refuse.
func TestClusterLaunch(t *testing.T) {
	cudatest.RequireOwned(context.Background(), t)
	m, err := openMeter(0)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	if v, err := m.Attribute(driver.DevAttrClusterLaunch); err != nil || v == 0 {
		t.Skipf("device has no cluster launch (%d, %v)", v, err)
	}
	if _, err := m.Attribute(driver.DevAttrMultiprocessorCount); err != nil {
		t.Fatal(err)
	}
	portable, optin, method, err := m.ClusterSizes()
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("query: portable %d, opt-in %d (%s)", portable, optin, method)

	var w *json.Encoder
	if *clusterOut != "" {
		f, err := os.Create(*clusterOut)
		if err != nil {
			t.Fatal(err)
		}
		defer f.Close()
		w = json.NewEncoder(f)
	}
	clusters := 2 * m.sms / optin
	tests := []struct {
		size        int
		nonPortable bool
		refused     bool
	}{
		{portable, false, false},
		{optin, true, false},
		{optin + 1, true, true},
	}
	for _, tt := range tests {
		r, err := m.LaunchCluster(tt.size, clusters, tt.nonPortable)
		if err != nil {
			t.Errorf("cluster of %d (non-portable %v): %v", tt.size, tt.nonPortable, err)
			continue
		}
		t.Logf("cluster of %d, non-portable %v, %d blocks: refused %v %s", r.Size, r.NonPortable, r.Grid, r.Err != "", r.Err)
		if w != nil {
			line := struct {
				clusterLaunch
				QueryPortable, QueryOptin int
				Method                    string
			}{r, portable, optin, method}
			if err := w.Encode(line); err != nil {
				t.Fatal(err)
			}
		}
		if refused := r.Err != ""; refused != tt.refused {
			t.Errorf("cluster of %d (non-portable %v): refused %v, want %v", tt.size, tt.nonPortable, refused, tt.refused)
		}
	}
}
