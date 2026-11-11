package dcgm

import (
	"strings"
	"testing"
)

// TestConnectURLRejectsBeforeCalling checks the argument errors ConnectURL
// reports without loading libdcgm.
func TestConnectURLRejectsBeforeCalling(t *testing.T) {
	for _, tt := range []struct {
		url  string
		opts ConnectOptions
		want string
	}{
		{"192.0.2.1:5555", ConnectOptions{}, "want a tcp://"},
		{"http://192.0.2.1", ConnectOptions{}, "want a tcp://"},
		{"", ConnectOptions{}, "want a tcp://"},
		{"unix:///run/he.sock", ConnectOptions{UnixSocket: true}, "UnixSocket set"},
	} {
		_, err := ConnectURL(tt.url, tt.opts)
		if err == nil || !strings.Contains(err.Error(), tt.want) {
			t.Errorf("ConnectURL(%q) err = %v, want one containing %q", tt.url, err, tt.want)
		}
	}
}
