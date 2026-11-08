package ncclboot

import (
	"errors"
	"strings"
	"testing"
	"time"
)

func TestConfigFromEnv(t *testing.T) {
	base := map[string]string{
		"NCCLBOOT_RANK":       "1",
		"NCCLBOOT_NRANKS":     "4",
		"NCCLBOOT_LOCAL_RANK": "1",
		"NCCLBOOT_ROOT_ADDR":  "10.0.0.1:29517",
	}
	tests := []struct {
		name    string
		set     map[string]string // overrides base; "" deletes
		want    Config
		wantErr string
	}{
		{
			name: "tcp",
			want: Config{Rank: 1, NRanks: 4, LocalRank: 1, RootAddr: "10.0.0.1:29517"},
		},
		{
			name: "all fields",
			set: map[string]string{
				"NCCLBOOT_LISTEN_ADDR": "127.0.0.1:29517",
				"NCCLBOOT_LAUNCH_ID":   "abc",
				"NCCLBOOT_TIMEOUT":     "30s",
			},
			want: Config{Rank: 1, NRanks: 4, LocalRank: 1, RootAddr: "10.0.0.1:29517",
				ListenAddr: "127.0.0.1:29517", LaunchID: "abc", Timeout: 30 * time.Second},
		},
		{
			name: "id file",
			set:  map[string]string{"NCCLBOOT_ROOT_ADDR": "", "NCCLBOOT_ID_FILE": "/shared/id"},
			want: Config{Rank: 1, NRanks: 4, LocalRank: 1, IDFile: "/shared/id"},
		},
		{
			name: "single rank needs no root",
			set:  map[string]string{"NCCLBOOT_RANK": "0", "NCCLBOOT_NRANKS": "1", "NCCLBOOT_LOCAL_RANK": "0", "NCCLBOOT_ROOT_ADDR": ""},
			want: Config{NRanks: 1},
		},
		{name: "unset", set: map[string]string{"NCCLBOOT_NRANKS": ""}, wantErr: "NCCLBOOT_NRANKS not set"},
		{name: "rank unset", set: map[string]string{"NCCLBOOT_RANK": ""}, wantErr: "NCCLBOOT_RANK not set"},
		{name: "local rank unset", set: map[string]string{"NCCLBOOT_LOCAL_RANK": ""}, wantErr: "NCCLBOOT_LOCAL_RANK not set"},
		{name: "rank not a number", set: map[string]string{"NCCLBOOT_RANK": "one"}, wantErr: "NCCLBOOT_RANK: strconv.Atoi"},
		{name: "rank too large", set: map[string]string{"NCCLBOOT_RANK": "4"}, wantErr: "rank 4 out of range [0, 4)"},
		{name: "rank negative", set: map[string]string{"NCCLBOOT_RANK": "-1"}, wantErr: "rank -1 out of range"},
		{name: "nranks zero", set: map[string]string{"NCCLBOOT_NRANKS": "0"}, wantErr: "nranks 0 out of range"},
		{name: "local rank negative", set: map[string]string{"NCCLBOOT_LOCAL_RANK": "-2"}, wantErr: "local rank -2 is negative"},
		{name: "no root", set: map[string]string{"NCCLBOOT_ROOT_ADDR": ""}, wantErr: "neither root address nor id file"},
		{name: "root and file", set: map[string]string{"NCCLBOOT_ID_FILE": "/x"}, wantErr: "both root address and id file"},
		{name: "root without port", set: map[string]string{"NCCLBOOT_ROOT_ADDR": "10.0.0.1"}, wantErr: "root address"},
		{name: "root port zero", set: map[string]string{"NCCLBOOT_ROOT_ADDR": "10.0.0.1:0"}, wantErr: "bad port"},
		{name: "bad listen", set: map[string]string{"NCCLBOOT_LISTEN_ADDR": "nope"}, wantErr: "listen address"},
		{name: "bad timeout", set: map[string]string{"NCCLBOOT_TIMEOUT": "soon"}, wantErr: "NCCLBOOT_TIMEOUT"},
		{name: "negative timeout", set: map[string]string{"NCCLBOOT_TIMEOUT": "-1s"}, wantErr: "timeout -1s is negative"},
		{name: "long launch id", set: map[string]string{"NCCLBOOT_LAUNCH_ID": strings.Repeat("x", 256)}, wantErr: "launch id is 256 bytes"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			env := make(map[string]string)
			for k, v := range base {
				env[k] = v
			}
			for k, v := range tt.set {
				env[k] = v
			}
			got, err := ConfigFromEnv(func(k string) string { return env[k] })
			if tt.wantErr != "" {
				if err == nil || !strings.Contains(err.Error(), tt.wantErr) {
					t.Fatalf("ConfigFromEnv() error = %v, want %q", err, tt.wantErr)
				}
				return
			}
			if err != nil {
				t.Fatalf("ConfigFromEnv(): %v", err)
			}
			if got != tt.want {
				t.Fatalf("ConfigFromEnv() = %+v, want %+v", got, tt.want)
			}
		})
	}
}

func TestConfigFromEnvNoConfig(t *testing.T) {
	_, err := ConfigFromEnv(func(string) string { return "" })
	if !errors.Is(err, ErrNoConfig) {
		t.Fatalf("ConfigFromEnv(empty) = %v, want ErrNoConfig", err)
	}
}

func TestListenAddr(t *testing.T) {
	tests := []struct {
		cfg  Config
		want string
	}{
		{Config{RootAddr: "10.0.0.1:29517"}, ":29517"},
		{Config{RootAddr: "10.0.0.1:29517", ListenAddr: "127.0.0.1:1"}, "127.0.0.1:1"},
	}
	for _, tt := range tests {
		if got := tt.cfg.listenAddr(); got != tt.want {
			t.Errorf("%+v.listenAddr() = %q, want %q", tt.cfg, got, tt.want)
		}
	}
}
