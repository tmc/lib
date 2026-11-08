package cudamem

import (
	"bytes"
	"math"
	"strings"
	"testing"
)

func TestMappedStreamConfigValidationAndBytes(t *testing.T) {
	tests := []struct {
		name      string
		cfg       MappedStreamConfig
		wantBytes int
		wantErr   bool
	}{
		{
			name:      "valid_doom_320x200_4k_48sms",
			cfg:       MappedStreamConfig{FrameWidth: 320, FrameHeight: 200, TokenRingSize: 4096, TotalSMs: 48},
			wantBytes: 128 + 4096 + 320*200,
			wantErr:   false,
		},
		{
			name:      "valid_doom_320x200_64k_48sms",
			cfg:       MappedStreamConfig{FrameWidth: 320, FrameHeight: 200, TokenRingSize: 65536, TotalSMs: 48},
			wantBytes: 128 + 65536 + 320*200,
			wantErr:   false,
		},
		{
			name:      "valid_minimal_3sms",
			cfg:       MappedStreamConfig{FrameWidth: 16, FrameHeight: 16, TokenRingSize: 64, TotalSMs: 3},
			wantBytes: 128 + 64 + 256,
			wantErr:   false,
		},
		{
			name:      "invalid_zero_width",
			cfg:       MappedStreamConfig{FrameWidth: 0, FrameHeight: 200, TokenRingSize: 4096, TotalSMs: 48},
			wantBytes: 0,
			wantErr:   true,
		},
		{
			name:      "invalid_negative_height",
			cfg:       MappedStreamConfig{FrameWidth: 320, FrameHeight: -1, TokenRingSize: 4096, TotalSMs: 48},
			wantBytes: 0,
			wantErr:   true,
		},
		{
			name:      "invalid_non_pow2_ring",
			cfg:       MappedStreamConfig{FrameWidth: 320, FrameHeight: 200, TokenRingSize: 5000, TotalSMs: 48},
			wantBytes: 0,
			wantErr:   true,
		},
		{
			name:      "invalid_zero_ring",
			cfg:       MappedStreamConfig{FrameWidth: 320, FrameHeight: 200, TokenRingSize: 0, TotalSMs: 48},
			wantBytes: 0,
			wantErr:   true,
		},
		{
			name:      "invalid_too_few_sms",
			cfg:       MappedStreamConfig{FrameWidth: 320, FrameHeight: 200, TokenRingSize: 4096, TotalSMs: 2},
			wantBytes: 0,
			wantErr:   true,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			err := tc.cfg.Validate()
			if tc.wantErr {
				if err == nil {
					t.Fatalf("Validate(%+v) = nil, want error", tc.cfg)
				}
				if got := tc.cfg.TotalMappedBytes(); got != 0 {
					t.Fatalf("TotalMappedBytes() on invalid config = %d, want 0", got)
				}
				if _, err := NewMappedStreamBridge(tc.cfg); err == nil {
					t.Fatalf("NewMappedStreamBridge(%+v) succeeded, want error", tc.cfg)
				}
				return
			}
			if err != nil {
				t.Fatalf("Validate(%+v) unexpected error: %v", tc.cfg, err)
			}
			if got := tc.cfg.TotalMappedBytes(); got != tc.wantBytes {
				t.Fatalf("TotalMappedBytes() = %d, want %d", got, tc.wantBytes)
			}
		})
	}
}

func TestMappedStreamBridgeSMBudgetReallocation(t *testing.T) {
	cfg := MappedStreamConfig{
		FrameWidth:    320,
		FrameHeight:   200,
		TokenRingSize: 4096,
		TotalSMs:      48,
	}
	bridge, err := NewMappedStreamBridge(cfg)
	if err != nil {
		t.Fatalf("NewMappedStreamBridge: %v", err)
	}

	initCmd := bridge.LatestCommand()
	if initCmd.Seq != 1 {
		t.Fatalf("initial command Seq = %d, want 1", initCmd.Seq)
	}
	if got := initCmd.TrainSMs + initCmd.ServeSMs + initCmd.SimSMs; got != 48 {
		t.Fatalf("initial SM sum = %d, want 48", got)
	}
	if initCmd.TrainSMs < 1 || initCmd.ServeSMs < 1 || initCmd.SimSMs < 1 {
		t.Fatalf("initial SMs must each be >= 1, got %+v", initCmd)
	}

	tests := []struct {
		name     string
		trainSMs uint32
		serveSMs uint32
		simSMs   uint32
		wantErr  bool
	}{
		{name: "valid_balanced_38_8_2", trainSMs: 38, serveSMs: 8, simSMs: 2, wantErr: false},
		{name: "valid_serve_heavy_16_30_2", trainSMs: 16, serveSMs: 30, simSMs: 2, wantErr: false},
		{name: "valid_edge_46_1_1", trainSMs: 46, serveSMs: 1, simSMs: 1, wantErr: false},
		{name: "invalid_zero_train", trainSMs: 0, serveSMs: 47, simSMs: 1, wantErr: true},
		{name: "invalid_zero_serve", trainSMs: 47, serveSMs: 0, simSMs: 1, wantErr: true},
		{name: "invalid_zero_sim", trainSMs: 40, serveSMs: 8, simSMs: 0, wantErr: true},
		{name: "invalid_sum_too_small", trainSMs: 30, serveSMs: 8, simSMs: 2, wantErr: true},
		{name: "invalid_sum_too_large", trainSMs: 40, serveSMs: 8, simSMs: 2, wantErr: true},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			prevCmd := bridge.LatestCommand()
			err := bridge.SetSMBudget(tc.trainSMs, tc.serveSMs, tc.simSMs)
			if tc.wantErr {
				if err == nil {
					t.Fatalf("SetSMBudget(%d, %d, %d) succeeded, want error", tc.trainSMs, tc.serveSMs, tc.simSMs)
				}
				if got := bridge.LatestCommand(); got != prevCmd {
					t.Fatalf("failed SetSMBudget mutated LatestCommand: got %+v, want %+v", got, prevCmd)
				}
				return
			}
			if err != nil {
				t.Fatalf("SetSMBudget(%d, %d, %d) unexpected error: %v", tc.trainSMs, tc.serveSMs, tc.simSMs, err)
			}
			cmd := bridge.LatestCommand()
			if cmd.Seq != prevCmd.Seq+1 {
				t.Fatalf("cmd.Seq = %d, want %d", cmd.Seq, prevCmd.Seq+1)
			}
			if cmd.TrainSMs != tc.trainSMs || cmd.ServeSMs != tc.serveSMs || cmd.SimSMs != tc.simSMs {
				t.Fatalf("cmd SMs = (%d, %d, %d), want (%d, %d, %d)",
					cmd.TrainSMs, cmd.ServeSMs, cmd.SimSMs, tc.trainSMs, tc.serveSMs, tc.simSMs)
			}
		})
	}
}

func TestMappedStreamBridgeSnapshotAndDoomKeys(t *testing.T) {
	cfg := MappedStreamConfig{
		FrameWidth:    16,
		FrameHeight:   8,
		TokenRingSize: 64,
		TotalSMs:      12,
	}
	bridge, err := NewMappedStreamBridge(cfg)
	if err != nil {
		t.Fatalf("NewMappedStreamBridge: %v", err)
	}

	if err := bridge.SetSMBudget(8, 3, 1); err != nil {
		t.Fatalf("SetSMBudget: %v", err)
	}
	bridge.PushDoomKeys(0x15)
	cmd := bridge.LatestCommand()
	if cmd.DoomKeyMask != 0x15 || cmd.TrainSMs != 8 || cmd.ServeSMs != 3 || cmd.SimSMs != 1 {
		t.Fatalf("LatestCommand after PushDoomKeys = %+v, want mask=0x15 SMs=(8,3,1)", cmd)
	}

	fb := bytes.Repeat([]byte{0x2a, 0x7f}, 64)
	bridge.PublishDeviceFrame(1024, 4096, 1.375, []byte("Once upon a time in E1M1"), fb)

	snap := bridge.Snapshot()
	if snap.FrameSeq != 1 || snap.Steps != 1024 || snap.Tokens != 4096 {
		t.Fatalf("Snapshot counters = (seq=%d, steps=%d, tokens=%d), want (1, 1024, 4096)",
			snap.FrameSeq, snap.Steps, snap.Tokens)
	}
	if math.Abs(float64(snap.Loss-1.375)) > 1e-6 {
		t.Fatalf("Snapshot Loss = %v, want 1.375", snap.Loss)
	}
	if snap.TrainSMs != 8 || snap.ServeSMs != 3 || snap.SimSMs != 1 {
		t.Fatalf("Snapshot SMs = (%d, %d, %d), want (8, 3, 1)", snap.TrainSMs, snap.ServeSMs, snap.SimSMs)
	}
	if snap.RecentText != "Once upon a time in E1M1" {
		t.Fatalf("Snapshot RecentText = %q", snap.RecentText)
	}
	if !bytes.Equal(snap.FramePixels, fb) {
		t.Fatal("Snapshot FramePixels mismatch")
	}

	// Mutating returned FramePixels slice must not corrupt subsequent snapshots.
	snap.FramePixels[0] = 0x00
	if bridge.Snapshot().FramePixels[0] != 0x2a {
		t.Fatal("Snapshot FramePixels aliased internal state")
	}
}

func TestMappedStreamBridgeEmitCUDA(t *testing.T) {
	bridge, err := NewMappedStreamBridge(MappedStreamConfig{
		FrameWidth:    320,
		FrameHeight:   200,
		TokenRingSize: 4096,
		TotalSMs:      48,
	})
	if err != nil {
		t.Fatalf("NewMappedStreamBridge: %v", err)
	}

	tests := []struct {
		name       string
		structName string
		wantErr    bool
		wantSubstr []string
	}{
		{
			name:       "valid_identifier",
			structName: "MegakernelMappedStream",
			wantErr:    false,
			wantSubstr: []string{
				"struct __align__(64) MegakernelMappedStream",
				"unsigned char token_ring[4096];",
				"unsigned char framebuffer[64000];",
				"MegakernelMappedStream_poll_command",
				"MegakernelMappedStream_publish_frame",
				"__threadfence_system();",
			},
		},
		{
			name:       "invalid_empty",
			structName: "",
			wantErr:    true,
		},
		{
			name:       "invalid_leading_digit",
			structName: "1BadStruct",
			wantErr:    true,
		},
		{
			name:       "invalid_punctuation",
			structName: "Bad-Struct!",
			wantErr:    true,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			code, err := bridge.EmitCUDA(tc.structName)
			if tc.wantErr {
				if err == nil {
					t.Fatalf("EmitCUDA(%q) succeeded, want error", tc.structName)
				}
				return
			}
			if err != nil {
				t.Fatalf("EmitCUDA(%q) unexpected error: %v", tc.structName, err)
			}
			for _, sub := range tc.wantSubstr {
				if !strings.Contains(code, sub) {
					t.Fatalf("EmitCUDA(%q) missing substring %q in:\n%s", tc.structName, sub, code)
				}
			}
		})
	}
}
