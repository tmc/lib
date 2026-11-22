package racedet

import "testing"

func TestRaceString(t *testing.T) {
	tests := []struct {
		name string
		r    Race
		want string
	}{
		{
			name: "device",
			r: Race{Conflict: RAW, Space: "shared", CTA: 1, Offset: 12, Size: 4, Thread: 32, Peer: 0,
				SiteA: Site{PTXLine: 30}, SiteB: Site{File: "k.cu", Line: 9, PTXLine: 41}, Engine: EngineDevice},
			want: `==================
WARNING: DATA RACE (read-after-write, shared memory)
Read at offset 12 (4 bytes) by thread 32 of CTA 1:
  k.cu:9, PTX line 41
Previous write by thread 0 of CTA 1:
  PTX line 30
Engine: device
==================
`,
		},
		{
			name: "detsched without offset",
			r:    Race{Conflict: WAR, CTA: 0, Offset: -1, Thread: 0, Peer: 32, Engine: EngineDetSched, Detail: "WAR race"},
			want: `==================
WARNING: DATA RACE (write-after-read, shared memory)
Write by thread 0 of CTA 0:
  unknown site
Previous read by thread 32 of CTA 0:
  unknown site
Engine: detsched
Detail: WAR race
==================
`,
		},
		{
			name: "copy",
			r:    Race{Conflict: WAW, Offset: 0, Size: 1, Thread: 3, Peer: 3, Copy: true, SiteB: Site{SASSPC: 0x1a0}},
			want: `==================
WARNING: DATA RACE (write-after-write, shared memory, async copy)
Write at offset 0 (1 bytes) by thread 3 of CTA 0:
  SASS +0x1a0
Previous write by thread 3 of CTA 0:
  unknown site
==================
`,
		},
	}
	for _, tt := range tests {
		if got := tt.r.String(); got != tt.want {
			t.Errorf("%s:\n got %q\nwant %q", tt.name, got, tt.want)
		}
	}
}
