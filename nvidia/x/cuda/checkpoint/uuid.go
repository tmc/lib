package checkpoint

import (
	"encoding/hex"
	"fmt"
	"strings"
)

// UUID is a 16-byte NVIDIA GPU UUID.
//
// The zero value is invalid as a GPU identity; use [UUID.IsZero] to test for it.
type UUID [16]byte

// ParseUUID parses a GPU UUID in canonical "GPU-xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx"
// form or bare "xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx" form. Hyphens must appear
// at the standard 8-4-4-4-12 boundaries; hex digits are case-insensitive.
func ParseUUID(s string) (UUID, error) {
	raw := strings.TrimPrefix(s, "GPU-")
	if len(raw) != 36 {
		return UUID{}, fmt.Errorf("parse uuid %q: invalid length %d", s, len(raw))
	}
	if raw[8] != '-' || raw[13] != '-' || raw[18] != '-' || raw[23] != '-' {
		return UUID{}, fmt.Errorf("parse uuid %q: invalid hyphen placement", s)
	}

	var hexBuf [32]byte
	copy(hexBuf[0:8], raw[0:8])
	copy(hexBuf[8:12], raw[9:13])
	copy(hexBuf[12:16], raw[14:18])
	copy(hexBuf[16:20], raw[19:23])
	copy(hexBuf[20:32], raw[24:36])

	var u UUID
	if _, err := hex.Decode(u[:], hexBuf[:]); err != nil {
		return UUID{}, fmt.Errorf("parse uuid %q: %w", s, err)
	}
	return u, nil
}

// String formats u in canonical lowercase "GPU-xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx" form.
func (u UUID) String() string {
	var buf [40]byte
	copy(buf[0:4], "GPU-")
	hex.Encode(buf[4:12], u[0:4])
	buf[12] = '-'
	hex.Encode(buf[13:17], u[4:6])
	buf[17] = '-'
	hex.Encode(buf[18:22], u[6:8])
	buf[22] = '-'
	hex.Encode(buf[23:27], u[8:10])
	buf[27] = '-'
	hex.Encode(buf[28:40], u[10:16])
	return string(buf[:])
}

// IsZero reports whether u is the all-zero UUID.
func (u UUID) IsZero() bool {
	return u == UUID{}
}

// MarshalText encodes u using [UUID.String].
func (u UUID) MarshalText() ([]byte, error) {
	return []byte(u.String()), nil
}

// UnmarshalText decodes u using [ParseUUID].
func (u *UUID) UnmarshalText(text []byte) error {
	parsed, err := ParseUUID(string(text))
	if err != nil {
		return err
	}
	*u = parsed
	return nil
}

// DeviceMap maps a checkpointed source GPU UUID to a target GPU UUID during restore.
type DeviceMap struct {
	Old UUID `json:"old"`
	New UUID `json:"new"`
}

// ParseDeviceMaps parses a comma-separated list of "old=new" GPU UUID pairs.
// An empty string returns nil, nil. Duplicate Old UUIDs, duplicate New UUIDs,
// and zero UUIDs are rejected.
func ParseDeviceMaps(s string) ([]DeviceMap, error) {
	if s == "" {
		return nil, nil
	}
	parts := strings.Split(s, ",")
	maps := make([]DeviceMap, 0, len(parts))
	for i, part := range parts {
		oldStr, newStr, ok := strings.Cut(part, "=")
		if !ok || strings.Contains(newStr, "=") {
			return nil, fmt.Errorf("parse device maps: entry %d (%q): want old=new", i, part)
		}
		oldUUID, err := ParseUUID(oldStr)
		if err != nil {
			return nil, fmt.Errorf("parse device maps: entry %d old: %w", i, err)
		}
		newUUID, err := ParseUUID(newStr)
		if err != nil {
			return nil, fmt.Errorf("parse device maps: entry %d new: %w", i, err)
		}
		maps = append(maps, DeviceMap{Old: oldUUID, New: newUUID})
	}
	if err := validateDeviceMaps(maps); err != nil {
		return nil, fmt.Errorf("parse device maps: %w", err)
	}
	return maps, nil
}

// FormatDeviceMaps formats maps as comma-separated "old=new" pairs.
func FormatDeviceMaps(maps []DeviceMap) string {
	if len(maps) == 0 {
		return ""
	}
	var b strings.Builder
	for i, m := range maps {
		if i > 0 {
			b.WriteByte(',')
		}
		b.WriteString(m.Old.String())
		b.WriteByte('=')
		b.WriteString(m.New.String())
	}
	return b.String()
}

func validateDeviceMaps(maps []DeviceMap) error {
	seenOld := make(map[UUID]struct{}, len(maps))
	seenNew := make(map[UUID]struct{}, len(maps))
	for i, m := range maps {
		if m.Old.IsZero() {
			return fmt.Errorf("entry %d: zero old uuid", i)
		}
		if m.New.IsZero() {
			return fmt.Errorf("entry %d: zero new uuid", i)
		}
		if _, dup := seenOld[m.Old]; dup {
			return fmt.Errorf("entry %d: duplicate old uuid %s", i, m.Old)
		}
		if _, dup := seenNew[m.New]; dup {
			return fmt.Errorf("entry %d: duplicate new uuid %s", i, m.New)
		}
		seenOld[m.Old] = struct{}{}
		seenNew[m.New] = struct{}{}
	}
	return nil
}
