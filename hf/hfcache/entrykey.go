package hfcache

import "strings"

const (
	entryKeyPrefix     = "mx1:"
	entryKeyMetaFlag   = "m"
	entryKeyWeightFlag = "-"
)

// EntryKey uniquely identifies a cached model entry without collisions across
// revisions, metadata-only vs full-weight downloads, or arbitrary provider
// names.
//
// An unpinned, full-weight entry encodes as the bare [EntryKey.ModelName]
// unless ModelName itself begins with "mx1:". All other entries encode as
// "mx1:<revision>:<flags>:<model_name>" where <flags> is "m" for metadata-only
// and "-" for full-weight. Placing ModelName last guarantees that colons in
// provider-specific names (such as GCS or NGC identifiers) round-trip cleanly.
type EntryKey struct {
	ModelName    string
	Revision     string
	MetadataOnly bool
}

func (k EntryKey) needsStructuredForm() bool {
	return k.Revision != "" || k.MetadataOnly || strings.HasPrefix(k.ModelName, entryKeyPrefix)
}

// String encodes k into its canonical registry key string.
func (k EntryKey) String() string {
	if !k.needsStructuredForm() {
		return k.ModelName
	}
	flag := entryKeyWeightFlag
	if k.MetadataOnly {
		flag = entryKeyMetaFlag
	}
	return entryKeyPrefix + k.Revision + ":" + flag + ":" + k.ModelName
}

// ParseEntryKey decodes an encoded registry key back into its components.
// A string without the "mx1:" prefix (or without three structured fields)
// parses as an unpinned, full-weight entry with ModelName set to s.
func ParseEntryKey(s string) EntryKey {
	fields, ok := strings.CutPrefix(s, entryKeyPrefix)
	if !ok {
		return EntryKey{ModelName: s}
	}
	parts := strings.SplitN(fields, ":", 3)
	if len(parts) != 3 {
		return EntryKey{ModelName: s}
	}
	return EntryKey{
		ModelName:    parts[2],
		Revision:     parts[0],
		MetadataOnly: parts[1] == entryKeyMetaFlag,
	}
}

// BelongsTo reports whether k refers to modelName regardless of revision or
// weight mode.
func (k EntryKey) BelongsTo(modelName string) bool {
	return k.ModelName == modelName
}
