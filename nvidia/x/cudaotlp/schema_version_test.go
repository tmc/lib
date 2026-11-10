package cudaotlp

import (
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"testing"
)

// vocabularyDigests records, for each SchemaVersion, the digest of the
// registered vocabulary (see vocabularyDigest). A change to the span kinds,
// kernel roles, attribute keys or float attribute keys must come with a new
// SchemaVersion and a new entry here. Version 1.9.0 predates KernelRoles; its
// digest hashes an empty kernel role list.
var vocabularyDigests = map[string]string{
	"1.9.0":  "1b7ffffe4c27272772a65495d099ccab9c739528425d65cbe90d77dbe753388c",
	"1.10.0": "a4662e799fbd12784091bd26df8403b2fe0556ee394f13a2b40b443a7aae089b",
	"1.11.0": "eb12032b65e43e5eacdc977a45889af6a4ac62bb48645716deef37013060a7d8",
	"1.12.0": "935d58954676dbb62bc2e0d14e8baeb48b8e08df8df63fb76c486f59e51f5fed",
	"1.13.0": "8210edd4d256a3ee93fbeaf0353f9648a3ac05d3451ee6b0b1007e91bddd33a4",
	"1.14.0": "6f8268cb255d15a7bac986eeba66bff79cb88f9ac9a25f0f51f2be49daf11a29",
	"1.15.0": "9075e085f79676f196a2d5887ed333ce1ab6f9ba8bf52d76ebd4f7f732e60933",
	"1.16.0": "50d812a19450e27fc3b57275a2facaa5a6a2152f70195c73629923e48e40d795",
	"1.17.0": "f134c673b8b6d8575c37a677bf2ca53c79895e12e3a616e613c8b98943482e2b",
	"1.18.0": "beddca6d670225fe424905cd45f60f16444816dd6b41e713cac5cfc643e65366",
	"1.19.0": "01a05c62412690a84a7408390cf7e8fb5e78377033b178e23227780fa2c57916",
	"1.20.0": "2465dc5dfce7443f5fbcd4e287ab4ac0be65984ec766b6088360d1ef782d958f",
	"1.21.0": "624fe653ab680fca60d2aa66502c1061403bc1300e8fb78ce2e0c0da1f987a3f",
}

// vocabularyDigest returns the SHA-256 of the registered span kinds, kernel
// roles, attribute keys and float attribute keys, each list in registration
// order.
func vocabularyDigest() string {
	h := sha256.New()
	for _, list := range []struct {
		name string
		keys []string
	}{
		{"span_kinds", SpanKinds()},
		{"kernel_roles", KernelRoles()},
		{"attribute_keys", AttributeKeys()},
		{"float_attribute_keys", registeredFloatAttributeKeys},
	} {
		fmt.Fprintf(h, "%s %d\n", list.name, len(list.keys))
		for _, k := range list.keys {
			fmt.Fprintf(h, "%s\n", k)
		}
	}
	return hex.EncodeToString(h.Sum(nil))
}

func TestSchemaVersionPinsVocabulary(t *testing.T) {
	got := vocabularyDigest()
	want, ok := vocabularyDigests[SchemaVersion]
	if !ok {
		t.Fatalf("SchemaVersion %s has no recorded vocabulary digest; record %q", SchemaVersion, got)
	}
	if got != want {
		t.Fatalf("registered vocabulary changed without a SchemaVersion bump: digest %s, %s records %s", got, SchemaVersion, want)
	}
}
