// Package redact removes what identifies a site from text before it is
// published: host names, IPv4 and IPv6 addresses, MAC addresses, GPU and
// other UUIDs, PCI bus IDs, serial numbers, user names in home paths,
// identifying JSON fields such as "host", and literal values of this
// host. Each is replaced by a token holding a keyed hash of the value, so
// equal values stay equal within one key and cannot be recovered without
// it.
//
// Secrets such as private keys and API tokens are not replaced: [Redactor.Scan]
// reports them, with terms from a deny list, so that publishing stops and
// a person looks. Scan never returns the values it found.
//
// A producer redacts and then scans what it will publish:
//
//	r := redact.New(key, redact.HostValues(), deny)
//	out := r.Replace(data)
//	if hits := r.Scan(out); len(hits) > 0 {
//		// refuse to publish
//	}
package redact
