package devicetable

import "fmt"

// A Statement is one source's figure for a datasheet field, quoted.
type Statement struct {
	Source    string  // the key in this package's source list, e.g. "[vr]"
	Published string  // the source's publication date, or "undated"
	Fetched   string  // the date it was read
	Figure    float64 // in the field's unit
	Quote     string  // the source's words
}

// statements holds every source's figure for a product field whose
// sources disagree, keyed by product and then field name. The first
// statement is the one the profile records.
var statements = map[string]map[string][]Statement{
	"Rubin": {
		"MemoryGBps": {
			{"[vr]", "undated", "2026-11-16", 19200, `NVIDIA Rubin GPU: "288 GB HBM4 | 19.2 TB/s"`},
			{"[rubinarch]", "2026-07-21", "2026-11-16", 22000, `"up to 22 TB/s of peak bandwidth"`},
		},
		"NVLinkGBps": {
			{"[vr]", "undated", "2026-11-16", 3000, `NVIDIA Rubin GPU: "NVLink Bandwidth ... 3 TB/s"; the rack's 216 TB/s is 72 x 3`},
			{"[rubinarch]", "2026-07-21", "2026-11-16", 3600, `"NVLink 6 provides 3,600 GB/s scale-up bandwidth"`},
			{"[rubinplat]", "2026-01-05", "2026-11-16", 3600, `"3.6 TB/s of bidirectional GPU-to-GPU bandwidth per GPU"; its rack's "260 TB/s" is 72 x 3.6 = 259.2, rounded`},
		},
	},
}

// Statements returns every source's figure for product's field when the
// sources disagree, the recorded one first, or nil when they agree or
// only one source states it.
func Statements(product, field string) []Statement {
	return statements[product][field]
}

// Conflict describes product's field's disagreement, as "priced at [vr]
// 3000; [rubinarch] states 3600", or returns "" when there is none.
func Conflict(product, field string) string {
	s := Statements(product, field)
	if len(s) < 2 {
		return ""
	}
	msg := fmt.Sprintf("%s %s priced at %s %v", product, field, s[0].Source, s[0].Figure)
	for _, o := range s[1:] {
		msg += fmt.Sprintf("; %s (%s) states %v", o.Source, o.Published, o.Figure)
	}
	return msg
}
