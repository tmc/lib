package nvl72

// The status words that report readiness. Read retains every status as
// the producer reported it and judges none; callers that do judge health
// compare against these, so that every caller accepts the same words. The
// specification example in testdata reports READY nodes, CONNECTED
// connections and a DEGRADED domain; a healthy domain reports UP.
const (
	DomainUp            = "UP"
	NodeReady           = "READY"
	ConnectionConnected = "CONNECTED"
)
