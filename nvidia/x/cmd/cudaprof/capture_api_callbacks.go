package main

import (
	"cmp"
	"encoding/json"
	"fmt"
	"slices"
)

// captureAPICallbacks is the reader's account of a capture taken with
// CUDAPROF_API_CALLBACKS=all, a diagnostic configuration. The agent then
// records every runtime and driver call through CUPTI's callback API, one
// record per call at its exit, beside the API records CUPTI's activity API
// delivers. This puts the two side by side.
//
// App and Agent count the callback records of the target's calls and of
// the agent's own (its module, parameter and stream-capture queries).
// Joined counts the target's calls whose activity API record, the same
// domain and correlation id, is in the journal; the rest of App is not
// joined. AgentActivity counts the activity API records that are the
// agent's own calls, which the callback records are what identifies.
//
// CBIDs has one entry per cbid the target called, and CallbackOnly names
// the cbids with callbacks and neither an activity API record nor an
// api_calls count: calls the activity API did not report at all.
// ActivityShort names those it reported fewer of than were called.
//
// Producer is the agent's own count of the calls it recorded and Dropped
// the records the ring had no room for; Incomplete says the journal holds
// another number than the two leave.
type captureAPICallbacks struct {
	App           uint64                    `json:"app"`
	Agent         uint64                    `json:"agent"`
	Joined        uint64                    `json:"joined"`
	AgentActivity uint64                    `json:"agent_activity"`
	CBIDs         []captureAPICallbackCBID  `json:"cbids,omitempty"`
	CallbackOnly  []string                  `json:"callback_only,omitempty"`
	ActivityShort []string                  `json:"activity_short,omitempty"`
	Producer      *captureAPICallbackTotals `json:"producer,omitempty"`
	Dropped       uint64                    `json:"dropped"`
	Incomplete    bool                      `json:"incomplete,omitempty"`
}

// captureAPICallbackCBID compares one cbid's callbacks with what the
// activity API delivered for it: Records, the activity API records that are
// not the agent's own, and Counted, the cbid's api_calls count under the
// default referenced mode, which cannot tell the agent's calls apart.
type captureAPICallbackCBID struct {
	Domain    string `json:"domain"`
	CBID      uint32 `json:"cbid"`
	Name      string `json:"name"`
	Callbacks uint64 `json:"callbacks"`
	Joined    uint64 `json:"joined"`
	Records   uint64 `json:"records"`
	Counted   uint64 `json:"counted"`
}

// captureAPICallbackTotals is the finalized record's api_callbacks.
type captureAPICallbackTotals struct {
	Mode    string            `json:"mode"`
	App     captureDomainPair `json:"app"`
	Agent   captureDomainPair `json:"agent"`
	NoEnter uint64            `json:"no_enter"`
}

type captureDomainPair struct {
	Runtime uint64 `json:"runtime"`
	Driver  uint64 `json:"driver"`
}

// captureAPICallbackRecord is one api_callback record.
type captureAPICallbackRecord struct {
	Kind        string `json:"kind"`
	Domain      string `json:"domain"`
	CBID        uint32 `json:"cbid"`
	Name        string `json:"name"`
	Correlation uint32 `json:"correlation"`
	TID         uint64 `json:"tid"`
	Start       uint64 `json:"start"`
	End         uint64 `json:"end"`
	Result      *int64 `json:"result"`
	Agent       bool   `json:"agent"`
}

// apiCallbackRecords collects one journal's api_callback records.
type apiCallbackRecords []captureAPICallbackRecord

func (s *apiCallbackRecords) add(raw []byte) error {
	var r captureAPICallbackRecord
	if err := json.Unmarshal(raw, &r); err != nil {
		return fmt.Errorf("decode api_callback record: %w", err)
	}
	if r.Kind != "api_callback" || (r.Domain != "runtime" && r.Domain != "driver") {
		return fmt.Errorf("untyped api_callback record")
	}
	if r.Start > r.End {
		return fmt.Errorf("api_callback record %s %d ends before it starts", r.Domain, r.Correlation)
	}
	*s = append(*s, r)
	return nil
}

type apiKey struct {
	domain      string
	correlation uint32
}

type cbidKey struct {
	domain string
	cbid   uint32
}

// joinAPICallbacks joins one journal's callback records to its activity
// API records and api_calls counts. totals and dropped come from its
// finalized record, if it has one.
func joinAPICallbacks(callbacks apiCallbackRecords, apis []captureAPI, calls *captureAPICalls, totals *captureAPICallbackTotals, dropped uint64) captureAPICallbacks {
	j := captureAPICallbacks{Producer: totals, Dropped: dropped}
	agent := map[apiKey]bool{}
	for _, r := range callbacks {
		if r.Agent {
			agent[apiKey{r.Domain, r.Correlation}] = true
		}
	}
	activity := map[apiKey]bool{}
	records := map[cbidKey]uint64{}
	for _, a := range apis {
		k := apiKey{a.Domain, a.Correlation}
		if agent[k] {
			j.AgentActivity++
			continue
		}
		activity[k] = true
		records[cbidKey{a.Domain, a.CallbackID}]++
	}
	byCBID := map[cbidKey]*captureAPICallbackCBID{}
	for _, r := range callbacks {
		if r.Agent {
			j.Agent++
			continue
		}
		j.App++
		k := cbidKey{r.Domain, r.CBID}
		c := byCBID[k]
		if c == nil {
			c = &captureAPICallbackCBID{Domain: r.Domain, CBID: r.CBID, Name: r.Name, Records: records[k]}
			if calls != nil {
				counted := calls.DriverCalls
				if r.Domain == "runtime" {
					counted = calls.RuntimeCalls
				}
				c.Counted = counted[r.CBID]
			}
			byCBID[k] = c
		}
		c.Callbacks++
		if activity[apiKey{r.Domain, r.Correlation}] {
			c.Joined++
			j.Joined++
		}
	}
	for _, c := range byCBID {
		j.CBIDs = append(j.CBIDs, *c)
	}
	j.finish()
	if totals != nil {
		recorded := totals.App.Runtime + totals.App.Driver + totals.Agent.Runtime + totals.Agent.Driver
		j.Incomplete = recorded < dropped || recorded-dropped != j.App+j.Agent
	}
	return j
}

// finish sorts CBIDs and derives the two lists from them.
func (j *captureAPICallbacks) finish() {
	slices.SortFunc(j.CBIDs, func(a, b captureAPICallbackCBID) int {
		return cmp.Or(cmp.Compare(a.Domain, b.Domain), cmp.Compare(a.CBID, b.CBID))
	})
	j.CallbackOnly, j.ActivityShort = nil, nil
	for _, c := range j.CBIDs {
		name := fmt.Sprintf("%s %s (%d)", c.Domain, c.Name, c.CBID)
		switch delivered := c.Records + c.Counted; {
		case delivered == 0:
			j.CallbackOnly = append(j.CallbackOnly, name)
		case delivered < c.Callbacks:
			j.ActivityShort = append(j.ActivityShort, name)
		}
	}
}

// add accumulates o into j, for a capture merged from several processes.
func (j *captureAPICallbacks) add(o *captureAPICallbacks) {
	if o == nil {
		return
	}
	j.App += o.App
	j.Agent += o.Agent
	j.Joined += o.Joined
	j.AgentActivity += o.AgentActivity
	j.Dropped += o.Dropped
	j.Incomplete = j.Incomplete || o.Incomplete
	if o.Producer != nil {
		if j.Producer == nil {
			j.Producer = &captureAPICallbackTotals{Mode: o.Producer.Mode}
		}
		p := j.Producer
		p.App.Runtime += o.Producer.App.Runtime
		p.App.Driver += o.Producer.App.Driver
		p.Agent.Runtime += o.Producer.Agent.Runtime
		p.Agent.Driver += o.Producer.Agent.Driver
		p.NoEnter += o.Producer.NoEnter
	}
	for _, c := range o.CBIDs {
		i := slices.IndexFunc(j.CBIDs, func(d captureAPICallbackCBID) bool { return d.Domain == c.Domain && d.CBID == c.CBID })
		if i < 0 {
			j.CBIDs = append(j.CBIDs, c)
			continue
		}
		d := &j.CBIDs[i]
		d.Callbacks += c.Callbacks
		d.Joined += c.Joined
		d.Records += c.Records
		d.Counted += c.Counted
	}
	j.finish()
}

// apiCallbacksNote is the capture's headline line about j.
func apiCallbacksNote(j *captureAPICallbacks) string {
	s := fmt.Sprintf("diagnostic configuration (CUDAPROF_API_CALLBACKS=all): %d target API call(s) recorded by callback, %d joined to an activity API record; %d of the agent's own", j.App, j.Joined, j.Agent)
	if n := len(j.CallbackOnly); n > 0 {
		s += fmt.Sprintf("; %d cbid(s) the activity API did not report: %s", n, j.CallbackOnly[0])
		if n > 1 {
			s += ", ..."
		}
	}
	if j.Dropped > 0 || j.Incomplete {
		s += fmt.Sprintf("; %d callback record(s) dropped", j.Dropped)
		if j.Incomplete {
			s += ", and the journal does not hold the rest"
		}
	}
	return s + "; its overhead is not the default configuration's"
}
