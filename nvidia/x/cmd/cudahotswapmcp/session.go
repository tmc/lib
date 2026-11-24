package main

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"sort"
	"strings"
	"sync"
	"time"

	"github.com/modelcontextprotocol/go-sdk/mcp"
	"github.com/tmc/lib/nvidia/x/compile/hotswap"
	"github.com/tmc/lib/nvidia/x/compile/hotswap/httpapi"
	"github.com/tmc/lib/nvidia/x/cuda/hotreload"
)

type notebookHypothesis struct {
	ID        string                  `json:"id"`
	Key       string                  `json:"key"`
	SlotName  string                  `json:"slot_name,omitempty"`
	Summary   string                  `json:"summary"`
	Source    string                  `json:"source,omitempty"`
	Launch    *hotreload.LaunchConfig `json:"launch,omitempty"`
	Fidelity  hotreload.FidelityLevel `json:"fidelity,omitempty"`
	Status    string                  `json:"status"`
	Notes     string                  `json:"notes,omitempty"`
	Evidence  string                  `json:"evidence,omitempty"`
	CreatedAt time.Time               `json:"created_at"`
	UpdatedAt time.Time               `json:"updated_at"`
}

type notebookAttempt struct {
	GenerationID    int                    `json:"generation_id"`
	HypothesisID    string                 `json:"hypothesis_id,omitempty"`
	SlotName        string                 `json:"slot_name,omitempty"`
	CandidateDigest string                 `json:"candidate_digest"`
	StagingRef      string                 `json:"staging_ref"`
	Status          string                 `json:"status"`
	Outcome         string                 `json:"outcome,omitempty"`
	Verdict         string                 `json:"verdict,omitempty"`
	Summary         string                 `json:"summary,omitempty"`
	Score           *hotreload.ScoreResult `json:"score,omitempty"`
	StartedAt       time.Time              `json:"started_at"`
	EndedAt         *time.Time             `json:"ended_at,omitempty"`
}

type notebookSession struct {
	runID       string
	goal        string
	device      string
	slotName    string
	status      string
	conclusion  string
	bestSummary string
	createdAt   time.Time
	concludedAt *time.Time

	sess       *hotreload.Session
	ratchet    *hotreload.Ratchet
	nextHyp    int
	hypotheses map[string]*notebookHypothesis
	hypOrder   []string
	attempts   map[int]*notebookAttempt
	attOrder   []int
}

// convergedEngine unifies the MCP server's hot-swap state onto
// nvidia/x/cuda/hotreload (Session, SlotRegistry, Ratchet, LazyPaneCache,
// LiveView) alongside the existing hotswap/httpapi proxy.
type convergedEngine struct {
	mu       sync.Mutex
	registry *hotreload.SlotRegistry
	panes    *hotreload.LazyPaneCache
	liveView *hotreload.LiveView
	sessions map[string]*notebookSession
	order    []string
	activeID string
}

func newConvergedEngine() *convergedEngine {
	reg := hotreload.NewSlotRegistry()
	_ = reg.Register(hotreload.GatherTopKSlot())
	panes := hotreload.NewLazyPaneCache(64)
	lv := hotreload.NewLiveView(hotreload.LiveViewConfig{
		AllowUnauthenticatedLoopback: true,
		PaneCache:                    panes,
	})
	return &convergedEngine{
		registry: reg,
		panes:    panes,
		liveView: lv,
		sessions: make(map[string]*notebookSession),
	}
}

// mirrorPush records a proxied push_kernel result into the active hotreload
// session and live view so both proxy calls and notebook tools share one engine.
func (e *convergedEngine) mirrorPush(q pushInput, resp httpapi.Response, callErr error) {
	e.mu.Lock()
	ns := e.sessions[e.activeID]
	e.mu.Unlock()
	if ns == nil {
		return
	}
	digest := hotreload.SourceSHA256(q.Source.Code)
	g := ns.sess.BeginAttempt(digest)
	g.Swap = "httpapi-push"
	switch {
	case callErr != nil:
		g.Status = hotreload.StatusSwapFailed
		g.Err = callErr.Error()
	case resp.Failure != nil:
		g.Status = hotreload.StatusSwapFailed
		g.Err = resp.Failure.Message
	case resp.Push != nil && resp.Push.Report.Outcome == hotswap.OutcomeOK:
		g.Status = hotreload.StatusOK
		g.ParityPassed = true
	case resp.Push != nil:
		g.Status = hotreload.StatusTestFailed
		g.Err = string(resp.Push.Report.Outcome)
	default:
		g.Status = hotreload.StatusOK
		g.ParityPassed = true
	}
	snap := ns.sess.Record(g, []hotreload.Pane{{Name: "C++", Text: q.Source.Code}})
	_ = e.liveView.Publish(snap)
}

func (e *convergedEngine) resolveLocked(runID string) (*notebookSession, error) {
	if runID == "" {
		runID = e.activeID
	}
	if runID == "" {
		return nil, errors.New("no active session; call session_start first")
	}
	ns, ok := e.sessions[runID]
	if !ok {
		return nil, fmt.Errorf("unknown session %q", runID)
	}
	return ns, nil
}

type sessionStartInput struct {
	RunID       string   `json:"run_id,omitempty"`
	Device      string   `json:"device,omitempty"`
	Elems       int      `json:"elems,omitempty"`
	SlotName    string   `json:"slot_name,omitempty"`
	Goal        string   `json:"goal,omitempty"`
	SeedRefuted []string `json:"seed_refuted,omitempty"`
}

type hypothesisAddInput struct {
	RunID    string                  `json:"run_id,omitempty"`
	ID       string                  `json:"id,omitempty"`
	Key      string                  `json:"key"`
	SlotName string                  `json:"slot_name,omitempty"`
	Summary  string                  `json:"summary"`
	Source   string                  `json:"source,omitempty"`
	Launch   *hotreload.LaunchConfig `json:"launch,omitempty"`
	Fidelity hotreload.FidelityLevel `json:"fidelity,omitempty"`
}

type hypothesisUpdateInput struct {
	RunID    string `json:"run_id,omitempty"`
	ID       string `json:"id"`
	Status   string `json:"status,omitempty"`
	Notes    string `json:"notes,omitempty"`
	Evidence string `json:"evidence,omitempty"`
}

type attemptBeginInput struct {
	RunID        string                  `json:"run_id,omitempty"`
	HypothesisID string                  `json:"hypothesis_id,omitempty"`
	SlotName     string                  `json:"slot_name,omitempty"`
	Source       string                  `json:"source,omitempty"`
	Launch       *hotreload.LaunchConfig `json:"launch,omitempty"`
	Digest       string                  `json:"digest,omitempty"`
}

type attemptEndInput struct {
	RunID        string                 `json:"run_id,omitempty"`
	GenerationID int                    `json:"generation_id"`
	Status       string                 `json:"status,omitempty"`
	Swap         string                 `json:"swap,omitempty"`
	ParityPassed bool                   `json:"parity_passed"`
	MaxErr       *float64               `json:"max_err,omitempty"`
	P50US        *float64               `json:"p50_us,omitempty"`
	P95US        *float64               `json:"p95_us,omitempty"`
	GBs          *float64               `json:"gbs,omitempty"`
	Regs         int                    `json:"regs,omitempty"`
	Err          string                 `json:"err,omitempty"`
	Outcome      string                 `json:"outcome,omitempty"`
	Summary      string                 `json:"summary,omitempty"`
	Score        *hotreload.ScoreResult `json:"score,omitempty"`
}

type sessionRefInput struct {
	RunID string `json:"run_id,omitempty"`
}

type sessionConcludeInput struct {
	RunID       string `json:"run_id,omitempty"`
	Conclusion  string `json:"conclusion"`
	BestSummary string `json:"best_summary,omitempty"`
}

func (e *convergedEngine) registerSessionTools(s *mcp.Server) {
	mcp.AddTool(s, &mcp.Tool{
		Name:        "session_start",
		Description: "Start a converged hot-reload optimization session with monotonic generation tracking and refuted-key memory.",
	}, func(_ context.Context, _ *mcp.CallToolRequest, q sessionStartInput) (*mcp.CallToolResult, any, error) {
		e.mu.Lock()
		defer e.mu.Unlock()
		var sess *hotreload.Session
		if q.RunID != "" {
			if _, exists := e.sessions[q.RunID]; exists {
				return result(nil, true, fmt.Errorf("session %q already exists", q.RunID))
			}
			sess = hotreload.NewSessionWithRunID(q.RunID, q.Device, q.Elems)
		} else {
			sess = hotreload.NewSession(q.Device, q.Elems)
		}
		slotName := q.SlotName
		if slotName == "" {
			slotName = "gatherTopK"
		}
		ratchet := hotreload.NewRatchet(hotreload.RatchetConfig{
			Session:  sess,
			Registry: e.registry,
		})
		ratchet.SeedRefuted(q.SeedRefuted...)

		ns := &notebookSession{
			runID:      sess.RunID(),
			goal:       q.Goal,
			device:     q.Device,
			slotName:   slotName,
			status:     "active",
			createdAt:  time.Now().UTC(),
			sess:       sess,
			ratchet:    ratchet,
			hypotheses: make(map[string]*notebookHypothesis),
			attempts:   make(map[int]*notebookAttempt),
		}
		e.sessions[ns.runID] = ns
		e.order = append(e.order, ns.runID)
		e.activeID = ns.runID

		out := map[string]any{
			"run_id":                ns.runID,
			"device":                ns.device,
			"slot_name":             ns.slotName,
			"goal":                  ns.goal,
			"status":                ns.status,
			"serving_generation_id": ns.sess.ServingGenerationID(),
			"refuted_keys":          ns.ratchet.RefutedKeys(),
		}
		if slot, ok := e.registry.Get(ns.slotName); ok {
			out["slot"] = slot.AgentView()
		}
		return result(out, false, nil)
	})

	mcp.AddTool(s, &mcp.Tool{
		Name:        "hypothesis_add",
		Description: "Add a candidate optimization hypothesis to the session notebook; rejects already-refuted keys.",
	}, func(_ context.Context, _ *mcp.CallToolRequest, q hypothesisAddInput) (*mcp.CallToolResult, any, error) {
		e.mu.Lock()
		defer e.mu.Unlock()
		ns, err := e.resolveLocked(q.RunID)
		if err != nil {
			return result(nil, true, err)
		}
		if strings.TrimSpace(q.Key) == "" {
			return result(nil, true, errors.New("hypothesis key is required"))
		}
		if ns.ratchet.IsRefuted(q.Key) {
			return result(nil, true, fmt.Errorf("%w: %s", hotreload.ErrHypothesisRefuted, q.Key))
		}
		id := q.ID
		if id == "" {
			ns.nextHyp++
			id = fmt.Sprintf("H%d", ns.nextHyp)
		}
		if _, exists := ns.hypotheses[id]; exists {
			return result(nil, true, fmt.Errorf("hypothesis %q already exists", id))
		}
		slotName := q.SlotName
		if slotName == "" {
			slotName = ns.slotName
		}
		var launch hotreload.LaunchConfig
		if q.Launch != nil {
			launch = *q.Launch
		}
		if err := ns.ratchet.Enqueue(hotreload.Hypothesis{
			ID:       id,
			Key:      q.Key,
			SlotName: slotName,
			Summary:  q.Summary,
			Source:   q.Source,
			Launch:   launch,
			Fidelity: q.Fidelity,
		}); err != nil {
			return result(nil, true, err)
		}
		now := time.Now().UTC()
		h := &notebookHypothesis{
			ID:        id,
			Key:       q.Key,
			SlotName:  slotName,
			Summary:   q.Summary,
			Source:    q.Source,
			Launch:    q.Launch,
			Fidelity:  q.Fidelity,
			Status:    hotreload.HypothesisQueued,
			CreatedAt: now,
			UpdatedAt: now,
		}
		ns.hypotheses[id] = h
		ns.hypOrder = append(ns.hypOrder, id)
		return result(h, false, nil)
	})

	mcp.AddTool(s, &mcp.Tool{
		Name:        "hypothesis_update",
		Description: "Update a hypothesis status, notes, or evidence; marking refuted blocks future retries of its key.",
	}, func(_ context.Context, _ *mcp.CallToolRequest, q hypothesisUpdateInput) (*mcp.CallToolResult, any, error) {
		e.mu.Lock()
		defer e.mu.Unlock()
		ns, err := e.resolveLocked(q.RunID)
		if err != nil {
			return result(nil, true, err)
		}
		h, ok := ns.hypotheses[q.ID]
		if !ok {
			return result(nil, true, fmt.Errorf("unknown hypothesis %q", q.ID))
		}
		if q.Status != "" {
			h.Status = q.Status
		}
		if q.Notes != "" {
			h.Notes = q.Notes
		}
		if q.Evidence != "" {
			h.Evidence = q.Evidence
		}
		h.UpdatedAt = time.Now().UTC()
		if h.Status == hotreload.HypothesisRefuted {
			ns.ratchet.SeedRefuted(h.Key)
		}
		return result(h, false, nil)
	})

	mcp.AddTool(s, &mcp.Tool{
		Name:        "attempt_begin",
		Description: "Begin a monotonic generation attempt, validating candidate source and launch bounds when provided.",
	}, func(_ context.Context, _ *mcp.CallToolRequest, q attemptBeginInput) (*mcp.CallToolResult, any, error) {
		e.mu.Lock()
		defer e.mu.Unlock()
		ns, err := e.resolveLocked(q.RunID)
		if err != nil {
			return result(nil, true, err)
		}
		slotName := q.SlotName
		if slotName == "" {
			slotName = ns.slotName
		}
		digest := q.Digest
		if q.Source != "" {
			if slot, ok := e.registry.Get(slotName); ok {
				launch := slot.Launch
				if q.Launch != nil {
					launch = *q.Launch
				}
				validatedDigest, err := e.registry.ValidateCandidate(slotName, q.Source, launch)
				if err != nil {
					return result(nil, true, err)
				}
				digest = validatedDigest
			} else if digest == "" {
				digest = hotreload.SourceSHA256(q.Source)
			}
		}
		if digest == "" {
			digest = hotreload.SourceSHA256(fmt.Sprintf("%s:%d", ns.runID, time.Now().UnixNano()))
		}
		g := ns.sess.BeginAttempt(digest)
		short := digest
		if len(short) > 12 {
			short = short[:12]
		}
		stagingRef := fmt.Sprintf("refs/staging/%s/gen-%d-%s", ns.runID, g.ID, short)
		att := &notebookAttempt{
			GenerationID:    g.ID,
			HypothesisID:    q.HypothesisID,
			SlotName:        slotName,
			CandidateDigest: digest,
			StagingRef:      stagingRef,
			Status:          "running",
			StartedAt:       time.Now().UTC(),
		}
		ns.attempts[g.ID] = att
		ns.attOrder = append(ns.attOrder, g.ID)
		if q.HypothesisID != "" {
			if h, ok := ns.hypotheses[q.HypothesisID]; ok {
				h.Status = hotreload.HypothesisRunning
				h.UpdatedAt = time.Now().UTC()
			}
		}
		return result(map[string]any{
			"run_id":        ns.runID,
			"generation_id": g.ID,
			"digest":        digest,
			"wall_anchor":   g.WallAnchor,
			"staging_ref":   stagingRef,
		}, false, nil)
	})

	mcp.AddTool(s, &mcp.Tool{
		Name:        "attempt_end",
		Description: "Record the outcome and metrics of a generation attempt and publish the updated hot-reload snapshot.",
	}, func(_ context.Context, _ *mcp.CallToolRequest, q attemptEndInput) (*mcp.CallToolResult, any, error) {
		e.mu.Lock()
		defer e.mu.Unlock()
		ns, err := e.resolveLocked(q.RunID)
		if err != nil {
			return result(nil, true, err)
		}
		att, ok := ns.attempts[q.GenerationID]
		if !ok {
			return result(nil, true, fmt.Errorf("unknown generation_id %d", q.GenerationID))
		}
		status := q.Status
		if status == "" {
			if q.ParityPassed && q.Err == "" {
				status = hotreload.StatusOK
			} else {
				status = hotreload.StatusTestFailed
			}
		}
		swap := q.Swap
		if swap == "" {
			swap = "mcp"
		}
		g := hotreload.Generation{
			ID:           q.GenerationID,
			Digest:       att.CandidateDigest,
			Status:       status,
			Swap:         swap,
			ParityPassed: q.ParityPassed,
			MaxErr:       q.MaxErr,
			P50US:        q.P50US,
			P95US:        q.P95US,
			GBs:          q.GBs,
			Regs:         q.Regs,
			Err:          q.Err,
		}
		snap := ns.sess.Record(g, nil)
		_ = e.liveView.Publish(snap)

		now := time.Now().UTC()
		att.Status = status
		att.Outcome = q.Outcome
		att.Summary = q.Summary
		att.EndedAt = &now
		if q.Score != nil {
			sc := *q.Score
			att.Score = &sc
			att.Verdict = sc.Verdict
			if att.Outcome == "" {
				att.Outcome = sc.Outcome
			}
		}
		if att.HypothesisID != "" {
			if h, ok := ns.hypotheses[att.HypothesisID]; ok {
				switch att.Outcome {
				case hotreload.OutcomeHelped:
					h.Status = hotreload.HypothesisAccepted
				case hotreload.OutcomeNoEffect, hotreload.OutcomeHurt, hotreload.OutcomeInvalid:
					h.Status = hotreload.HypothesisRefuted
					ns.ratchet.SeedRefuted(h.Key)
				default:
					if !q.ParityPassed || status != hotreload.StatusOK {
						h.Status = hotreload.HypothesisRefuted
						ns.ratchet.SeedRefuted(h.Key)
					}
				}
				h.UpdatedAt = now
			}
		}
		return result(map[string]any{
			"run_id":                ns.runID,
			"generation_id":         q.GenerationID,
			"serving_generation_id": snap.ServingGenerationID,
			"status":                status,
			"outcome":               att.Outcome,
			"verdict":               att.Verdict,
			"staging_ref":           att.StagingRef,
			"current":               snap.Current,
		}, false, nil)
	})

	mcp.AddTool(s, &mcp.Tool{
		Name:        "session_export_txtar",
		Description: "Export the session notebook (metadata, hypotheses, attempts, refuted keys, snapshot) in txtar format.",
	}, func(_ context.Context, _ *mcp.CallToolRequest, q sessionRefInput) (*mcp.CallToolResult, any, error) {
		e.mu.Lock()
		defer e.mu.Unlock()
		ns, err := e.resolveLocked(q.RunID)
		if err != nil {
			return result(nil, true, err)
		}
		archive := e.renderTxtarLocked(ns)
		return result(map[string]any{
			"run_id": ns.runID,
			"txtar":  archive,
		}, false, nil)
	})

	mcp.AddTool(s, &mcp.Tool{
		Name:        "session_conclude",
		Description: "Conclude an optimization session and record its final summary.",
	}, func(_ context.Context, _ *mcp.CallToolRequest, q sessionConcludeInput) (*mcp.CallToolResult, any, error) {
		e.mu.Lock()
		defer e.mu.Unlock()
		ns, err := e.resolveLocked(q.RunID)
		if err != nil {
			return result(nil, true, err)
		}
		now := time.Now().UTC()
		ns.status = "concluded"
		ns.conclusion = q.Conclusion
		ns.bestSummary = q.BestSummary
		ns.concludedAt = &now
		return result(map[string]any{
			"run_id":                ns.runID,
			"status":                ns.status,
			"conclusion":            ns.conclusion,
			"best_summary":          ns.bestSummary,
			"concluded_at":          now,
			"serving_generation_id": ns.sess.ServingGenerationID(),
			"attempt_count":         len(ns.attOrder),
			"refuted_keys":          ns.ratchet.RefutedKeys(),
		}, false, nil)
	})

	mcp.AddTool(s, &mcp.Tool{
		Name:        "session_list",
		Description: "List all hot-reload optimization sessions managed by this MCP server.",
	}, func(_ context.Context, _ *mcp.CallToolRequest, _ emptyInput) (*mcp.CallToolResult, any, error) {
		e.mu.Lock()
		defer e.mu.Unlock()
		items := make([]map[string]any, 0, len(e.order))
		for _, id := range e.order {
			ns := e.sessions[id]
			items = append(items, map[string]any{
				"run_id":                ns.runID,
				"active":                id == e.activeID,
				"status":                ns.status,
				"goal":                  ns.goal,
				"device":                ns.device,
				"slot_name":             ns.slotName,
				"serving_generation_id": ns.sess.ServingGenerationID(),
				"hypothesis_count":      len(ns.hypOrder),
				"attempt_count":         len(ns.attOrder),
				"created_at":            ns.createdAt,
			})
		}
		return result(map[string]any{
			"active_run_id": e.activeID,
			"sessions":      items,
		}, false, nil)
	})

	mcp.AddTool(s, &mcp.Tool{
		Name:        "session_read",
		Description: "Read the full state of a hot-reload optimization session including snapshot, hypotheses, attempts, and refuted keys.",
	}, func(_ context.Context, _ *mcp.CallToolRequest, q sessionRefInput) (*mcp.CallToolResult, any, error) {
		e.mu.Lock()
		defer e.mu.Unlock()
		ns, err := e.resolveLocked(q.RunID)
		if err != nil {
			return result(nil, true, err)
		}
		hyps := make([]*notebookHypothesis, 0, len(ns.hypOrder))
		for _, id := range ns.hypOrder {
			hyps = append(hyps, ns.hypotheses[id])
		}
		atts := make([]*notebookAttempt, 0, len(ns.attOrder))
		for _, id := range ns.attOrder {
			atts = append(atts, ns.attempts[id])
		}
		return result(map[string]any{
			"run_id":       ns.runID,
			"status":       ns.status,
			"goal":         ns.goal,
			"device":       ns.device,
			"slot_name":    ns.slotName,
			"conclusion":   ns.conclusion,
			"best_summary": ns.bestSummary,
			"created_at":   ns.createdAt,
			"concluded_at": ns.concludedAt,
			"snapshot":     ns.sess.Snapshot(),
			"hypotheses":   hyps,
			"attempts":     atts,
			"refuted_keys": ns.ratchet.RefutedKeys(),
		}, false, nil)
	})
}

func (e *convergedEngine) renderTxtarLocked(ns *notebookSession) string {
	var b strings.Builder
	writeFile := func(name, content string) {
		fmt.Fprintf(&b, "-- %s --\n", name)
		b.WriteString(content)
		if !strings.HasSuffix(content, "\n") {
			b.WriteByte('\n')
		}
	}

	meta := map[string]any{
		"run_id":                ns.runID,
		"status":                ns.status,
		"goal":                  ns.goal,
		"device":                ns.device,
		"slot_name":             ns.slotName,
		"serving_generation_id": ns.sess.ServingGenerationID(),
		"conclusion":            ns.conclusion,
		"best_summary":          ns.bestSummary,
		"created_at":            ns.createdAt,
		"concluded_at":          ns.concludedAt,
	}
	if raw, err := json.MarshalIndent(meta, "", "  "); err == nil {
		writeFile("session.json", string(raw))
	}

	hyps := make([]*notebookHypothesis, 0, len(ns.hypOrder))
	for _, id := range ns.hypOrder {
		hyps = append(hyps, ns.hypotheses[id])
	}
	if raw, err := json.MarshalIndent(hyps, "", "  "); err == nil {
		writeFile("hypotheses.json", string(raw))
	}

	atts := make([]*notebookAttempt, 0, len(ns.attOrder))
	for _, id := range ns.attOrder {
		atts = append(atts, ns.attempts[id])
	}
	if raw, err := json.MarshalIndent(atts, "", "  "); err == nil {
		writeFile("attempts.json", string(raw))
	}

	refuted := ns.ratchet.RefutedKeys()
	sort.Strings(refuted)
	writeFile("refuted.txt", strings.Join(refuted, "\n"))

	if raw, err := json.MarshalIndent(ns.sess.Snapshot(), "", "  "); err == nil {
		writeFile("snapshot.json", string(raw))
	}
	return b.String()
}
