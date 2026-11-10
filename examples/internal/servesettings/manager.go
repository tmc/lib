package servesettings

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"reflect"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"
)

// Transition prepares a candidate and calls activate once while holding the
// backend's step boundary. It must return nil after calling activate. Failed
// preparation must leave the backend unchanged and must not call activate.
type Transition func(context.Context, *Snapshot, *Snapshot, func()) error

// ImmediateTransition activates settings for backends needing no preparation.
func ImmediateTransition(ctx context.Context, prev, next *Snapshot, activate func()) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	activate()
	return nil
}

type Options struct {
	Bootstrap        map[string]any
	BootstrapSources map[string]string
	AdminToken       string
	Transition       Transition
}
type Update struct {
	SourceError string         `json:"-"`
	Layer       string         `json:"layer"`
	Version     string         `json:"version"`
	Values      map[string]any `json:"values"`
	Replace     bool           `json:"replace,omitempty"`
	Reply       chan Result    `json:"-"`
}
type Result struct {
	ACK        bool   `json:"ack"`
	Generation uint64 `json:"generation"`
	Version    string `json:"version"`
	Error      string `json:"error,omitempty"`
}
type NACK struct {
	Version   string    `json:"version"`
	Layer     string    `json:"layer"`
	Error     string    `json:"error"`
	Timestamp time.Time `json:"timestamp"`
}
type ResourceStatus struct {
	Value                any               `json:"value"`
	Version              string            `json:"version"`
	Sources              map[string]string `json:"sources"`
	LastUpdatedAt        time.Time         `json:"last_updated_at"`
	LastNACK             *NACK             `json:"last_nack,omitempty"`
	WarmDurationMS       float64           `json:"warm_duration_ms"`
	ActivationGeneration uint64            `json:"activation_generation"`
	ACKCount             uint64            `json:"ack_count"`
	NACKCount            uint64            `json:"nack_count"`
}
type Dump struct {
	Generation uint64                    `json:"generation"`
	Resources  map[string]ResourceStatus `json:"resources"`
	ACKCount   uint64                    `json:"ack_count"`
	NACKCount  uint64                    `json:"nack_count"`
	LastNACK   *NACK                     `json:"last_nack,omitempty"`
}

type Manager struct {
	live             atomic.Pointer[Snapshot]
	mu               sync.Mutex
	layers           map[string]map[string]any
	bootstrapSources map[string]string
	status           map[string]ResourceStatus
	transition       Transition
	token            string
	ack, nack        uint64
	lastNACK         *NACK
}

func New(opts Options) (*Manager, error) {
	m := &Manager{layers: map[string]map[string]any{"defaults": {}, "bootstrap": {}, "file": {}, "admin": {}}, bootstrapSources: map[string]string{}, status: map[string]ResourceStatus{}, transition: opts.Transition, token: opts.AdminToken}
	for _, sp := range Specs() {
		m.layers["defaults"][sp.Key] = sp.Default
	}
	for k, v := range opts.Bootstrap {
		sp, ok := findSpec(k)
		if !ok {
			return nil, fmt.Errorf("unknown setting %s", k)
		}
		value, err := normalizeValue(sp, v)
		if err != nil {
			return nil, err
		}
		m.layers["bootstrap"][k] = value
	}
	for k, v := range opts.BootstrapSources {
		m.bootstrapSources[k] = v
	}
	if opts.AdminToken != "" {
		m.layers["bootstrap"]["server.admin_token"] = opts.AdminToken
	}
	s, err := m.merge(m.layers)
	if err != nil {
		return nil, err
	}
	if err = s.Validate(); err != nil {
		return nil, err
	}
	s.Generation = 1
	s.ActivationGeneration = 1
	s.UpdatedAt = time.Now().UTC()
	for _, r := range resourceNames {
		setVersion(s, r, "bootstrap")
		m.status[r] = ResourceStatus{Version: "bootstrap", LastUpdatedAt: s.UpdatedAt, ActivationGeneration: 1}
	}
	m.token = s.Server.AdminToken
	m.live.Store(s)
	return m, nil
}

// Snapshot returns the current immutable snapshot. Call once per step and
// retain that pointer throughout the step; callers must not modify it.
func (m *Manager) Snapshot() *Snapshot        { return m.live.Load() }
func (m *Manager) SetTransition(t Transition) { m.mu.Lock(); defer m.mu.Unlock(); m.transition = t }
func (m *Manager) Apply(ctx context.Context, u Update) Result {
	m.mu.Lock()
	defer m.mu.Unlock()
	prev := m.live.Load()
	u.Version = m.scrub(u.Version, u.Values)
	result := Result{Generation: prev.Generation, Version: u.Version}
	touched := map[string]any{}
	for k, v := range u.Values {
		touched[k] = v
	}
	if u.Replace {
		for k, v := range m.layers[u.Layer] {
			touched[k] = v
		}
	}
	reject := func(err error) Result {
		msg := m.scrub(err.Error(), u.Values)
		n := &NACK{u.Version, u.Layer, msg, time.Now().UTC()}
		m.nack++
		m.lastNACK = n
		for _, r := range touchedResources(touched) {
			st := m.status[r]
			st.LastNACK = n
			st.NACKCount++
			m.status[r] = st
		}
		result.Error = msg
		return result
	}
	if err := ctx.Err(); err != nil {
		return reject(err)
	}
	if u.Layer != "file" && u.Layer != "admin" {
		return reject(errors.New("settings update layer must be file or admin"))
	}
	if u.Version == "" {
		return reject(errors.New("settings update version is required"))
	}
	if u.SourceError != "" {
		return reject(errors.New(u.SourceError))
	}
	layers := cloneLayers(m.layers)
	vals := layers[u.Layer]
	if u.Replace {
		vals = map[string]any{}
		layers[u.Layer] = vals
	}
	for k, v := range u.Values {
		sp, ok := findSpec(k)
		if !ok {
			return reject(fmt.Errorf("unknown setting %s", k))
		}
		if sp.Mutability == "restart_only" {
			return reject(fmt.Errorf("%s requires restart: %s", k, sp.RestartReason))
		}
		if v == nil {
			delete(vals, k)
		} else {
			value, err := normalizeValue(sp, v)
			if err != nil {
				return reject(err)
			}
			vals[k] = value
		}
	}
	next, err := m.merge(layers)
	if err != nil {
		return reject(err)
	}
	if err = next.Validate(); err != nil {
		return reject(err)
	}
	next.Generation = prev.Generation + 1
	next.ActivationGeneration = next.Generation
	next.UpdatedAt = time.Now().UTC()
	for _, r := range resourceNames {
		setVersion(next, r, versionOf(prev, r))
	}
	for _, r := range touchedResources(touched) {
		setVersion(next, r, u.Version)
	}
	if m.transition == nil {
		return reject(errors.New("runtime settings unsupported by this backend"))
	}
	started := time.Now()
	activated := false
	activate := func() {
		if activated {
			return
		}
		next.WarmDurationMS = float64(time.Since(started)) / float64(time.Millisecond)
		m.live.Store(next)
		activated = true
	}
	err = m.transition(ctx, prev, next, activate)
	if err != nil {
		if activated {
			m.live.Store(prev)
		}
		return reject(fmt.Errorf("prepare settings: %w", err))
	}
	if !activated {
		return reject(errors.New("settings transition did not activate"))
	}
	m.layers = layers
	m.ack++
	for _, r := range touchedResources(touched) {
		st := m.status[r]
		st.Version = versionOf(next, r)
		st.LastUpdatedAt = next.UpdatedAt
		st.WarmDurationMS = next.WarmDurationMS
		st.ActivationGeneration = next.Generation
		st.ACKCount++
		m.status[r] = st
	}
	result.ACK = true
	result.Generation = next.Generation
	return result
}

var resourceNames = []string{"scheduler", "prefill", "admission", "tracing", "sampling", "model", "server", "compiler"}

func resource(s *Snapshot, name string) reflect.Value {
	return reflect.ValueOf(s).Elem().FieldByName(strings.ToUpper(name[:1]) + name[1:])
}
func setVersion(s *Snapshot, r, v string)    { resource(s, r).FieldByName("Version").SetString(v) }
func versionOf(s *Snapshot, r string) string { return resource(s, r).FieldByName("Version").String() }
func findSpec(k string) (Spec, bool) {
	for _, s := range Specs() {
		if s.Key == k {
			return s, true
		}
	}
	return Spec{}, false
}
func touchedResources(values map[string]any) []string {
	seen := map[string]bool{}
	for k := range values {
		if sp, ok := findSpec(k); ok {
			seen[sp.Resource] = true
		}
	}
	var rs []string
	for _, r := range resourceNames {
		if seen[r] {
			rs = append(rs, r)
		}
	}
	return rs
}
func cloneLayers(in map[string]map[string]any) map[string]map[string]any {
	out := map[string]map[string]any{}
	for k, v := range in {
		out[k] = map[string]any{}
		for f, x := range v {
			out[k][f] = x
		}
	}
	return out
}
func (m *Manager) merge(layers map[string]map[string]any) (*Snapshot, error) {
	s := &Snapshot{Sources: map[string]string{}}
	for _, layer := range []string{"defaults", "bootstrap", "file", "admin"} {
		for k, v := range layers[layer] {
			sp, ok := findSpec(k)
			if !ok {
				return nil, fmt.Errorf("unknown setting %s", k)
			}
			field := resource(s, sp.Resource).FieldByName(sp.Field)
			if !field.IsValid() {
				return nil, fmt.Errorf("registry field %s.%s missing", sp.Resource, sp.Field)
			}
			b, err := json.Marshal(v)
			if err != nil {
				return nil, fmt.Errorf("%s: invalid value", k)
			}
			if err = json.Unmarshal(b, field.Addr().Interface()); err != nil {
				return nil, fmt.Errorf("%s: expected %s", k, field.Type())
			}
			source := layer
			if layer == "defaults" {
				source = "default"
			}
			if layer == "bootstrap" {
				source = m.bootstrapSources[k]
				if source == "" {
					source = "bootstrap_flag"
				}
			}
			s.Sources[k] = source
		}
	}
	return s, nil
}
func (m *Manager) scrub(msg string, values map[string]any) string {
	secrets := []string{m.token}
	for _, sp := range Specs() {
		if sp.Secret {
			for _, layer := range m.layers {
				if v, ok := layer[sp.Key].(string); ok {
					secrets = append(secrets, v)
				}
			}
			if v, ok := values[sp.Key].(string); ok {
				secrets = append(secrets, v)
			}
		}
	}
	for _, s := range secrets {
		if s != "" {
			msg = strings.ReplaceAll(msg, s, "***")
		}
	}
	return msg
}

// BootstrapEnvironment reads only environment aliases declared in Specs.
// Explicit flags take precedence over the process environment.
func BootstrapEnvironment(flags map[string]string) (map[string]any, map[string]string, error) {
	return BootstrapValues(flags, os.LookupEnv)
}

// BootstrapValues parses explicit flags and environment values. Flags take
// precedence over environment aliases; absent inputs retain registry defaults.
func BootstrapValues(flags map[string]string, lookup func(string) (string, bool)) (map[string]any, map[string]string, error) {
	values := map[string]any{}
	sources := map[string]string{}
	for _, sp := range Specs() {
		raw, ok := flags[sp.Flag]
		source := "bootstrap_flag"
		if sp.Flag == "" {
			ok = false
		}
		if !ok && lookup != nil {
			for _, env := range sp.Env {
				if v, present := lookup(env); present && v != "" {
					raw = v
					ok = true
					source = "bootstrap_env"
					break
				}
			}
		}
		if !ok {
			continue
		}
		var v any
		var err error
		switch sp.Type {
		case "bool":
			if raw == "0" {
				raw = "false"
			}
			if raw == "1" {
				raw = "true"
			}
			v, err = strconv.ParseBool(raw)
		case "int":
			v, err = strconv.Atoi(raw)
		case "int64":
			if strings.HasSuffix(sp.Range, "duration flag") {
				// flag.Duration formats explicit CLI values with units. The snapshot
				// retains primitive nanoseconds; numeric bootstrap values also use ns.
				var duration time.Duration
				duration, err = time.ParseDuration(raw)
				if err == nil {
					v = int64(duration)
				} else {
					v, err = strconv.ParseInt(raw, 10, 64)
				}
			} else {
				v, err = strconv.ParseInt(raw, 10, 64)
			}
		case "float64", "float32":
			v, err = strconv.ParseFloat(raw, 64)
		default:
			v = raw
		}
		if err != nil {
			return nil, nil, fmt.Errorf("%s: invalid %s", sp.Key, sp.Type)
		}
		values[sp.Key] = v
		sources[sp.Key] = source
	}

	for _, key := range []string{"trace.iket_otlp_out", "trace.iket_perfetto_out"} {
		if out, ok := values[key].(string); ok && out != "" {
			values["trace.iket_substages"] = true
			sources["trace.iket_substages"] = sources[key]
			if _, explicit := values["trace.iket_enabled"]; !explicit {
				values["trace.iket_enabled"] = true
				sources["trace.iket_enabled"] = sources[key]
			}
		}
	}
	return values, sources, nil
}

func normalizeValue(sp Spec, v any) (any, error) {
	s := &Snapshot{}
	field := resource(s, sp.Resource).FieldByName(sp.Field)
	if !field.IsValid() {
		return nil, fmt.Errorf("registry field %s.%s missing", sp.Resource, sp.Field)
	}
	b, err := json.Marshal(v)
	if err != nil {
		return nil, fmt.Errorf("%s: invalid value", sp.Key)
	}
	if err = json.Unmarshal(b, field.Addr().Interface()); err != nil {
		return nil, fmt.Errorf("%s: expected %s", sp.Key, field.Type())
	}
	return field.Interface(), nil
}
