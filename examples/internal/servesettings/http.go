package servesettings

import (
	"crypto/subtle"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strings"
	"time"
)

func (m *Manager) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	token := r.Header.Get("X-Llama-Admin-Token")
	if m.token == "" || subtle.ConstantTimeCompare([]byte(token), []byte(m.token)) != 1 {
		http.Error(w, "forbidden", http.StatusForbidden)
		return
	}
	w.Header().Set("Content-Type", "application/json")
	switch r.URL.Path {
	case "/debug/settings":
		if r.Method == http.MethodGet {
			s := m.live.Load()
			type row struct {
				Spec
				Value  any    `json:"value"`
				Source string `json:"source"`
			}
			var rows []row
			for _, sp := range Specs() {
				v := fieldValue(s, sp)
				if sp.Secret {
					v = "***"
					sp.Default = "***"
				}
				rows = append(rows, row{sp, v, s.Sources[sp.Key]})
			}
			json.NewEncoder(w).Encode(map[string]any{"generation": s.Generation, "settings": rows})
			return
		}
		if r.Method != http.MethodPatch {
			w.WriteHeader(http.StatusMethodNotAllowed)
			return
		}
		version := r.Header.Get("X-Llama-Settings-Version")
		if version == "" {
			version = fmt.Sprintf("admin-%d", time.Now().UnixNano())
		}
		rejectBody := func(message string) {
			result := m.Apply(r.Context(), Update{Layer: "admin", Version: version, SourceError: message})
			w.WriteHeader(http.StatusBadRequest)
			json.NewEncoder(w).Encode(result)
		}
		var values map[string]any
		dec := json.NewDecoder(io.LimitReader(r.Body, 1<<20))
		dec.UseNumber()
		if err := dec.Decode(&values); err != nil {
			rejectBody("invalid settings JSON")
			return
		}
		if err := dec.Decode(new(any)); err != io.EOF {
			rejectBody("settings body must contain one JSON object")
			return
		}
		if values == nil {
			rejectBody("settings body must be an object")
			return
		}
		result := m.Apply(r.Context(), Update{Layer: "admin", Version: version, Values: values})
		if !result.ACK {
			w.WriteHeader(http.StatusBadRequest)
		}
		json.NewEncoder(w).Encode(result)
	case "/debug/config_dump":
		if r.Method != http.MethodGet {
			w.WriteHeader(http.StatusMethodNotAllowed)
			return
		}
		json.NewEncoder(w).Encode(m.ConfigDump())
	case "/debug/runtime":
		if r.Method != http.MethodGet {
			w.WriteHeader(http.StatusMethodNotAllowed)
			return
		}
		json.NewEncoder(w).Encode(m.Runtime())
	default:
		http.NotFound(w, r)
	}
}
func fieldValue(s *Snapshot, sp Spec) any {
	return resource(s, sp.Resource).FieldByName(sp.Field).Interface()
}
func redactSnapshot(s *Snapshot) *Snapshot {
	copy := *s
	copy.Sources = map[string]string{}
	for k, v := range s.Sources {
		copy.Sources[k] = v
	}
	for _, sp := range Specs() {
		if sp.Secret {
			resource(&copy, sp.Resource).FieldByName(sp.Field).SetString("***")
		}
	}
	return &copy
}
func (m *Manager) ConfigDump() Dump {
	m.mu.Lock()
	defer m.mu.Unlock()
	s := redactSnapshot(m.live.Load())
	d := Dump{Generation: s.Generation, Resources: map[string]ResourceStatus{}, ACKCount: m.ack, NACKCount: m.nack, LastNACK: m.lastNACK}
	for _, r := range resourceNames {
		st := m.status[r]
		st.Value = resource(s, r).Interface()
		st.Sources = map[string]string{}
		for _, sp := range Specs() {
			if sp.Resource == r {
				st.Sources[sp.Key] = s.Sources[sp.Key]
			}
		}
		d.Resources[r] = st
	}
	return d
}
func (m *Manager) Runtime() map[string]any {
	m.mu.Lock()
	defer m.mu.Unlock()
	layers := cloneLayers(m.layers)
	for _, sp := range Specs() {
		if sp.Secret {
			for _, layer := range layers {
				if _, ok := layer[sp.Key]; ok {
					layer[sp.Key] = "***"
				}
			}
		}
	}
	s := redactSnapshot(m.live.Load())
	effective := map[string]any{}
	for _, sp := range Specs() {
		effective[sp.Key] = fieldValue(s, sp)
	}
	return map[string]any{"generation": s.Generation, "layers": layers, "effective": effective, "sources": s.Sources}
}

// Versions returns the version of each typed resource in the snapshot.
func (s *Snapshot) Versions() map[string]string {
	out := map[string]string{}
	for _, r := range resourceNames {
		out[r] = versionOf(s, r)
	}
	return out
}

// ResourceForKey reports the typed resource owning a setting.
func ResourceForKey(key string) string {
	sp, ok := findSpec(strings.TrimSpace(key))
	if !ok {
		return ""
	}
	return sp.Resource
}
