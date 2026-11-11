package dcgm

// CheckHealth reports the health of the entities in group, as watched by the
// health systems the host engine has enabled for it (see [Handle.HealthGet]).
// It returns the overall result and one incident per problem found; a healthy
// group has no incidents.
//
// CheckHealth reads the watches; it does not create them. A group with no
// health systems watched reports pass.
func (h Handle) CheckHealth(group GpuGrp) (HealthWatchResults, []IncidentInfo, error) {
	r := &HealthResponse{Version: HealthResponseVersion5}
	if err := HealthCheck(h, group, r); err != nil {
		return 0, nil, err
	}
	return r.OverallHealth, r.incidents(), nil
}

// incidents returns a copy of the incidents r reports. The count is the
// library's word and nothing stops it from exceeding the array, so it is
// bounded by the array rather than trusted. The copy keeps a caller holding a
// few incidents from keeping the whole response alive.
func (r *HealthResponse) incidents() []IncidentInfo {
	n := len(r.Incidents)
	if r.IncidentCount < uint32(n) {
		n = int(r.IncidentCount)
	}
	return append([]IncidentInfo(nil), r.Incidents[:n]...)
}
