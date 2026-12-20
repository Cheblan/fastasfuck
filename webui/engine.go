// The engine runtime: its state, and one start / stop / switch at a time in the background.
package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"log"
	"net/http"
	"os"
	"os/exec"
	"time"
)

type engineState struct {
	Status    string   `json:"status"`
	Detail    *string  `json:"detail"`
	Profile   *string  `json:"profile"`
	Since     *float64 `json:"since"`
	ExitCode  *int     `json:"exit_code"`
	Stale     bool     `json:"stale"`
	Runtime   string   `json:"runtime"`
	Target    string   `json:"target"`
	Container string   `json:"container"`
	Guidance  string   `json:"guidance,omitempty"`
	CheckerOK bool     `json:"checker_ok"`
}

type health struct {
	code          int
	raw           json.RawMessage
	status, error string
}

// Its own transport: the environment's proxy settings don't apply to the engine.
var engineClient = &http.Client{Timeout: 2 * time.Second, Transport: &http.Transport{DisableKeepAlives: true}}

func optional(s string) *string {
	if s == "" {
		return nil
	}
	return &s
}

func getFromEngine(address, path string) (int, []byte, error) {
	response, err := engineClient.Get("http://" + address + path)
	if err != nil {
		return 0, nil, err
	}
	defer response.Body.Close()
	body, err := io.ReadAll(io.LimitReader(response.Body, 4<<20))
	return response.StatusCode, body, err
}

// fetchHealth returns nil unless something that looks like the engine answers /health.
func fetchHealth(address string) *health {
	if address == "" {
		return nil
	}
	code, body, err := getFromEngine(address, "/health")
	var fields struct {
		Status *string `json:"status"`
		Error  string  `json:"error"`
	}
	if err != nil || json.Unmarshal(body, &fields) != nil || fields.Status == nil {
		return nil
	}
	return &health{code, body, *fields.Status, fields.Error}
}

// engineAddress is where the engine listens, by the config it was started with.
func (a *app) engineAddress() string {
	data, err := os.ReadFile(a.activeConf())
	if err != nil {
		return ""
	}
	address, _ := a.address(data)
	return address
}

func (a *app) missing() string {
	return a.rt.missingMsg()
}

// snapshot is the "engine" object of /api/state and the engine's /health (nil if it doesn't answer).
func (a *app) snapshot() (engineState, json.RawMessage) {
	a.mu.Lock()
	phase, failure, failedRun, stoppedRun := a.phase, a.failure, a.failedRun, a.stoppedRun
	a.mu.Unlock()
	profile := a.active()
	s := engineState{Status: "stopped", Profile: optional(profile), Runtime: a.rt.kind(), Target: a.rt.target(),
		Container: a.rt.target(), CheckerOK: a.checkerOK()}
	var raw json.RawMessage
	c, err := a.rt.inspect()
	switch {
	case err != nil:
		s.Status, s.Detail, s.Guidance = "unavailable", optional(err.Error()), a.rt.unavailableHint()
	case c == nil:
		s.Status, s.Detail, s.Guidance = "missing", optional(a.missing()), a.rt.missingHint()
	case phase == "stopping" || c.Status == "stopping":
		s.Status, s.Since = "stopping", parseTime(c.StartedAt)
	case c.running():
		s.Status, s.Since = "starting", parseTime(c.StartedAt)
		if failedRun == c.StartedAt {
			s.Detail = optional(failure)
		}
		if h := fetchHealth(a.engineAddress()); h != nil {
			raw = h.raw
			if h.status == "error" {
				s.Status, s.Detail = "failed", optional(h.error)
			} else if h.code == http.StatusOK {
				s.Status = "running"
			}
		}
		if s.Status != "failed" && profile != "" {
			edited, err1 := a.read(profile)
			started, err2 := os.ReadFile(a.activeConf())
			s.Stale = err1 != nil || err2 != nil || !bytes.Equal(edited, started)
		}
	case phase == "starting":
		s.Status = "starting"
	default:
		if parseTime(c.StartedAt) != nil { // it has run
			s.ExitCode = &c.ExitCode
		}
		switch {
		case failure != "" && failedRun == c.StartedAt:
			s.Status, s.Detail = "failed", optional(failure)
		case s.ExitCode != nil && c.ExitCode != 0 && c.StartedAt != stoppedRun:
			detail := fmt.Sprintf("the engine exited with code %d", c.ExitCode)
			if c.OOMKilled {
				detail += " (out of memory)"
			} else if c.Error != "" {
				detail += ": " + c.Error
			}
			s.Status, s.Detail = "failed", &detail
		}
	}
	return s, raw
}

func (a *app) state() any {
	engine, raw := a.snapshot()
	env := runtimeEnvInfo{
		DeployMode: detectDeployMode(a.rt.kind(), fileExists, os.Getenv),
		WebuiUser:  currentProcessUser(),
	}
	if sup, ok := a.rt.(*supervisorRuntime); ok {
		if st, err := sup.inspect(); err == nil && st != nil {
			if st.DeployMode != "" {
				env.DeployMode = st.DeployMode
			}
			if st.EngineUser != "" {
				env.EngineUser = st.EngineUser
			}
		}
	}
	if env.EngineUser == "" && env.DeployMode == "systemd" {
		env.EngineUser = "faf"
	} else if env.EngineUser == "" && env.DeployMode == "bare" {
		env.EngineUser = env.WebuiUser
	}
	if env.DeployMode == "systemd" {
		_, err := exec.LookPath("faf-allow")
		env.HasAllowHelper = (err == nil)
	}
	profiles := []profileSummary{}
	for _, name := range a.names() {
		if summary, err := a.summaryWithEnv(name, env); err == nil { // else deleted or unreadable since the listing
			profiles = append(profiles, summary)
		}
	}
	return map[string]any{"engine": engine, "profiles": profiles, "health": raw, "env": env}
}

func (a *app) logs(tail int) (any, error) {
	lines, err := a.rt.logs(tail)
	if err != nil {
		return nil, fail(http.StatusServiceUnavailable, "%v", err)
	}
	return map[string]any{"lines": lines}, nil
}

func (a *app) metrics() metricsReply {
	none := metricsReply{Help: map[string]string{}, Type: map[string]string{}}
	c, err := a.rt.inspect()
	if err != nil || !c.running() {
		return none
	}
	code, body, err := getFromEngine(a.engineAddress(), "/metrics")
	if err != nil || code != http.StatusOK {
		return none
	}
	return parseMetrics(string(body))
}

// uses says whether name is about to be started, or is the active profile of a running engine.
func (a *app) uses(name string) bool {
	a.mu.Lock()
	busy, target := a.busy, a.target
	a.mu.Unlock()
	active := a.active()
	if target == name || (busy && active == name) {
		return true
	}
	if active != name {
		return false
	}
	c, err := a.rt.inspect()
	return err == nil && c.running() // unreachable: the engine reads its own copy, deleting can't hurt it
}

// action accepts a start / stop / restart and runs it in the background. name "" means the active profile.
func (a *app) action(action, name string) error {
	if action != "start" && action != "stop" && action != "restart" {
		return fail(http.StatusBadRequest, "action must be start, stop or restart")
	}
	a.actionMu.Lock()
	defer a.actionMu.Unlock()
	a.mu.Lock()
	busy := a.busy
	a.mu.Unlock()
	if busy {
		return fail(http.StatusConflict, "the engine is already stopping, starting or switching")
	}
	c, err := a.rt.inspect()
	if err != nil {
		return fail(http.StatusServiceUnavailable, "%v", err)
	}
	if c == nil {
		return fail(http.StatusServiceUnavailable, "%s", a.missing())
	}
	running := c.running()
	var data []byte
	if action == "stop" {
		name = ""
		if !running {
			a.mu.Lock()
			a.failure = ""
			a.mu.Unlock()
			return nil
		}
	} else {
		if name == "" {
			name = a.defaultProfile()
		}
		if name == "" {
			return fail(http.StatusNotFound, "there are no profiles")
		}
		if data, err = a.read(name); err != nil {
			return err
		}
		tmp, err := writeTemp(a.dir, data, 0o600)
		if err != nil {
			return err
		}
		err = a.check(tmp, name+".conf") // before anything is stopped
		os.Remove(tmp)
		if err != nil {
			return err
		}
		if action == "start" && running && name == a.active() {
			if h := fetchHealth(a.engineAddress()); h == nil || h.status != "error" {
				return nil // already running it
			}
		}
	}
	a.mu.Lock()
	a.busy, a.target, a.failure, a.phase = true, name, "", "starting"
	if running {
		a.phase = "stopping"
	}
	a.mu.Unlock()
	startedAt := c.StartedAt
	a.actions.Go(func() { a.perform(running, startedAt, name, data) })
	return nil
}

// perform stops the running engine, then starts name with the validated data (name "": only stop).
func (a *app) perform(running bool, startedAt, name string, data []byte) {
	err := func() error {
		if running {
			log.Print("stopping the engine")
			if err := a.rt.stop(); err != nil {
				return err
			}
			a.mu.Lock()
			a.stoppedRun = startedAt
			a.mu.Unlock()
		}
		if name == "" {
			return nil
		}
		a.mu.Lock()
		a.phase = "starting"
		a.mu.Unlock()
		log.Printf("starting %s", name)
		if err := a.activate(name, data); err != nil {
			return err
		}
		return a.rt.start()
	}()
	var run string
	if err != nil {
		log.Print(err)
		if c, inspectErr := a.rt.inspect(); inspectErr == nil && c != nil {
			run = c.StartedAt
		}
	}
	a.mu.Lock()
	defer a.mu.Unlock()
	if err != nil {
		a.failure, a.failedRun = err.Error(), run
	}
	a.busy, a.phase, a.target = false, "", ""
}
