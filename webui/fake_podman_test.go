package main

// A stand-in for Podman's Docker-compatible API on a unix socket, with one container whose "engine" serves
// /health and /metrics on the port in its config. Comment lines in that config steer it:
//
//	# fake: fail          exits with code 1 while loading
//	# fake: start-error   the start call itself fails
//	# fake: unhealthy     /health answers 503 with status "error"
//	# fake: slow-stop     stopping takes a while

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"net"
	"net/http"
	"os"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"sync"
	"time"
)

const never = "0001-01-01T00:00:00Z"

type fakePodman struct {
	mu         sync.Mutex
	config     string
	startup    time.Duration
	gone       bool // no such container
	state      containerState
	lines      []string
	requests   []string // "start", "stop?t=90"
	directives map[string]bool
	engine     *http.Server
	timer      *time.Timer
	api        *http.Server
}

func startFakePodman(socket, config string, startup time.Duration) (*fakePodman, error) {
	listener, err := net.Listen("unix", socket)
	if err != nil {
		return nil, err
	}
	f := &fakePodman{config: config, startup: startup,
		state: containerState{Status: "created", StartedAt: never}}
	f.api = &http.Server{Handler: f}
	go f.api.Serve(listener)
	return f, nil
}

func (f *fakePodman) close() {
	f.exit(0)
	f.api.Close()
}

func (f *fakePodman) calls() []string {
	f.mu.Lock()
	defer f.mu.Unlock()
	return slices.Clone(f.requests)
}

func (f *fakePodman) setGone() {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.gone = true
}

func (f *fakePodman) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	reply := func(status int, value any) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(status)
		if value != nil {
			json.NewEncoder(w).Encode(value)
		}
	}
	f.mu.Lock()
	gone := f.gone
	f.mu.Unlock()
	what, found := strings.CutPrefix(r.URL.Path, "/containers/fastasfuck/")
	if !found || gone {
		reply(404, map[string]any{"cause": "no such container", "message": "no such container", "response": 404})
		return
	}
	switch {
	case r.Method == "GET" && what == "json":
		f.mu.Lock()
		state := f.state
		f.mu.Unlock()
		reply(200, map[string]any{"Name": "/fastasfuck", "State": state})
	case r.Method == "GET" && what == "logs":
		tail, _ := strconv.Atoi(r.URL.Query().Get("tail"))
		w.Header().Set("Content-Type", "application/vnd.docker.raw-stream")
		w.Write(f.logStream(tail))
	case r.Method == "POST" && (what == "start" || what == "stop"):
		f.mu.Lock()
		f.requests = append(f.requests, strings.TrimSuffix(what+"?"+r.URL.RawQuery, "?"))
		f.mu.Unlock()
		var status int
		var message string
		if what == "start" {
			status, message = f.start()
		} else {
			status = f.stop()
		}
		if message != "" {
			reply(status, map[string]any{"message": message, "response": status})
		} else {
			reply(status, nil)
		}
	default:
		reply(405, map[string]any{"message": "method not allowed"})
	}
}

func (f *fakePodman) log(line string) { f.lines = append(f.lines, line) }

func (f *fakePodman) logStream(tail int) []byte {
	f.mu.Lock()
	defer f.mu.Unlock()
	var out []byte
	for i, line := range f.lines[max(0, len(f.lines)-tail):] {
		if i%3 != 2 { // some frames come without their newline
			line += "\n"
		}
		out = append(out, 2, 0, 0, 0)
		out = binary.BigEndian.AppendUint32(out, uint32(len(line)))
		out = append(out, line...)
	}
	return out
}

func (f *fakePodman) start() (int, string) {
	f.mu.Lock()
	defer f.mu.Unlock()
	if f.state.Running {
		return 304, ""
	}
	text, err := os.ReadFile(f.config)
	if err != nil {
		return 500, "open config: " + err.Error()
	}
	f.directives = map[string]bool{}
	for _, m := range regexp.MustCompile(`#\s*fake:\s*([\w-]+)`).FindAllStringSubmatch(string(text), -1) {
		f.directives[m[1]] = true
	}
	if f.directives["start-error"] {
		return 500, "crun: stat /dev/kfd: No such file or directory"
	}
	values := parseConf(string(text), nil)
	run := time.Now().Format(time.RFC3339Nano)
	f.state = containerState{Status: "running", Running: true, StartedAt: run}
	f.log("\x1b[32mINF\x1b[0m startup: loading " + values["model-id"])
	f.timer = time.AfterFunc(f.startup, func() { f.loaded(run, values) })
	return 204, ""
}

func (f *fakePodman) loaded(run string, values map[string]string) {
	f.mu.Lock()
	defer f.mu.Unlock()
	if !f.state.Running || f.state.StartedAt != run {
		return
	}
	if f.directives["fail"] {
		f.log("\x1b[1;31mERR\x1b[0m fatal: FafFile: can't open the weights")
		f.exitLocked(1)
		return
	}
	listener, err := net.Listen("tcp", net.JoinHostPort("127.0.0.1", values["port"]))
	if err != nil {
		f.log("ERR fatal: " + err.Error())
		f.exitLocked(1)
		return
	}
	f.engine = &http.Server{Handler: fakeEngine(values["model-id"], f.directives["unhealthy"])}
	go f.engine.Serve(listener)
	f.log("\x1b[32mINF\x1b[0m startup: serving on port " + values["port"])
}

// fakeEngine has the fields of the real /health, and a few of its metrics.
func fakeEngine(model string, unhealthy bool) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/health":
			body := map[string]any{"status": "ok", "model": model, "backend": "fake", "vision": map[string]any{"enabled": true},
				"context_length": 262144, "busy": true, "queued": 0, "idle_seconds": 0.0, "live_tokens": 900, "slots": 2,
				"busy_slots": 1, "slot_states": []map[string]any{{"request": 1, "live_tokens": 900, "snapshot_pos": -1},
					{"request": 0, "live_tokens": 0, "snapshot_pos": -1}}}
			if unhealthy {
				body["status"], body["error"] = "error", "GPU fatal error: illegal memory access"
				w.WriteHeader(503)
			}
			json.NewEncoder(w).Encode(body)
		case "/metrics":
			fmt.Fprint(w, "# HELP strix_wall_decode_tokens_per_second_60s Same over the last 60 seconds.\n"+
				"# TYPE strix_wall_decode_tokens_per_second_60s gauge\n"+
				"strix_wall_decode_tokens_per_second_60s 81.5\n"+
				"# HELP strix_agg_requests_total Chat completion requests by outcome.\n"+
				"# TYPE strix_agg_requests_total counter\n"+
				"strix_agg_requests_total{outcome=\"ok\"} 3\nstrix_agg_requests_total{outcome=\"error\"} 0\n"+
				"# TYPE strix_ttft_seconds histogram\n"+
				"strix_ttft_seconds_bucket{le=\"0.5\"} 1\nstrix_ttft_seconds_bucket{le=\"+Inf\"} 3\n"+
				"strix_ttft_seconds_sum 2.5\nstrix_ttft_seconds_count 3\nstrix_not_a_number NaN\n")
		default:
			http.NotFound(w, r)
		}
	})
}

func (f *fakePodman) stop() int {
	f.mu.Lock()
	if !f.state.Running {
		f.mu.Unlock()
		return 304
	}
	slow := f.directives["slow-stop"]
	if slow {
		f.state.Status = "stopping"
	}
	f.mu.Unlock()
	if slow {
		time.Sleep(time.Second)
	}
	f.mu.Lock()
	defer f.mu.Unlock()
	// A loaded engine handles SIGTERM and exits 0; one still loading is killed by it.
	code := 143
	if f.engine != nil {
		code = 0
	}
	f.exitLocked(code)
	f.log("stopped")
	return 204
}

// exit ends the engine process (a test uses it to crash it).
func (f *fakePodman) exit(code int) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.exitLocked(code)
}

func (f *fakePodman) exitLocked(code int) {
	if f.timer != nil {
		f.timer.Stop()
	}
	if f.engine != nil {
		f.engine.Close()
		f.engine = nil
	}
	if f.state.Running {
		f.state.Status, f.state.Running, f.state.ExitCode = "exited", false, code
	}
}
