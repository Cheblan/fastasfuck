package main

import (
	"encoding/json"
	"net"
	"net/http"
	"path/filepath"
	"sync"
	"testing"
)

func TestSupervisorRuntimeAndAutoResolve(t *testing.T) {
	dir := t.TempDir()
	sock := filepath.Join(dir, "control.sock")
	ln, err := net.Listen("unix", sock)
	if err != nil {
		t.Fatal(err)
	}
	defer ln.Close()

	var mu sync.Mutex
	running := true
	mux := http.NewServeMux()
	mux.HandleFunc("GET /v1/status", func(w http.ResponseWriter, r *http.Request) {
		mu.Lock()
		isRun := running
		mu.Unlock()
		st := "stopped"
		if isRun {
			st = "running"
		}
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{
			"status":     st,
			"running":    isRun,
			"exit_code":  0,
			"started_at": "2026-12-18T00:00:00Z",
		})
	})
	mux.HandleFunc("POST /v1/start", func(w http.ResponseWriter, r *http.Request) {
		mu.Lock()
		was := running
		running = true
		mu.Unlock()
		if was {
			w.WriteHeader(http.StatusNotModified)
			return
		}
		w.WriteHeader(http.StatusNoContent)
	})
	mux.HandleFunc("POST /v1/stop", func(w http.ResponseWriter, r *http.Request) {
		mu.Lock()
		was := running
		running = false
		mu.Unlock()
		if !was {
			w.WriteHeader(http.StatusNotModified)
			return
		}
		w.WriteHeader(http.StatusNoContent)
	})
	mux.HandleFunc("GET /v1/logs", func(w http.ResponseWriter, r *http.Request) {
		_, _ = w.Write([]byte("line1\nline2\n"))
	})

	srv := &http.Server{Handler: mux}
	go func() { _ = srv.Serve(ln) }()
	defer srv.Close()

	rt, err := resolveRuntime("auto", sock, "faf", "faf-server.service")
	if err != nil {
		t.Fatal(err)
	}
	if rt.kind() != "supervisor" || rt.target() != sock {
		t.Fatalf("resolveRuntime(auto, control.sock) = (%s, %s)", rt.kind(), rt.target())
	}

	st, err := rt.inspect()
	if err != nil || !st.running() {
		t.Fatalf("inspect() = (%+v, %v), want running", st, err)
	}
	if err := rt.stop(); err != nil {
		t.Fatal(err)
	}
	st, err = rt.inspect()
	if err != nil || st.running() {
		t.Fatalf("after stop inspect() = (%+v, %v), want stopped", st, err)
	}
	if err := rt.start(); err != nil {
		t.Fatal(err)
	}
	lines, err := rt.logs(50)
	if err != nil || len(lines) != 2 || lines[0] != "line1" || lines[1] != "line2" {
		t.Fatalf("logs() = (%v, %v)", lines, err)
	}

	a := &app{engineHost: "faf"}
	addr, port := a.address([]byte("host = 0.0.0.0\nport = 5301\n"))
	if addr != "faf:5301" || port != 5301 {
		t.Fatalf("address() with engineHost = (%q, %d), want (faf:5301, 5301)", addr, port)
	}
}
