// The HTTP surface: request checks, the JSON API and the static frontend.
package main

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log"
	"net/http"
	"net/netip"
	"net/url"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"time"
)

const bodyLimit = 1 << 20

var (
	hostRE       = regexp.MustCompile(`^(\[[^\]]*\]|[^:\[\]]+)(?::\d{1,5})?$`)
	contentTypes = map[string]string{".html": "text/html; charset=utf-8", ".css": "text/css; charset=utf-8",
		".js": "text/javascript; charset=utf-8", ".woff2": "font/woff2", ".woff": "font/woff",
		".svg": "image/svg+xml", ".json": "application/json", ".png": "image/png", ".ico": "image/x-icon"}
)

type apiError struct {
	status  int
	message string
}

func (e *apiError) Error() string { return e.message }

func fail(status int, format string, args ...any) error {
	return &apiError{status, fmt.Sprintf(format, args...)}
}

// hostAllowed guards against DNS rebinding: only an IP literal, localhost, this machine's name or *.local may
// name us.
func hostAllowed(header string) bool {
	m := hostRE.FindStringSubmatch(header)
	if m == nil {
		return false
	}
	if _, err := netip.ParseAddr(strings.Trim(m[1], "[]")); err == nil {
		return true
	}
	name := strings.TrimRight(strings.ToLower(m[1]), ".")
	own, _ := os.Hostname()
	own = strings.TrimRight(strings.ToLower(own), ".")
	short, _, _ := strings.Cut(own, ".")
	return name == "localhost" || (own != "" && (name == own || name == short)) || strings.HasSuffix(name, ".local")
}

// checkRequest applies the DNS rebinding and CSRF rules and bounds the body.
func checkRequest(w http.ResponseWriter, r *http.Request) error {
	if !hostAllowed(r.Host) {
		return fail(http.StatusForbidden, "unrecognised Host header; use the machine's IP address, hostname or .local name")
	}
	if r.Method == http.MethodGet || r.Method == http.MethodHead {
		return nil
	}
	contentType, _, _ := strings.Cut(r.Header.Get("Content-Type"), ";")
	if !strings.EqualFold(strings.TrimSpace(contentType), "application/json") {
		return fail(http.StatusUnsupportedMediaType, "Content-Type must be application/json")
	}
	for _, origin := range r.Header.Values("Origin") {
		if u, err := url.Parse(origin); err != nil || !strings.EqualFold(u.Host, r.Host) {
			return fail(http.StatusForbidden, "cross-origin request refused")
		}
	}
	if r.ContentLength > bodyLimit {
		return fail(http.StatusRequestEntityTooLarge, "request body over 1 MB")
	}
	r.Body = http.MaxBytesReader(w, r.Body, bodyLimit)
	return nil
}

func readJSON(r *http.Request, value any) error {
	data, err := io.ReadAll(r.Body)
	var tooLarge *http.MaxBytesError
	if errors.As(err, &tooLarge) {
		return fail(http.StatusRequestEntityTooLarge, "request body over 1 MB")
	}
	if err != nil {
		return fail(http.StatusBadRequest, "cannot read the body: %v", err)
	}
	if trimmed := bytes.TrimSpace(data); len(trimmed) == 0 || trimmed[0] != '{' {
		return fail(http.StatusBadRequest, "the body must be a JSON object")
	}
	if err := json.Unmarshal(data, value); err != nil {
		return fail(http.StatusBadRequest, "bad request body: %v", err)
	}
	return nil
}

func writeJSON(w http.ResponseWriter, status int, value any) {
	data, err := json.Marshal(value)
	if err != nil {
		log.Print(err)
		status, data = http.StatusInternalServerError, []byte(`{"error":"internal error"}`)
	}
	w.Header().Set("Content-Type", "application/json")
	w.Header().Set("Cache-Control", "no-store")
	w.WriteHeader(status)
	w.Write(data)
}

func writeError(w http.ResponseWriter, err error) {
	var known *apiError
	if errors.As(err, &known) {
		writeJSON(w, known.status, map[string]string{"error": known.message})
		return
	}
	log.Print(err)
	writeJSON(w, http.StatusInternalServerError, map[string]string{"error": "internal error: " + err.Error()})
}

func (a *app) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("X-Content-Type-Options", "nosniff")
	w.Header().Set("X-Frame-Options", "DENY")
	if err := checkRequest(w, r); err != nil {
		writeError(w, err)
		return
	}
	// The escaped path, matched by hand: ServeMux would redirect "..", and a name may hold an escaped slash.
	path := r.URL.EscapedPath()
	if path != "/api" && !strings.HasPrefix(path, "/api/") {
		a.serveStatic(w, r)
		return
	}
	status, value, err := a.api(r, path)
	if err != nil {
		writeError(w, err)
		return
	}
	writeJSON(w, status, value)
}

func (a *app) api(r *http.Request, path string) (int, any, error) {
	get := r.Method == http.MethodGet || r.Method == http.MethodHead
	done := map[string]bool{"ok": true}
	switch {
	case get && path == "/api/state":
		return http.StatusOK, a.state(), nil
	case get && path == "/api/schema":
		groups, err := a.groups()
		return http.StatusOK, map[string]any{"groups": groups}, err
	case get && path == "/api/paths":
		return http.StatusOK, a.paths(), nil
	case get && path == "/api/templates":
		return http.StatusOK, a.templates(), nil
	case get && path == "/api/webui/config":
		return http.StatusOK, a.webuiConfigResponse(), nil
	case r.Method == http.MethodPut && path == "/api/webui/config":
		var body struct {
			SetupDone  *bool     `json:"setup_done"`
			ScanDirs   *[]string `json:"scan_dirs"`
			ListenHost *string   `json:"listen_host"`
			ListenPort *int      `json:"listen_port"`
		}
		if err := readJSON(r, &body); err != nil {
			return 0, nil, err
		}
		res, err := a.saveWebuiConfig(body.SetupDone, body.ScanDirs, body.ListenHost, body.ListenPort)
		return http.StatusOK, res, err
	case get && path == "/api/metrics":
		return http.StatusOK, a.metrics(), nil
	case get && path == "/api/metrics/history":
		query := r.URL.Query()
		seconds := int64(900)
		if s := query.Get("range"); s != "" {
			var err error
			if seconds, err = strconv.ParseInt(s, 10, 64); err != nil || !slices.Contains([]int64{900, 3600, 21600}, seconds) {
				return 0, nil, fail(http.StatusBadRequest, "'range' must be 900, 3600 or 21600")
			}
		}
		if len(query["series"]) > maxQueried {
			return 0, nil, fail(http.StatusBadRequest, "at most %d series", maxQueried)
		}
		return http.StatusOK, a.history.query(time.Now().Unix()-seconds, query["series"]), nil
	case get && path == "/api/logs":
		tail := 500
		if s := r.URL.Query().Get("tail"); s != "" {
			n, err := strconv.Atoi(s)
			if err != nil {
				return 0, nil, fail(http.StatusBadRequest, "'tail' must be an integer")
			}
			tail = min(max(n, 1), 3000)
		}
		lines, err := a.logs(tail)
		return http.StatusOK, lines, err
	case r.Method == http.MethodPost && path == "/api/engine":
		var body struct {
			Action  string  `json:"action"`
			Profile *string `json:"profile"`
		}
		if err := readJSON(r, &body); err != nil {
			return 0, nil, err
		}
		name := ""
		if body.Profile != nil {
			name = *body.Profile
			if _, err := a.path(name); err != nil {
				return 0, nil, err
			}
		}
		return http.StatusAccepted, done, a.action(body.Action, name)
	case r.Method == http.MethodPost && path == "/api/profiles":
		var body struct {
			Name     string `json:"name"`
			From     string `json:"from"`
			Template string `json:"template"`
			Blank    bool   `json:"blank"`
			Text     string `json:"text"`
		}
		if err := readJSON(r, &body); err != nil {
			return 0, nil, err
		}
		var (
			p   *profile
			err error
		)
		switch {
		case body.From != "":
			p, err = a.duplicate(body.Name, body.From)
		case body.Template != "":
			p, err = a.createFromTemplate(body.Name, body.Template)
		case body.Blank || body.Text != "":
			p, err = a.create(body.Name, body.Text)
		default:
			return 0, nil, fail(http.StatusBadRequest, "specify 'from', 'template', or 'blank: true'")
		}
		return http.StatusCreated, p, err
	case strings.HasPrefix(path, "/api/profiles/"):
		name, err := url.PathUnescape(strings.TrimPrefix(path, "/api/profiles/"))
		if err != nil {
			return 0, nil, fail(http.StatusBadRequest, "bad profile name")
		}
		if _, err := a.path(name); err != nil {
			return 0, nil, err
		}
		switch {
		case get:
			p, err := a.profile(name)
			return http.StatusOK, p, err
		case r.Method == http.MethodPut:
			var body update
			if err := readJSON(r, &body); err != nil {
				return 0, nil, err
			}
			p, err := a.save(name, body)
			return http.StatusOK, p, err
		case r.Method == http.MethodDelete:
			return http.StatusOK, done, a.delete(name)
		}
	}
	return 0, nil, fail(http.StatusNotFound, "not found")
}

func (a *app) serveStatic(w http.ResponseWriter, r *http.Request) {
	notFound := func() { writeError(w, fail(http.StatusNotFound, "not found")) }
	if r.Method != http.MethodGet && r.Method != http.MethodHead {
		notFound()
		return
	}
	name := strings.TrimLeft(r.URL.Path, "/")
	if name == "" {
		name = "index.html"
	}
	root, err := os.OpenRoot(a.static) // refuses paths and symlinks that lead out of it
	if err != nil {
		notFound()
		return
	}
	defer root.Close()
	file, err := root.Open(name)
	if err != nil {
		notFound()
		return
	}
	defer file.Close()
	info, err := file.Stat()
	if err != nil || !info.Mode().IsRegular() {
		notFound()
		return
	}
	contentType := contentTypes[filepath.Ext(name)]
	if contentType == "" {
		contentType = "application/octet-stream"
	}
	w.Header().Set("Content-Type", contentType)
	w.Header().Set("Cache-Control", "no-cache")
	http.ServeContent(w, r, "", info.ModTime(), file)
}
