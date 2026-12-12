package main

import (
	"encoding/binary"
	"maps"
	"math"
	"os"
	"slices"
	"testing"
)

var capacityAlias = map[string]string{"capacity": "slot-capacity"}

func str(s string) *string { return &s }

func TestEditKeepsCommentsOrderAndAliasSpelling(t *testing.T) {
	text := "# top\ncapacity = 262144     # per slot\n\nchunk=4096\nmtp = on # keep\nport = 5300\n"
	got := editConf(text, map[string]*string{"slot-capacity": str("8192"), "chunk": str("1024"), "mtp": nil,
		"thinking": str("off"), "uncensor": nil, "api-key": str("k")}, capacityAlias)
	want := "# top\ncapacity = 8192     # per slot\n\nchunk=1024\nport = 5300\napi-key = k\nthinking = off\n"
	if got != want {
		t.Fatalf("got %q", got)
	}
}

func TestEditCRLFEmptyValueAndNoFinalNewline(t *testing.T) {
	got := editConf("port = 1\r\nchunk = 2", map[string]*string{"port": str("9"), "mtp": str("on")}, nil)
	if got != "port = 9\r\nchunk = 2\nmtp = on\n" {
		t.Fatalf("got %q", got)
	}
	if got := editConf("port =# x", map[string]*string{"port": str("9")}, nil); got != "port = 9 # x" {
		t.Fatalf("got %q", got)
	}
	values := parseConf("# c\n capacity=5 # d\r\nport = 1\n", capacityAlias)
	if !maps.Equal(values, map[string]string{"slot-capacity": "5", "port": "1"}) {
		t.Fatalf("got %v", values)
	}
}

func TestHelpFixtureParsesIntoDocumentedGroups(t *testing.T) {
	help, err := os.ReadFile("testdata/help.txt")
	if err != nil {
		t.Fatal(err)
	}
	doc, err := os.ReadFile("../docs/CONFIGURATION.md")
	if err != nil {
		t.Fatal(err)
	}
	options, aliases := parseHelp(string(help))
	if !maps.Equal(aliases, capacityAlias) {
		t.Fatalf("aliases %v", aliases)
	}
	byName, kindsSeen := map[string]option{}, map[string]bool{}
	for _, o := range options {
		byName[o.Name], kindsSeen[o.Kind] = o, true
		if o.Help == "" || o.Default == "" || o.Secret != (o.Name == "api-key") {
			t.Errorf("bad option %+v", o)
		}
	}
	slot := byName["slot-capacity"]
	if slot.Kind != "int" || *slot.Lo != 4096 || *slot.Hi != 1048576 || slot.Default != "262144" ||
		slot.Help != "positions per slot/session (at most 262144 x rope-yarn-factor)" {
		t.Errorf("slot-capacity %+v", slot)
	}
	if _, ok := byName["capacity"]; ok || *byName["mtp-calib-tolerance-ms"].Lo != 0.001 || len(kindsSeen) != 7 ||
		byName["weights"].Lo != nil {
		t.Errorf("aliases or ranges: %v", kindsSeen)
	}
	groups := groupOptions(options, aliases, string(doc))
	if groups[0].Title != "Model Files & Binary Formats" || groups[len(groups)-1].Title != "Other" {
		t.Errorf("titles %q ... %q", groups[0].Title, groups[len(groups)-1].Title)
	}
	var grouped []string
	for _, g := range groups {
		for _, o := range g.Options {
			grouped = append(grouped, o.Name)
		}
	}
	slices.Sort(grouped)
	if !slices.Equal(grouped, slices.Sorted(maps.Keys(byName))) {
		t.Errorf("every option must be in exactly one group: %v", grouped)
	}
}

func TestMetricsParsing(t *testing.T) {
	reply := parseMetrics("# HELP a_total Things \"done\".\n# TYPE a_total counter\na_total{slot=\"0\",q=\"x\\\"y\"} 2\n" +
		"# TYPE d gauge\nb +Inf\nc NaN\nd 1.5e3\n")
	if !maps.Equal(reply.Help, map[string]string{"a_total": `Things "done".`}) ||
		!maps.Equal(reply.Type, map[string]string{"a_total": "counter", "d": "gauge"}) {
		t.Fatalf("help %v type %v", reply.Help, reply.Type)
	}
	m := reply.Metrics
	if len(m) != 2 || m[0].Name != "a_total" || m[0].Value != 2 || m[0].key != `a_total{slot="0",q="x\"y"}` ||
		!maps.Equal(m[0].Labels, map[string]string{"slot": "0", "q": `x"y`}) ||
		m[1].key != "d" || m[1].Value != 1500 || len(m[1].Labels) != 0 {
		t.Fatalf("metrics %+v", m)
	}
}

func TestLogDemultiplexing(t *testing.T) {
	frame := func(stream byte, data string) []byte {
		return append(binary.BigEndian.AppendUint32([]byte{stream, 0, 0, 0}, uint32(len(data))), data...)
	}
	stream := slices.Concat(frame(1, "\x1b[32mINF\x1b[0m one\n"), frame(2, "two"), frame(2, "three\r\nfour\n"),
		frame(1, "\n"))
	for _, c := range []struct {
		data []byte
		want []string
	}{
		{stream, []string{"INF one", "two", "three", "four", ""}},
		{[]byte("raw\ntty\n"), []string{"raw", "tty"}},
		{append(frame(1, "whole"), 1, 0, 0, 0, 0, 0, 0, 99, 'c', 'u', 't'), []string{"whole", "cut"}},
		{nil, []string{}},
	} {
		if got := demuxLogs(c.data); !slices.Equal(got, c.want) || got == nil {
			t.Errorf("demux %q = %q", c.data, got)
		}
	}
}

func TestPodmanTimes(t *testing.T) {
	if parseTime(never) != nil || parseTime("") != nil {
		t.Error("never must be nil")
	}
	if got := parseTime("1970-01-01T00:00:10.5Z"); got == nil || *got != 10.5 {
		t.Errorf("got %v", got)
	}
	if got := parseTime("1970-01-01T01:00:10.123456789+01:00"); got == nil || math.Abs(*got-10.123456789) > 1e-6 {
		t.Errorf("got %v", got)
	}
}

func TestHosts(t *testing.T) {
	own, err := os.Hostname()
	if err != nil {
		t.Fatal(err)
	}
	for _, good := range []string{"127.0.0.1", "192.168.1.8:5380", "[::1]:5380", "localhost:5380", "box.local",
		"Box.Local.:1", own, own + ":5380"} {
		if !hostAllowed(good) {
			t.Errorf("%q refused", good)
		}
	}
	for _, bad := range []string{"", "evil.example", "127.0.0.1.evil.example", "localhost.evil.example:5380", "[evil]",
		"a:b:c", "2130706433", "user@127.0.0.1"} {
		if hostAllowed(bad) {
			t.Errorf("%q allowed", bad)
		}
	}
}
