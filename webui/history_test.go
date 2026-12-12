package main

import (
	"fmt"
	"testing"
)

func gauge(key string, value float64) metric { return metric{Value: value, key: key} }

// values renders a series with "-" for null.
func values(series []*float64) string {
	out := ""
	for _, v := range series {
		if v == nil {
			out += "- "
		} else {
			out += fmt.Sprintf("%g ", *v)
		}
	}
	return out
}

func TestHistoryIsABoundedRing(t *testing.T) {
	h := &history{}
	for i := range historyLen + 10 {
		h.add(int64(i), []metric{gauge("a", float64(i))})
	}
	reply := h.query(0, []string{"a"})
	if len(reply.T) != historyLen || len(reply.Series["a"]) != historyLen || reply.Interval != 5 {
		t.Fatalf("%d samples", len(reply.T))
	}
	last := historyLen + 9
	if reply.T[0] != 10 || reply.T[historyLen-1] != int64(last) || *reply.Series["a"][0] != 10 ||
		*reply.Series["a"][historyLen-1] != float64(last) {
		t.Fatalf("oldest %d newest %d", reply.T[0], reply.T[historyLen-1])
	}
	if historyLen*5 != 6*3600 {
		t.Fatal("the ring must hold 6 hours")
	}
}

func TestHistoryNumberOfSeriesIsBounded(t *testing.T) {
	h := &history{}
	var metrics []metric
	for i := range maxSeries + 100 {
		metrics = append(metrics, gauge(fmt.Sprintf("m{i=\"%d\"}", i), 1))
	}
	h.add(1, metrics)
	h.add(2, []metric{gauge("one-more", 1)})
	if len(h.series) != maxSeries {
		t.Fatalf("%d series", len(h.series))
	}
}

func TestHistoryGapsUnknownSeriesAndRange(t *testing.T) {
	h := &history{}
	h.add(100, []metric{gauge("a", 1)})
	h.add(105, []metric{gauge("a", 2), gauge(`b{slot="0"}`, 7)}) // b appears
	h.add(900, []metric{gauge(`b{slot="0"}`, 8)})                // the engine was down in between; a is gone
	reply := h.query(0, []string{"a", `b{slot="0"}`, "nope"})
	if fmt.Sprint(reply.T) != "[100 105 900]" { // no filler samples for the gap
		t.Fatal(reply.T)
	}
	for key, want := range map[string]string{"a": "1 2 - ", `b{slot="0"}`: "- 7 8 ", "nope": "- - - "} {
		if got := values(reply.Series[key]); got != want {
			t.Errorf("%s: %q", key, got)
		}
	}
	if reply := h.query(105, []string{"a"}); fmt.Sprint(reply.T) != "[105 900]" || values(reply.Series["a"]) != "2 - " {
		t.Fatal(reply)
	}
	empty := (&history{}).query(0, []string{"a"})
	if empty.T == nil || len(empty.T) != 0 || empty.Series["a"] == nil || len(empty.Series["a"]) != 0 {
		t.Fatalf("empty history must encode as [] %+v", empty)
	}
}
