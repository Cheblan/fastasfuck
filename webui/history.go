// Metric history for the charts: /metrics sampled every few seconds into a fixed-size ring in memory.
package main

import (
	"context"
	"math"
	"sync"
	"time"
)

const (
	sampleEvery = 5 * time.Second
	historyLen  = int(6 * time.Hour / sampleEvery)
	maxSeries   = 2000 // with historyLen this bounds memory (about 70 MB) whatever the engine exposes
	maxQueried  = 50
)

type history struct {
	mu     sync.Mutex
	times  [historyLen]int64
	series map[string]*[historyLen]float64 // by sample key; NaN where a sample did not have it
	next   int                             // slot of the next sample
	count  int
}

type historyReply struct {
	Interval int                   `json:"interval"`
	T        []int64               `json:"t"`
	Series   map[string][]*float64 `json:"series"`
}

// add records one sample, overwriting the oldest once the ring is full.
func (h *history) add(at int64, metrics []metric) {
	h.mu.Lock()
	defer h.mu.Unlock()
	if h.series == nil {
		h.series = map[string]*[historyLen]float64{}
	}
	h.times[h.next] = at
	for _, values := range h.series {
		values[h.next] = math.NaN()
	}
	for _, m := range metrics {
		values := h.series[m.key]
		if values == nil {
			if len(h.series) >= maxSeries {
				continue
			}
			values = new([historyLen]float64)
			for i := range values {
				values[i] = math.NaN()
			}
			h.series[m.key] = values
		}
		values[h.next] = m.Value
	}
	h.next = (h.next + 1) % historyLen
	h.count = min(h.count+1, historyLen)
}

// query returns the samples taken at or after since, oldest first; null where a key has no value.
func (h *history) query(since int64, keys []string) historyReply {
	reply := historyReply{Interval: int(sampleEvery / time.Second), T: []int64{}, Series: map[string][]*float64{}}
	for _, key := range keys {
		reply.Series[key] = []*float64{}
	}
	h.mu.Lock()
	defer h.mu.Unlock()
	for i := range h.count {
		slot := (h.next - h.count + i + historyLen) % historyLen
		if h.times[slot] < since {
			continue
		}
		reply.T = append(reply.T, h.times[slot])
		for key := range reply.Series {
			var value *float64
			if values := h.series[key]; values != nil && !math.IsNaN(values[slot]) {
				v := values[slot]
				value = &v
			}
			reply.Series[key] = append(reply.Series[key], value)
		}
	}
	return reply
}

// sample records the engine's metrics; nothing while it is down.
func (a *app) sample(now time.Time) {
	if reply := a.metrics(); reply.Metrics != nil {
		a.history.add(now.Unix(), reply.Metrics)
	}
}

func (a *app) sampleMetrics(ctx context.Context) {
	ticker := time.NewTicker(sampleEvery)
	defer ticker.Stop()
	for {
		select {
		case <-ctx.Done():
			return
		case now := <-ticker.C:
			a.sample(now)
		}
	}
}
