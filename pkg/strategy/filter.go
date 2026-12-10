package strategy

import (
	"errors"
	"fmt"
	"log"

	"github.com/kaiser-data/free-llm-proxy-router/pkg/catalog"
	"github.com/kaiser-data/free-llm-proxy-router/pkg/config"
)

// Verdict is a filter's decision about one candidate.
type Verdict int

const (
	// Keep: the candidate can serve the request.
	Keep Verdict = iota
	// Drop: the candidate cannot serve the request.
	Drop
	// Unknown: the filter lacks the metadata to decide. The filter's
	// "unknown" setting (keep|drop, default keep) settles it in Filters.keeps.
	Unknown
)

// Filter narrows the candidate list before a strategy ranks it.
type Filter interface {
	// Name returns the filter identifier used in config.
	Name() string
	// Judge decides whether e can serve req. It returns Unknown instead of
	// guessing when the entry lacks the metadata it needs.
	Judge(req Request, e catalog.CatalogEntry) Verdict
}

// ErrNoCandidates is returned when the filters leave no model that can serve
// the request. Retrying will not help, so it is not a 503.
var ErrNoCandidates = errors.New("no free model fits the request after filtering")

// filterConstructors maps config names to constructors. A constructor gets the
// filter's settings without "name" and "unknown", and must reject keys it does
// not know so a typo fails at startup.
var filterConstructors = map[string]func(settings map[string]any) (Filter, error){
	"context-fit":  newContextFitFilter,
	"tool-calling": newToolCallingFilter,
}

// configuredFilter is a built filter plus its policy for Unknown verdicts.
type configuredFilter struct {
	Filter
	dropUnknown bool
}

// Filters is a validated filter chain, built once per config load. The zero
// value filters nothing.
type Filters []configuredFilter

// BuildFilters validates the configured filters and builds them in order.
func BuildFilters(cfgs []config.FilterConfig) (Filters, error) {
	var out Filters
	for i, fc := range cfgs {
		ctor, ok := filterConstructors[fc.Name]
		if !ok {
			return nil, fmt.Errorf("proxy.filters[%d]: unknown filter %q", i, fc.Name)
		}
		settings := make(map[string]any, len(fc.Settings))
		dropUnknown := false
		for k, v := range fc.Settings {
			if k != "unknown" {
				settings[k] = v
				continue
			}
			switch v {
			case "keep":
			case "drop":
				dropUnknown = true
			default:
				return nil, fmt.Errorf("proxy.filters[%d] %s: unknown must be keep or drop, got %v", i, fc.Name, v)
			}
		}
		f, err := ctor(settings)
		if err != nil {
			return nil, fmt.Errorf("proxy.filters[%d] %s: %w", i, fc.Name, err)
		}
		out = append(out, configuredFilter{Filter: f, dropUnknown: dropUnknown})
	}
	return out, nil
}

// Keeps reports whether every filter lets e serve req. This is the one place
// an Unknown verdict becomes keep or drop.
func (fs Filters) Keeps(req Request, e catalog.CatalogEntry) bool {
	log.Printf("debug: strategy/filter: Keeps: provider=%s model=%s", e.ProviderID, e.ModelID)
	for _, f := range fs {
		v := f.Judge(req, e)
		log.Printf("debug: strategy/filter: Keeps: filter=%s verdict=%v", f.Name(), v)
		switch v {
		case Drop:
			log.Printf("debug: strategy/filter: Keeps: filter=%s dropped %s/%s", f.Name(), e.ProviderID, e.ModelID)
			return false
		case Unknown:
			if f.dropUnknown {
				log.Printf("debug: strategy/filter: Keeps: filter=%s unknown+dropUnknown -> drop %s/%s", f.Name(), e.ProviderID, e.ModelID)
				return false
			}
		}
	}
	log.Printf("debug: strategy/filter: Keeps: all filters passed %s/%s", e.ProviderID, e.ModelID)
	return true
}

// Apply returns the entries that pass every filter, in their original order.
// entries is never modified: the proxy shares one free-entry slice across all
// requests. When every entry passes, entries itself is returned (no
// allocation); a new slice is made only once a filter drops something.
// The result may be empty.
func (fs Filters) Apply(req Request, entries []catalog.CatalogEntry) []catalog.CatalogEntry {
	log.Printf("debug: strategy/filter: Apply: %d entries, %d filters", len(entries), len(fs))
	if len(fs) == 0 {
		log.Printf("debug: strategy/filter: Apply: no filters, returning all entries")
		return entries
	}
	var kept []catalog.CatalogEntry // nil until the first entry is dropped
	for i, e := range entries {
		if fs.Keeps(req, e) {
			if kept != nil {
				kept = append(kept, e)
			}
			continue
		}
		log.Printf("debug: strategy/filter: Apply: entry %d provider=%s model=%s dropped by filter", i, e.ProviderID, e.ModelID)
		if kept == nil {
			kept = make([]catalog.CatalogEntry, i, len(entries))
			copy(kept, entries[:i])
		}
	}
	if kept == nil {
		log.Printf("debug: strategy/filter: Apply: all %d entries passed", len(entries))
		return entries
	}
	log.Printf("debug: strategy/filter: Apply: %d entries kept out of %d", len(kept), len(entries))
	return kept
}

// Names lists the filters for log and error messages.
func (fs Filters) Names() []string {
	names := make([]string, len(fs))
	for i, f := range fs {
		names[i] = f.Name()
	}
	return names
}

// contextFitFilter drops models whose context window cannot hold
// (prompt + max_tokens) * margin.
type contextFitFilter struct {
	margin float64
}

// newContextFitFilter: margin (number >= 1, default 1.2) is the safety factor
// on the estimated token count.
func newContextFitFilter(settings map[string]any) (Filter, error) {
	f := &contextFitFilter{margin: 1.2}
	for k, v := range settings {
		if k != "margin" {
			return nil, fmt.Errorf("unknown setting %q", k)
		}
		switch n := v.(type) {
		case float64:
			f.margin = n
		case int:
			f.margin = float64(n)
		default:
			return nil, fmt.Errorf("margin must be a number, got %v", v)
		}
		if f.margin < 1 {
			return nil, fmt.Errorf("margin must be at least 1, got %v", v)
		}
	}
	return f, nil
}

func (f *contextFitFilter) Name() string { return "context-fit" }

func (f *contextFitFilter) Judge(req Request, e catalog.CatalogEntry) Verdict {
	log.Printf("debug: strategy/filter: contextFitFilter.Judge: provider=%s model=%s contextWindow=%d margin=%.1f promptTokens=%d maxTokens=%d",
		e.ProviderID, e.ModelID, e.ContextWindow, f.margin, req.EstimatedPromptTokens, req.MaxTokens)
	if e.ContextWindow <= 0 {
		log.Printf("debug: strategy/filter: contextFitFilter.Judge: contextWindow<=0 -> Unknown")
		return Unknown
	}
	required := float64(req.EstimatedPromptTokens+req.MaxTokens) * f.margin
	log.Printf("debug: strategy/filter: contextFitFilter.Judge: required=%.1f contextWindow=%d", required, e.ContextWindow)
	if required > float64(e.ContextWindow) {
		log.Printf("debug: strategy/filter: contextFitFilter.Judge: required > contextWindow -> Drop")
		return Drop
	}
	log.Printf("debug: strategy/filter: contextFitFilter.Judge: required <= contextWindow -> Keep")
	return Keep
}

// toolCallingFilter drops models that cannot call tools when the request
// carries tools. It reads OpenRouter's supported_parameters; other providers
// do not report it yet, so their models are Unknown.
type toolCallingFilter struct{}

func newToolCallingFilter(settings map[string]any) (Filter, error) {
	for k := range settings {
		return nil, fmt.Errorf("unknown setting %q", k)
	}
	return toolCallingFilter{}, nil
}

func (toolCallingFilter) Name() string { return "tool-calling" }

func (toolCallingFilter) Judge(req Request, e catalog.CatalogEntry) Verdict {
	log.Printf("debug: strategy/filter: toolCallingFilter.Judge: provider=%s model=%s hasTools=%v", e.ProviderID, e.ModelID, req.HasTools)
	if !req.HasTools {
		log.Printf("debug: strategy/filter: toolCallingFilter.Judge: no tools -> Keep")
		return Keep
	}
	params, ok := supportedParameters(e)
	if !ok {
		log.Printf("debug: strategy/filter: toolCallingFilter.Judge: no supported_parameters metadata -> Unknown")
		return Unknown
	}
	log.Printf("debug: strategy/filter: toolCallingFilter.Judge: supported_parameters=%v", params)
	for _, p := range params {
		if p == "tools" {
			log.Printf("debug: strategy/filter: toolCallingFilter.Judge: tools supported -> Keep")
			return Keep
		}
	}
	log.Printf("debug: strategy/filter: toolCallingFilter.Judge: tools not supported -> Drop")
	return Drop // the provider listed its parameters and tools is not one
}

// supportedParameters reads the "supported_parameters" metadata: []string
// straight from a scan, []any once the catalog has been through JSON.
func supportedParameters(e catalog.CatalogEntry) ([]string, bool) {
	log.Printf("debug: strategy/filter: supportedParameters: provider=%s model=%s metadata=%v", e.ProviderID, e.ModelID, e.Metadata)
	switch v := e.Metadata["supported_parameters"].(type) {
	case []string:
		log.Printf("debug: strategy/filter: supportedParameters: found []string: %v", v)
		return v, true
	case []any:
		out := make([]string, 0, len(v))
		for _, p := range v {
			if s, ok := p.(string); ok {
				out = append(out, s)
			}
		}
		log.Printf("debug: strategy/filter: supportedParameters: found []any: %v", out)
		return out, true
	}
	log.Printf("debug: strategy/filter: supportedParameters: no supported_parameters metadata")
	return nil, false
}
