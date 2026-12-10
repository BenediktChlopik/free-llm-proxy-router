package strategy

import (
	"log"
	"sort"

	"github.com/kaiser-data/free-llm-proxy-router/pkg/catalog"
	"github.com/kaiser-data/free-llm-proxy-router/pkg/models"
)

// providerSpeedScore gives a relative speed score per provider (lower = faster).
// Cerebras is the fastest (~2600 tok/s), then Groq (~750 tok/s), then others.
var providerSpeedScore = map[string]float64{
	"cerebras":    1.0,
	"groq":        2.0,
	"gemini":      3.0,
	"openrouter":  4.0,
	"mistral":     5.0,
	"together":    5.0,
	"deepseek":    6.0,
	"cohere":      6.0,
	"nvidia-nim":  5.0,
	"huggingface": 8.0,
}

// StrategySpeed prefers providers known for the lowest latency,
// then selects the smallest model within that provider (smallest = fastest).
type StrategySpeed struct{}

func (s *StrategySpeed) Name() string { return "speed" }

// speedScore is lower for faster answers: provider speed first (×1000), then
// model size (smaller = faster). Shared by speed and parallel.
func speedScore(e *catalog.CatalogEntry) float64 {
	log.Printf("debug: strategy/speed: speedScore provider=%s model=%s", e.ProviderID, e.ModelID)
	provScore, ok := providerSpeedScore[e.ProviderID]
	if !ok {
		provScore = 7.0 // unknown provider = slower by default
		log.Printf("debug: strategy/speed: unknown provider %s, speedScore=7.0", e.ProviderID)
	}
	params := e.ParamScale()
	size := params.Effective
	if size == 0 {
		size = params.Billions
		log.Printf("debug: strategy/speed: effective size was 0, using billions %f", params.Billions)
	}
	if size == 0 {
		size = 100 // unknown = treat as large for speed ranking
		log.Printf("debug: strategy/speed: size was 0, defaulting to 100")
	}
	result := provScore*1000 + size
	log.Printf("debug: strategy/speed: final score=%f (provScore=%f size=%f)", result, provScore, size)
	return result
}

func (s *StrategySpeed) Rank(req Request, entries []catalog.CatalogEntry, enriched *models.EnrichedCatalog) []RankedEntry {
	log.Printf("debug: strategy/speed: Rank: %d entries to rank", len(entries))
	ranked := make([]RankedEntry, 0, len(entries))
	for i, e := range entries {
		if !e.IsFree {
			log.Printf("debug: strategy/speed: entry %d skipped not free: provider=%s model=%s", i, e.ProviderID, e.ModelID)
			continue
		}
		score := speedScore(&entries[i])
		log.Printf("debug: strategy/speed: entry %d score=%f", i, score)
		ranked = append(ranked, RankedEntry{
			Entry:      &entries[i],
			ProviderID: e.ProviderID,
			ModelID:    e.ModelID,
			Score:      score,
		})
	}
	log.Printf("debug: strategy/speed: ranked %d candidates after sorting", len(ranked))
	sort.Slice(ranked, func(i, j int) bool {
		return ranked[i].Score < ranked[j].Score
	})
	return ranked
}
