package strategy

import (
	"log"
	"sort"

	"github.com/kaiser-data/free-llm-proxy-router/pkg/catalog"
	"github.com/kaiser-data/free-llm-proxy-router/pkg/models"
)

// StrategyPerformance prefers the largest available models (highest Effective params).
type StrategyPerformance struct{}

func (s *StrategyPerformance) Name() string { return "performance" }

func (s *StrategyPerformance) Rank(req Request, entries []catalog.CatalogEntry, enriched *models.EnrichedCatalog) []RankedEntry {
	log.Printf("debug: strategy/performance: Rank: %d entries to rank", len(entries))
	ranked := make([]RankedEntry, 0, len(entries))
	for i, e := range entries {
		if !e.IsFree {
			log.Printf("debug: strategy/performance: entry %d skipped not free: provider=%s model=%s", i, e.ProviderID, e.ModelID)
			continue
		}
		params := e.ParamScale()
		effective := params.Effective
		if effective == 0 {
			effective = params.Billions
			log.Printf("debug: strategy/performance: effective was 0, using billions %f", params.Billions)
		}
		log.Printf("debug: strategy/performance: entry %d provider=%s model=%s effective=%.1f score=%f", i, e.ProviderID, e.ModelID, effective, -effective)
		ranked = append(ranked, RankedEntry{
			Entry:      &entries[i],
			ProviderID: e.ProviderID,
			ModelID:    e.ModelID,
			// Lower score = higher priority; invert effective params
			Score: -effective,
		})
	}
	log.Printf("debug: strategy/performance: ranked %d candidates after sorting", len(ranked))
	sort.Slice(ranked, func(i, j int) bool {
		return ranked[i].Score < ranked[j].Score
	})
	return ranked
}
