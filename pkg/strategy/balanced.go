package strategy

import (
	"log"
	"sort"

	"github.com/kaiser-data/free-llm-proxy-router/pkg/catalog"
	"github.com/kaiser-data/free-llm-proxy-router/pkg/models"
)

// StrategyBalanced picks models in the 14-79B effective-parameter range.
// It spreads load evenly across providers rather than always hitting one.
type StrategyBalanced struct{}

func (s *StrategyBalanced) Name() string { return "balanced" }

func (s *StrategyBalanced) Rank(req Request, entries []catalog.CatalogEntry, enriched *models.EnrichedCatalog) []RankedEntry {
	log.Printf("debug: strategy/balanced: Rank: %d entries to rank", len(entries))
	ranked := make([]RankedEntry, 0, len(entries))
	for i, e := range entries {
		if !e.IsFree {
			log.Printf("debug: strategy/balanced: entry %d skipped not free: provider=%s model=%s", i, e.ProviderID, e.ModelID)
			continue
		}
		params := e.ParamScale()
		tier := models.ClassifyTier(params)
		score := balancedScore(e, tier)
		log.Printf("debug: strategy/balanced: entry %d provider=%s model=%s tier=%s score=%f", i, e.ProviderID, e.ModelID, tier, score)
		ranked = append(ranked, RankedEntry{
			Entry:      &entries[i],
			ProviderID: e.ProviderID,
			ModelID:    e.ModelID,
			Score:      score,
		})
	}
	log.Printf("debug: strategy/balanced: ranked %d candidates after sorting", len(ranked))
	sort.Slice(ranked, func(i, j int) bool {
		return ranked[i].Score < ranked[j].Score
	})
	return ranked
}

// balancedScore gives the lowest score to Balanced-tier models, then small, then performance.
func balancedScore(e catalog.CatalogEntry, tier models.ModelTier) float64 {
	log.Printf("debug: strategy/balanced: balancedScore: provider=%s model=%s tier=%s", e.ProviderID, e.ModelID, tier)
	base := map[models.ModelTier]float64{
		models.TierBalanced:    1.0,
		models.TierSmall:       2.0,
		models.TierPerformance: 3.0,
		models.TierTiny:        4.0,
	}[tier]
	log.Printf("debug: strategy/balanced: balancedScore: base score=%f", base)
	return base
}
