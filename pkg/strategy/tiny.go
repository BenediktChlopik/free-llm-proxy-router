package strategy

import (
	"log"
	"sort"

	"github.com/kaiser-data/free-llm-proxy-router/pkg/catalog"
	"github.com/kaiser-data/free-llm-proxy-router/pkg/models"
)

// StrategyTiny selects models under 3B effective parameters.
// Ideal for tasks where latency and quota preservation matter more than quality.
type StrategyTiny struct{}

func (s *StrategyTiny) Name() string { return "tiny" }

func (s *StrategyTiny) Rank(req Request, entries []catalog.CatalogEntry, enriched *models.EnrichedCatalog) []RankedEntry {
	log.Printf("debug: strategy/tiny: Rank: %d entries to rank", len(entries))
	ranked := make([]RankedEntry, 0, len(entries))
	for i, e := range entries {
		if !e.IsFree {
			log.Printf("debug: strategy/tiny: entry %d skipped not free: provider=%s model=%s", i, e.ProviderID, e.ModelID)
			continue
		}
		params := e.ParamScale()
		effective := params.Effective
		if effective == 0 {
			effective = params.Billions
			log.Printf("debug: strategy/tiny: effective was 0, using billions %f", params.Billions)
		}

		var score float64
		if effective > 0 && effective < 3 {
			score = effective // within tiny: smaller = better
			log.Printf("debug: strategy/tiny: entry %d provider=%s model=%s effective=%.1f -> score=%.1f (tiny)", i, e.ProviderID, e.ModelID, effective, score)
		} else if effective == 0 {
			score = 2.0 // unknown size — place with tiny
			log.Printf("debug: strategy/tiny: entry %d provider=%s model=%s effective=0 -> score=2.0 (unknown)", i, e.ProviderID, e.ModelID)
		} else {
			score = effective + 10 // not tiny — deprioritise
			log.Printf("debug: strategy/tiny: entry %d provider=%s model=%s effective=%.1f -> score=%.1f (not tiny)", i, e.ProviderID, e.ModelID, effective, score)
		}
		ranked = append(ranked, RankedEntry{
			Entry:      &entries[i],
			ProviderID: e.ProviderID,
			ModelID:    e.ModelID,
			Score:      score,
		})
	}
	log.Printf("debug: strategy/tiny: ranked %d candidates after sorting", len(ranked))
	sort.Slice(ranked, func(i, j int) bool {
		return ranked[i].Score < ranked[j].Score
	})
	return ranked
}
