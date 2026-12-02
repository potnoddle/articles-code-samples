# Rich Results Experiment — Entity Graph & SERP Prominence

Companion code for the article **Google Rich Results & SERP Prominence: Unlocking Visual Real Estate and Entity Authority**.

Builds on the defensive patterns from the schema-validation experiment and adds:

- A typed `@graph` builder that links Organization, WebSite and AggregateRating with stable `@id`s.
- Server-side serialisation that never emits empty rating nodes.
- Playwright fixtures that assert the presence of the connected graph.

## Quick Start

```bash
cd Web-Dev/Google-Rich-Results
npm install
npx playwright install chromium
npm test
```

## Relationship to the previous experiment

The JobPosting defensive builder from `schema-validation-experiment` is still the right tool for careers pages. This harness focuses on the homepage / entity-anchoring graph that drives Knowledge Panel eligibility and star ratings.

## File Inventory

| File | Purpose |
|------|---------|
| `src/entity-graph.ts` | Builds a connected @graph with Organization + AggregateRating |
| `src/serialize.ts` | Safe JSON-LD serialiser |
| `fixtures/homepage-with-graph.html` | Valid connected graph |
| `fixtures/homepage-broken-rating.html` | Missing rating bounds (must be suppressed) |
| `tests/graph.spec.ts` | Playwright + unit assertions |