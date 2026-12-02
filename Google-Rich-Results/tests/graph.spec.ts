import { test, expect } from '@playwright/test';
import path from 'path';
import { buildEntityGraph } from '../src/entity-graph';
import { serializeGraph } from '../src/serialize';

const fixtures = path.join(__dirname, '..', 'fixtures');

test.describe('Entity graph builder', () => {
  test('emits connected Organization + WebSite with valid rating', () => {
    const result = buildEntityGraph(
      {
        id: 'https://www.example.com/#organization',
        name: 'Acme Retirement',
        url: 'https://www.example.com',
        sameAs: ['https://www.linkedin.com/company/acme'],
      },
      { ratingValue: 4.8, reviewCount: 1420 }
    );

    expect(result.ok).toBe(true);
    if (result.ok) {
      const nodes = result.graph['@graph'] as any[];
      expect(nodes).toHaveLength(2);
      expect(nodes[0].aggregateRating.ratingValue).toBe(4.8);
      expect(nodes[1].publisher['@id']).toBe(nodes[0]['@id']);
    }
  });

  test('suppresses AggregateRating when data is incomplete', () => {
    const result = buildEntityGraph(
      {
        id: 'https://www.example.com/#organization',
        name: 'Acme',
        url: 'https://www.example.com',
      },
      { ratingValue: 4.8, reviewCount: 0 } // invalid count
    );

    expect(result.ok).toBe(true);
    if (result.ok) {
      const org = (result.graph['@graph'] as any[])[0];
      expect(org.aggregateRating).toBeUndefined();
    }
  });

  test('strips empty/null fields and escapes < in serialized output', () => {
    const serialized = serializeGraph({
      '@context': 'https://schema.org',
      name: 'Acme </script><script>alert(1)</script>',
      empty: '',
      nullable: null,
      missing: undefined,
    });

    expect(serialized).not.toContain('</script>');
    expect(serialized).toContain('\\u003c/script>');
    const parsed = JSON.parse(serialized);
    expect(parsed.empty).toBeUndefined();
    expect(parsed.nullable).toBeUndefined();
    expect(parsed.missing).toBeUndefined();
  });
});

test.describe('Playwright graph extraction', () => {
  test('valid fixture contains linked @graph', async ({ page }) => {
    await page.goto(`file://${path.join(fixtures, 'homepage-with-graph.html')}`);
    const raw = await page.locator('script[type="application/ld+json"]').textContent();
    const parsed = JSON.parse(raw!);
    expect(parsed['@graph']).toHaveLength(2);
    expect(parsed['@graph'][0].aggregateRating.ratingValue).toBe(4.8);
    expect(parsed['@graph'][1].publisher['@id']).toBe(parsed['@graph'][0]['@id']);
  });

  test('broken-rating fixture has no AggregateRating node', async ({ page }) => {
    await page.goto(`file://${path.join(fixtures, 'homepage-broken-rating.html')}`);
    const raw = await page.locator('script[type="application/ld+json"]').textContent();
    const parsed = JSON.parse(raw!);
    expect(parsed['@graph'][0].aggregateRating).toBeUndefined();
  });
});
