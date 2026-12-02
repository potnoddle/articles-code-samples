/**
 * Connected entity graph for SERP prominence.
 * Emits a single @graph that links Organization → WebSite → AggregateRating
 * via stable @id references. Incomplete rating data is suppressed.
 */

export interface OrgInput {
  id: string;               // e.g. "https://www.example.com/#organization"
  name: string;
  url: string;
  logo?: string;
  sameAs?: string[];
  address?: {
    streetAddress?: string;
    addressLocality: string;
    addressRegion?: string;
    postalCode?: string;
    addressCountry: string;
  };
}

export interface RatingInput {
  ratingValue: number;
  reviewCount: number;
  bestRating?: number;
  worstRating?: number;
}

export type GraphResult = {
  ok: true;
  graph: Record<string, unknown>;
} | {
  ok: false;
  reason: string;
};

export function buildEntityGraph(
  org: OrgInput,
  rating?: RatingInput | null
): GraphResult {
  if (!org.name?.trim() || !org.url?.trim()) {
    return { ok: false, reason: 'Organization requires name and url' };
  }

  const organization: Record<string, unknown> = {
    '@type': 'Organization',
    '@id': org.id,
    name: org.name.trim(),
    url: org.url.trim(),
  };

  if (org.logo) organization.logo = org.logo;
  if (org.sameAs?.length) organization.sameAs = org.sameAs;
  if (org.address) {
    organization.address = {
      '@type': 'PostalAddress',
      ...org.address,
    };
  }

  // Only attach AggregateRating when every required field is present
  if (rating) {
    if (
      typeof rating.ratingValue !== 'number' ||
      typeof rating.reviewCount !== 'number' ||
      rating.reviewCount < 1
    ) {
      // Suppress rather than emit an invalid node
      // (caller can still emit the Organization without stars)
    } else {
      organization.aggregateRating = {
        '@type': 'AggregateRating',
        ratingValue: rating.ratingValue,
        reviewCount: rating.reviewCount,
        bestRating: rating.bestRating ?? 5,
        worstRating: rating.worstRating ?? 1,
      };
    }
  }

  const website = {
    '@type': 'WebSite',
    '@id': `${new URL(org.url).origin}/#website`,
    url: org.url,
    name: org.name,
    publisher: { '@id': org.id },
  };

  return {
    ok: true,
    graph: {
      '@context': 'https://schema.org',
      '@graph': [organization, website],
    },
  };
}