#!/usr/bin/env bash
# Purge Cloudflare Edge Cache post-deployment hook
set -euo pipefail

ZONE_ID="${CLOUDFLARE_ZONE_ID:-}"
API_TOKEN="${CLOUDFLARE_API_TOKEN:-}"

if [[ -z "$ZONE_ID" || -z "$API_TOKEN" ]]; then
  echo "Error: CLOUDFLARE_ZONE_ID and CLOUDFLARE_API_TOKEN must be set." >&2
  exit 1
fi

echo "Triggering Cloudflare cache purge for Zone: ${ZONE_ID}..."

RESPONSE=$(curl -s -X POST "https://api.cloudflare.com/client/v4/zones/${ZONE_ID}/purge_cache" \
  -H "Authorization: Bearer ${API_TOKEN}" \
  -H "Content-Type: application/json" \
  --data '{"purge_everything":true}')

SUCCESS=$(echo "$RESPONSE" | grep -o '"success":true' || true)

if [[ -n "$SUCCESS" ]]; then
  echo "Cloudflare cache purged successfully."
else
  echo "Cloudflare cache purge failed: $RESPONSE" >&2
  exit 1
fi
