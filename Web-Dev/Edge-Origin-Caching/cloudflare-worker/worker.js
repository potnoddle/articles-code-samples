/**
 * Cloudflare Worker: Edge Maintenance Mode & Cache Revalidation Router
 *
 * Implements:
 * 1. 503 Service Unavailable with Retry-After header during active maintenance.
 * 2. Bypass header / IP allow-list for developer smoke testing.
 * 3. Conditional 304 revalidation pass-through to origin when active.
 */

// Toggle via Cloudflare Environment Variable or KV
const MAINTENANCE_MODE = false;
const RETRY_AFTER_SECONDS = 300;

// Allowed IP addresses or bypass tokens for testing behind maintenance
const ALLOWED_IPS = ["203.0.113.195"];
const BYPASS_HEADER_NAME = "X-Maintenance-Bypass";
// Set with: wrangler secret put BYPASS_HEADER_SECRET

export default {
  async fetch(request, env, ctx) {
    const clientIp = request.headers.get("CF-Connecting-IP") || "";
    const bypassToken = request.headers.get(BYPASS_HEADER_NAME) || "";

    const isMaintenance = env.MAINTENANCE_MODE === "true" || MAINTENANCE_MODE;
    const isAllowed = ALLOWED_IPS.includes(clientIp) || (!!env.BYPASS_HEADER_SECRET && bypassToken === env.BYPASS_HEADER_SECRET);

    // 1. Edge Maintenance Interception
    if (isMaintenance && !isAllowed) {
      return new Response(getMaintenanceHtml(), {
        status: 503,
        statusText: "Service Unavailable",
        headers: {
          "Content-Type": "text/html; charset=utf-8",
          "Retry-After": RETRY_AFTER_SECONDS.toString(),
          "Cache-Control": "no-store, no-cache, must-revalidate",
        },
      });
    }

    // 2. Pass-through to Origin (preserves conditional If-None-Match headers)
    const response = await fetch(request);

    // 3. Cache Revalidation Headers Optimization
    const modifiedHeaders = new Headers(response.headers);
    if (!modifiedHeaders.has("Cache-Control")) {
      modifiedHeaders.set("Cache-Control", "public, max-age=3600, stale-while-revalidate=86400");
    }

    return new Response(response.body, {
      status: response.status,
      statusText: response.statusText,
      headers: modifiedHeaders,
    });
  },
};

function getMaintenanceHtml() {
  return `<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>Scheduled Maintenance</title>
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <style>
    body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: #0f172a; color: #f8fafc; display: flex; align-items: center; justify-content: center; height: 100vh; margin: 0; }
    .card { max-width: 480px; padding: 2.5rem; background: #1e293b; border-radius: 12px; border: 1px solid #334155; text-align: center; }
    h1 { font-size: 1.5rem; margin-top: 0; color: #38bdf8; }
    p { line-height: 1.6; color: #94a3b8; font-size: 0.95rem; }
  </style>
</head>
<body>
  <div class="card">
    <h1>System Maintenance in Progress</h1>
    <p>We are executing scheduled platform updates. Normal service will resume shortly.</p>
    <p><small>HTTP 503 • Retry-After: 300 seconds</small></p>
  </div>
</body>
</html>`;
}
