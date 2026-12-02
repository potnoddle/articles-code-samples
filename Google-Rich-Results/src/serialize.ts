export function serializeGraph(graph: Record<string, unknown>): string {
  return JSON.stringify(graph, (_k, v) =>
    v === null || v === undefined || v === '' ? undefined : v
  , 2).replace(/</g, '\\u003c');
}

export function renderScriptTag(graph: Record<string, unknown>): string {
  return `<script type="application/ld+json">\n${serializeGraph(graph)}\n</script>`;
}