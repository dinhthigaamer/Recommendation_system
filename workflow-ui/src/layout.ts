import dagre from "@dagrejs/dagre";

/** Top-left positions per node id; dagre gives centres. */
export function layout(nodes: { id: string; width: number; height: number }[], edges: { from: string; to: string }[],
                       dir: "LR" | "TB"): Record<string, { x: number; y: number }> {
  const g = new dagre.graphlib.Graph();
  g.setGraph({ rankdir: dir, nodesep: 40, ranksep: 70 });
  g.setDefaultEdgeLabel(() => ({}));
  for (const n of nodes) g.setNode(n.id, { width: n.width, height: n.height });
  for (const e of edges) if (g.hasNode(e.from) && g.hasNode(e.to)) g.setEdge(e.from, e.to);
  dagre.layout(g);
  return Object.fromEntries(nodes.map(n => {
    const p = g.node(n.id);
    return [n.id, { x: p.x - n.width / 2, y: p.y - n.height / 2 }];
  }));
}
