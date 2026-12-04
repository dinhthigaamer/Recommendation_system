import { useMemo } from "react";
import { MarkerType } from "@xyflow/react";
import type { Component, Graph } from "../types";
import { FlowView, type XY } from "./FlowView";

const NAMES: Record<Component, string> = {
  ui: "Giao diện", api: "API", controller: "Bộ điều khiển", tools: "Công cụ ML", profiler: "Hồ sơ người dùng",
  planner: "Lập kế hoạch", verifier: "Kiểm chứng", critic: "Phản biện", webscout: "Tìm web", openai: "OpenAI",
  sqlite: "SQLite",
};
const SIZE = { width: 200, height: 56 };

export function HldGraph({ graph, dragged }: { graph: Graph; dragged: Record<string, XY> }) {
  const items = useMemo(() => graph.hldNodes.map(n => ({
    id: n.id,
    data: { title: NAMES[n.id], sub: n.id, cls: `k-ext${n.active ? " active" : ""}`, pill: n.calls ? `${n.calls}` : undefined },
  })), [graph.hldNodes]);
  const edges = useMemo(() => graph.hldEdges.map(e => ({
    id: e.id, source: e.from, target: e.to, from: e.from, to: e.to, type: "step", label: String(e.count),
    animated: e.active, markerEnd: { type: MarkerType.ArrowClosed },
    style: e.active ? { stroke: "var(--run)", strokeWidth: 2 } : undefined,
  })), [graph.hldEdges]);
  return <FlowView items={items} edges={edges} size={SIZE} dir="LR" dragged={dragged} />;
}
