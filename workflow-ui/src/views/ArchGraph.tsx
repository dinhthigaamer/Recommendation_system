import { useMemo } from "react";
import { MarkerType } from "@xyflow/react";
import type { Graph } from "../types";
import { FlowView, type XY } from "./FlowView";

const SIZE = { width: 200, height: 76 };
const STATUS_VI = { ok: "xong", fallback: "dự phòng", skipped: "bỏ qua", error: "lỗi", running: "đang chạy" };

export function ArchGraph({ graph, dragged, onSelect }: {
  graph: Graph; dragged: Record<string, XY>; onSelect: (id: string | null) => void;
}) {
  const items = useMemo(() => graph.archNodes.map(n => ({
    id: n.id,
    data: {
      title: n.id, sub: n.agent ?? n.component, pill: n.kind, status: STATUS_VI[n.status],
      cls: `k-${n.kind} st-${n.status}${n.status === "running" ? " active" : ""}`,
    },
  })), [graph.archNodes]);
  const edges = useMemo(() => graph.archEdges.map(e => ({
    id: e.id, source: e.from, target: e.to, from: e.from, to: e.to, type: "step", label: e.label || undefined,
    markerEnd: { type: MarkerType.ArrowClosed, ...(e.loop ? { color: "var(--loop)" } : {}) },
    // the loop edge runs backwards, so route it over the side handles
    ...(e.loop ? { sourceHandle: "ls", targetHandle: "lt", style: { stroke: "var(--loop)", strokeWidth: 2 } } : {}),
  })), [graph.archEdges]);
  return <FlowView items={items} edges={edges} size={SIZE} dir="TB" dragged={dragged} onSelect={onSelect} />;
}
