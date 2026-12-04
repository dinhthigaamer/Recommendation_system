import { useEffect, useState } from "react";
import { applyNodeChanges, Background, BackgroundVariant, Controls, Handle, Position, ReactFlow, useReactFlow,
  type Edge, type Node, type NodeChange, type NodeProps } from "@xyflow/react";
import { layout } from "../layout";

export type XY = { x: number; y: number };
export interface CardData extends Record<string, unknown> {
  title: string; sub: string; cls: string; pill?: string; status?: string; tb?: boolean;
}

function Card({ data, selected }: NodeProps<Node<CardData>>) {
  return (
    <div className={`nd ${data.cls}${selected ? " sel" : ""}`}>
      <Handle type="target" position={data.tb ? Position.Top : Position.Left} />
      <Handle type="source" position={data.tb ? Position.Bottom : Position.Right} />
      <Handle id="ls" type="source" position={Position.Right} />
      <Handle id="lt" type="target" position={Position.Right} />
      <span className="nt">{data.title}</span>
      {data.pill && <span className="pill">{data.pill}</span>}
      <span className="ns">{data.sub}</span>
      {data.status && <span className="st"><i className="dot" />{data.status}</span>}
    </div>
  );
}
const nodeTypes = { card: Card };

export interface FlowItem { id: string; data: CardData }
export type FlowEdge = Edge & { from: string; to: string };

/** Dagre layout plus drag: a node the user moved keeps its spot (in `dragged`) when new nodes arrive. */
const FIT = { padding: 0.15, maxZoom: 1 };

function Refit({ count }: { count: number }) {
  const { fitView } = useReactFlow();
  useEffect(() => {
    const t = setTimeout(() => fitView(FIT), 60);
    return () => clearTimeout(t);
  }, [count, fitView]);
  return null;
}

export function FlowView({ items, edges, size, dir, dragged, onSelect }: {
  items: FlowItem[]; edges: FlowEdge[]; size: { width: number; height: number }; dir: "LR" | "TB";
  dragged: Record<string, XY>; onSelect?: (id: string | null) => void;
}) {
  const [nodes, setNodes] = useState<Node<CardData>[]>([]);
  useEffect(() => {
    const pos = layout(items.map(i => ({ id: i.id, ...size })), edges, dir);
    // a node already on screen keeps its position; only new ids take the dagre spot
    setNodes(prev => items.map(i => {
      const old = prev.find(p => p.id === i.id);
      return { id: i.id, type: "card", data: { ...i.data, tb: dir === "TB" },
        position: old?.position ?? dragged[i.id] ?? pos[i.id], selected: old?.selected };
    }));
  }, [items, edges, size, dir, dragged]);
  const onChange = (c: NodeChange[]) => setNodes(n => applyNodeChanges(c, n) as Node<CardData>[]);
  return (
    <ReactFlow nodes={nodes} edges={edges} nodeTypes={nodeTypes} onNodesChange={onChange} nodesDraggable fitView fitViewOptions={FIT}
      colorMode="system" nodesConnectable={false}
      onNodeDragStop={(_, n) => { dragged[n.id] = n.position; }}
      onNodeClick={(_, n) => onSelect?.(n.id)} onPaneClick={() => onSelect?.(null)}>
      <Background variant={BackgroundVariant.Dots} gap={18} size={1.4} color="var(--dot)" />
      <Refit count={nodes.length} />
      <Controls />
    </ReactFlow>
  );
}
