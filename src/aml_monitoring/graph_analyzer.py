from collections import defaultdict, deque
from datetime import datetime, timedelta
from typing import Any, Deque, Dict, List, Optional, Set, Tuple

import networkx as nx
from pydantic import BaseModel, Field

from config.settings import get_aml_rules
from src.ingestion.schema_validator import TransactionEvent


class GraphRiskResult(BaseModel):
    transaction_id: str
    graph_network_score: float = Field(..., ge=0.0, le=1.0)
    cycle_detected: bool = False
    cycles: List[List[str]] = Field(default_factory=list)
    shared_device_accounts: List[str] = Field(default_factory=list)
    is_mule_hub: bool = False
    reasons: List[str] = Field(default_factory=list)


class AMLGraphAnalyzer:
    """High-throughput NetworkX graph analyzer with O(1) window pruning and bounded BFS."""

    def __init__(self, rules: Optional[Dict[str, Any]] = None) -> None:
        self.rules = rules or get_aml_rules()
        circ_cfg = self.rules.get("circular_flow", {})
        self.cycle_enabled: bool = bool(circ_cfg.get("enabled", True))
        self.max_hop_length: int = int(circ_cfg.get("max_hop_length", 5))
        self.min_cycle_amount: float = float(circ_cfg.get("min_cycle_amount", 2000.0))
        self.lookback_hours: float = float(circ_cfg.get("lookback_hours", 72))

        self.graph = nx.DiGraph()
        self._edge_events: Deque[Tuple[str, str, datetime, float]] = deque()
        self._device_to_accounts: Dict[str, Set[str]] = defaultdict(set)
        self._latest_ts: Optional[datetime] = None

    def _prune_expired(self, now: datetime) -> None:
        cutoff = now - timedelta(hours=self.lookback_hours)
        while self._edge_events and self._edge_events[0][2] < cutoff:
            src, dst, _, amt = self._edge_events.popleft()
            if self.graph.has_edge(src, dst):
                self.graph[src][dst]["tx_count"] -= 1
                self.graph[src][dst]["total_amount"] -= amt
                if self.graph[src][dst]["tx_count"] <= 0:
                    self.graph.remove_edge(src, dst)
                    for node in (src, dst):
                        if self.graph.has_node(node) and self.graph.degree(node) == 0:
                            self.graph.remove_node(node)

    def ingest_transaction(self, tx: TransactionEvent) -> None:
        now = tx.timestamp
        if self._latest_ts is None or now > self._latest_ts:
            self._latest_ts = now
            self._prune_expired(now)

        if tx.sender_id != tx.receiver_id:
            self._edge_events.append((tx.sender_id, tx.receiver_id, now, tx.amount))
            if self.graph.has_edge(tx.sender_id, tx.receiver_id):
                self.graph[tx.sender_id][tx.receiver_id]["total_amount"] += tx.amount
                self.graph[tx.sender_id][tx.receiver_id]["tx_count"] += 1
                self.graph[tx.sender_id][tx.receiver_id]["last_seen"] = now.isoformat()
            else:
                self.graph.add_edge(
                    tx.sender_id,
                    tx.receiver_id,
                    total_amount=tx.amount,
                    tx_count=1,
                    last_seen=now.isoformat(),
                )

        if tx.device_id and not tx.device_id.startswith("DEV-UNK-"):
            self._device_to_accounts[tx.device_id].add(tx.sender_id)

    def _find_high_value_cycles(self, sender_id: str, receiver_id: str) -> List[List[str]]:
        min_edge_amt = self.min_cycle_amount * 0.75
        max_depth = max(1, self.max_hop_length - 1)
        cycles: List[List[str]] = []

        queue: Deque[Tuple[str, List[str]]] = deque([(receiver_id, [receiver_id])])
        visited: Set[str] = {receiver_id}
        edge_checks = 0

        while queue and edge_checks < 400:
            curr, path = queue.popleft()
            if len(path) > max_depth:
                continue
            for nbr in self.graph.successors(curr):
                edge_checks += 1
                if self.graph[curr][nbr]["total_amount"] < min_edge_amt:
                    continue
                if nbr == sender_id:
                    cycles.append([sender_id] + path + [sender_id])
                    if len(cycles) >= 2:
                        return cycles
                elif nbr not in visited and len(path) < max_depth:
                    visited.add(nbr)
                    queue.append((nbr, path + [nbr]))
        return cycles

    def analyze_transaction(self, tx: TransactionEvent) -> GraphRiskResult:
        self.ingest_transaction(tx)

        score = 0.0
        reasons: List[str] = []
        cycles: List[List[str]] = []
        cycle_detected = False
        is_mule_hub = False

        if (
            self.cycle_enabled
            and tx.amount >= self.min_cycle_amount
            and tx.sender_id != tx.receiver_id
            and self.graph.has_node(tx.receiver_id)
            and self.graph.has_node(tx.sender_id)
        ):
            cycles = self._find_high_value_cycles(tx.sender_id, tx.receiver_id)
            if cycles:
                cycle_detected = True
                score += 0.65
                reasons.append(
                    f"Circular money flow detected ({len(cycles[0]) - 1}-hop ring: "
                    f"{' -> '.join(cycles[0])})"
                )

        for node in (tx.sender_id, tx.receiver_id):
            if self.graph.has_node(node):
                in_deg = self.graph.in_degree(node)
                out_deg = self.graph.out_degree(node)
                if (in_deg >= 3 and out_deg >= 2) or (in_deg >= 5) or (out_deg >= 6):
                    is_mule_hub = True
                    score += 0.30
                    reasons.append(
                        f"Mule hub behavior on {node} (in-degree={in_deg}, out-degree={out_deg})"
                    )
                    break

        shared_accounts = sorted(self._device_to_accounts.get(tx.device_id, set()))
        if len(shared_accounts) >= 2:
            score += 0.35
            reasons.append(
                f"Device {tx.device_id} shared across {len(shared_accounts)} accounts: "
                f"{', '.join(shared_accounts[:4])}"
            )

        return GraphRiskResult(
            transaction_id=tx.transaction_id,
            graph_network_score=min(1.0, round(score, 4)),
            cycle_detected=cycle_detected,
            cycles=cycles,
            shared_device_accounts=shared_accounts if len(shared_accounts) >= 2 else [],
            is_mule_hub=is_mule_hub,
            reasons=reasons,
        )

    def get_entity_subgraph(self, entity_id: str, radius: int = 2) -> Dict[str, Any]:
        if not self.graph.has_node(entity_id):
            return {"nodes": [], "edges": []}

        undirected = self.graph.to_undirected(as_view=True)
        sub_nodes = nx.single_source_shortest_path_length(
            undirected, entity_id, cutoff=radius
        ).keys()
        sub = self.graph.subgraph(sub_nodes)

        nodes = [
            {
                "id": n,
                "in_degree": int(sub.in_degree(n)),
                "out_degree": int(sub.out_degree(n)),
                "is_target": n == entity_id,
            }
            for n in sub.nodes()
        ]
        edges = [
            {
                "source": u,
                "target": v,
                "total_amount": round(float(d.get("total_amount", 0.0)), 2),
                "tx_count": int(d.get("tx_count", 1)),
            }
            for u, v, d in sub.edges(data=True)
        ]
        return {"nodes": nodes, "edges": edges}
