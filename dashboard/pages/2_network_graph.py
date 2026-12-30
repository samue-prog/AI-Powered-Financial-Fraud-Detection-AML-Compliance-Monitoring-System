import os

import httpx
import networkx as nx
import plotly.graph_objects as go
import streamlit as st

API_URL = os.getenv("FRAML_API_URL", "http://localhost:8000")

st.set_page_config(page_title="AML Network Graph", layout="wide")
st.title("🕸️ AML Entity & Mule Network Explorer")

with httpx.Client(timeout=5.0) as client:
    cases = client.get(f"{API_URL}/api/v1/alerts", params={"limit": 50}).json()

suggested_ids = sorted({c["sender_id"] for c in cases}) if cases else ["CUST-0001"]
c1, c2 = st.columns([2, 1])
entity_id = c1.text_input("Inspect Entity ID", value=suggested_ids[0])
radius = c2.slider("Graph Hop Radius", min_value=1, max_value=3, value=2)

with httpx.Client(timeout=10.0) as client:
    net = client.get(f"{API_URL}/api/v1/transactions/network/{entity_id}", params={"radius": radius}).json()

nodes = net.get("nodes", [])
edges = net.get("edges", [])

if not nodes:
    st.info(f"No recent graph flows recorded for `{entity_id}` yet. Stream transactions first.")
    st.stop()

G = nx.DiGraph()
for n in nodes:
    G.add_node(n["id"], **n)
for e in edges:
    G.add_edge(e["source"], e["target"], **e)

pos = nx.spring_layout(G, seed=42)

edge_x, edge_y = [], []
for u, v in G.edges():
    x0, y0 = pos[u]
    x1, y1 = pos[v]
    edge_x.extend([x0, x1, None])
    edge_y.extend([y0, y1, None])

edge_trace = go.Scatter(
    x=edge_x,
    y=edge_y,
    line=dict(width=1.5, color="#888"),
    hoverinfo="none",
    mode="lines",
)

node_x, node_y, node_text, node_color, node_size = [], [], [], [], []
for n in G.nodes(data=True):
    nid, attrs = n
    x, y = pos[nid]
    node_x.append(x)
    node_y.append(y)
    in_d = attrs.get("in_degree", 0)
    out_d = attrs.get("out_degree", 0)
    node_text.append(f"{nid}<br>In-degree: {in_d} | Out-degree: {out_d}")
    node_color.append("#e74c3c" if attrs.get("is_target") else "#3498db")
    node_size.append(28 if attrs.get("is_target") else 18 + min(12, (in_d + out_d) * 2))

node_trace = go.Scatter(
    x=node_x,
    y=node_y,
    mode="markers+text",
    text=[n for n in G.nodes()],
    textposition="top center",
    hovertext=node_text,
    hoverinfo="text",
    marker=dict(size=node_size, color=node_color, line=dict(width=2, color="white")),
)

fig = go.Figure(
    data=[edge_trace, node_trace],
    layout=go.Layout(
        title=f"Money Flow Subgraph around {entity_id} ({len(nodes)} nodes, {len(edges)} edges)",
        showlegend=False,
        hovermode="closest",
        height=520,
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
    ),
)
st.plotly_chart(fig, use_container_width=True)
st.subheader("Directed Transfers")
st.dataframe(edges, use_container_width=True)
