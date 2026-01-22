# Lagos Delivery Flux v1 - Design Document

**Date:** 2025-01-22
**Status:** Approved

---

## Overview

Lagos Delivery Flux is a real-time digital twin that simulates delivery logistics in the Yaba-Sabo-Surulere axis of Lagos. The goal is to provide a sandbox where a dispatch model can learn to optimize for consumer satisfaction despite infrastructure volatility.

**Primary Objective:** Maximize the "Global Consumer Score" by managing ETAs and resource allocation.
**Secondary Objective:** Visualize "sim-to-real" bottlenecks (e.g., how a flooded road in Surulere cascades into late deliveries in Yaba).

---

## Design Decisions

| Decision | Choice | Rationale |
|----------|--------|-----------|
| Road Network | Real OSM data via OSMnx | Authentic Lagos topology, realistic routing |
| Time Scale | Variable with controls (default 60:1) | Fast iteration + ability to slow down for observation |
| Backend Framework | FastAPI + python-socketio | Async-native, Pydantic validation, auto-docs |
| Order Generation | Hybrid Poisson + time-of-day | Realistic demand patterns with stochastic variability |
| Fleet Composition | Lean (5 bicycles, 10 motorbikes, 2 cars) | Forces hard dispatch decisions, clearer training signal |
| Simulation Paradigm | DES + ABS hybrid (SimPy) | Efficient event-driven scheduling + autonomous agent behavior |

---

## Consumer Score Thresholds

| Rating | Condition | Score |
|--------|-----------|-------|
| Great | Delivered ≤ 5 min before ETA | +10 |
| Good | Within ± 10 min of ETA | +5 |
| Bad | > 10 min late | -15 |
| Fail | > 30 min late (patience exhausted) | -50 |

The key insight: we score **accuracy of the ETA**, not raw speed.

---

## System Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                     FRONTEND (React)                        │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────────────┐ │
│  │ Leaflet Map │  │ D3 Agents   │  │ Scoreboard + Controls│ │
│  └─────────────┘  └─────────────┘  └─────────────────────┘ │
└────────────────────────┬────────────────────────────────────┘
                         │ WebSocket (Socket.IO)
                         ▼
┌─────────────────────────────────────────────────────────────┐
│                   BACKEND (FastAPI)                         │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────────┐  │
│  │ REST API     │  │ WS Bridge    │  │ CSV Exporter     │  │
│  │ /start /stop │  │ state push   │  │ /export endpoint │  │
│  └──────────────┘  └──────────────┘  └──────────────────┘  │
└────────────────────────┬────────────────────────────────────┘
                         │ In-process calls
                         ▼
┌─────────────────────────────────────────────────────────────┐
│                 SIMULATION ENGINE (SimPy)                   │
│  ┌────────────┐  ┌────────────┐  ┌────────────┐            │
│  │ RoadGraph  │  │ Agents     │  │ Dispatcher │            │
│  │ (OSMnx)    │  │ (Riders)   │  │ (Nearest)  │            │
│  └────────────┘  └────────────┘  └────────────┘            │
│  ┌────────────┐  ┌────────────┐  ┌────────────┐            │
│  │ Restaurants│  │ Weather    │  │ Orders     │            │
│  │ (PrepTime) │  │ (Floods)   │  │ (Poisson)  │            │
│  └────────────┘  └────────────┘  └────────────┘            │
└─────────────────────────────────────────────────────────────┘
```

**Data flow:** SimPy runs the discrete-event loop. Every tick, the backend collects agent positions, road states, and scores, then pushes a JSON snapshot over WebSocket. React renders the updated state.

---

## Core Data Models

### Road Graph (OSMnx)

```python
import osmnx as ox
import networkx as nx

class RoadGraph:
    def __init__(self):
        self.G: nx.MultiDiGraph = None
        self.nodes: dict[str, Node] = {}
        self.edges: dict[str, Edge] = {}

    @classmethod
    def from_osm(cls, place: str = "Yaba, Lagos, Nigeria") -> "RoadGraph":
        graph = cls()
        graph.G = ox.graph_from_place(place, network_type="drive", simplify=True)
        graph.G = ox.project_graph(graph.G)
        graph._build_internal_structures()
        return graph

    def shortest_path(self, origin: str, dest: str, agent_type: str) -> list[str]:
        def weight_fn(u, v, data):
            edge = self.edges[data['edge_id']]
            if edge.is_flooded and agent_type != "bicycle":
                return float('inf')
            return data['length'] * edge.current_friction
        return nx.shortest_path(self.G, origin, dest, weight=weight_fn)
```

### Nodes and Edges

```python
@dataclass
class Node:
    id: str
    lat: float
    lon: float
    node_type: Literal["intersection", "restaurant", "consumer"]

@dataclass
class Edge:
    id: str
    source: str
    target: str
    distance_km: float
    base_friction: float = 1.0
    current_friction: float = 1.0
    is_flooded: bool = False
```

### Delivery Agents

```python
@dataclass
class DeliveryAgent:
    id: str
    agent_type: Literal["bicycle", "motorbike", "car"]
    lat: float
    lon: float
    current_edge: str | None
    orders: list[str]
    status: Literal["idle", "en_route_pickup", "en_route_delivery"]

    @property
    def speed_kmh(self) -> float:
        return {"bicycle": 15, "motorbike": 40, "car": 30}[self.agent_type]

    @property
    def capacity(self) -> int:
        return {"bicycle": 1, "motorbike": 3, "car": 10}[self.agent_type]

    def can_traverse(self, edge: Edge) -> bool:
        if edge.is_flooded:
            return self.agent_type == "bicycle"
        return True
```

### Orders

```python
@dataclass
class Order:
    id: str
    restaurant_id: str
    consumer_node: str
    created_at: float
    promised_eta: float
    picked_up_at: float | None
    delivered_at: float | None
    assigned_agent: str | None
    status: Literal["pending", "preparing", "picked_up", "delivered", "cancelled"]
```

---

## SimPy Process Structure

The simulation uses a DES + ABS hybrid approach:
- **DES (Discrete Event Simulation):** SimPy's event-driven model for efficient time advancement
- **ABS (Agent-Based Simulation):** Each agent has autonomous behavior via its own process loop

### Main Simulation Class

```python
class Simulation:
    def __init__(self, env: simpy.Environment):
        self.env = env
        self.graph = RoadGraph.from_osm("yaba-sabo-surulere")
        self.agents: dict[str, DeliveryAgent] = {}
        self.orders: dict[str, Order] = {}
        self.restaurants: dict[str, Restaurant] = {}
        self.score = GlobalScore()

    def run(self):
        self.env.process(self.order_generator())
        self.env.process(self.weather_controller())
        self.env.process(self.rush_hour_controller())
        self.env.process(self.state_broadcaster())

        for agent in self.agents.values():
            self.env.process(self.agent_loop(agent))
```

### Order Generator (Hybrid Poisson)

```python
def order_generator(self):
    while True:
        multiplier = self.get_time_of_day_multiplier()  # 1.0 - 2.5x
        rate = BASE_RATE * multiplier
        wait = random.expovariate(rate)
        yield self.env.timeout(wait)

        order = self.spawn_random_order()
        self.dispatcher.assign(order)
```

### Weather Controller

```python
def weather_controller(self):
    while True:
        yield self.env.timeout(random.uniform(30, 90))  # mins between events

        flooded = random.sample(self.graph.edges, k=int(len(self.graph.edges) * 0.15))
        for edge in flooded:
            edge.is_flooded = True

        yield self.env.timeout(random.uniform(20, 40))

        for edge in flooded:
            edge.is_flooded = False
```

### Agent Loop

```python
def agent_loop(self, agent: DeliveryAgent):
    while True:
        if agent.status == "idle":
            yield self.env.timeout(1)
            continue

        path = self.get_agent_path(agent)
        for edge in path:
            if not agent.can_traverse(edge):
                yield from self.handle_blocked(agent, edge)
            else:
                travel_time = self.calculate_travel_time(agent, edge)
                yield self.env.timeout(travel_time)
                self.update_agent_position(agent, edge.target)
```

---

## WebSocket Protocol

The backend pushes simulation state at ~10 FPS for smooth frontend animation.

### Snapshot Payload

```python
@dataclass
class SimulationSnapshot:
    sim_time: float
    real_time: float
    speed_multiplier: float
    agents: list[AgentState]
    orders: list[OrderState]
    roads: list[RoadState]  # Only non-default state
    score: ScoreState
    weather: WeatherState

@dataclass
class AgentState:
    id: str
    agent_type: str
    lat: float
    lon: float
    status: str
    order_count: int
    heading: float

@dataclass
class RoadState:
    edge_id: str
    coordinates: list[tuple[float, float]]
    friction: float
    is_flooded: bool

@dataclass
class ScoreState:
    current: int
    rolling_avg: float
    great_count: int
    good_count: int
    bad_count: int
    fail_count: int
```

---

## Dispatch Logic

V1 uses "Nearest Available" with an interface for future ML models.

```python
from abc import ABC, abstractmethod

class BaseDispatcher(ABC):
    @abstractmethod
    def assign(self, order: Order, agents: list[DeliveryAgent], graph: RoadGraph) -> str | None:
        pass

class NearestAvailableDispatcher(BaseDispatcher):
    def assign(self, order: Order, agents: list[DeliveryAgent], graph: RoadGraph) -> str | None:
        restaurant_node = order.restaurant_id
        available = [a for a in agents if self._can_accept(a, order)]
        if not available:
            return None

        def distance_to_restaurant(agent: DeliveryAgent) -> float:
            try:
                path = graph.shortest_path(agent.current_node, restaurant_node, agent.agent_type)
                return graph.path_distance(path)
            except nx.NetworkXNoPath:
                return float('inf')

        nearest = min(available, key=distance_to_restaurant)
        return nearest.id

# Future ML hook
class MLDispatcher(BaseDispatcher):
    def __init__(self, model_path: str):
        self.model = load_model(model_path)

    def assign(self, order: Order, agents: list[DeliveryAgent], graph: RoadGraph) -> str | None:
        features = self._extract_features(order, agents, graph)
        scores = self.model.predict(features)
        return agents[scores.argmax()].id
```

---

## Frontend Structure

```
frontend/
├── src/
│   ├── App.tsx
│   ├── components/
│   │   ├── Map/
│   │   │   ├── MapContainer.tsx      # Leaflet setup
│   │   │   ├── AgentLayer.tsx        # D3 overlay for agents
│   │   │   └── RoadOverlay.tsx       # D3 overlay for road states
│   │   ├── Controls/
│   │   │   ├── PlaybackControls.tsx  # Play/Pause, speed slider
│   │   │   └── SimControls.tsx       # Start/Stop/Reset
│   │   └── Scoreboard/
│   │       ├── ScoreDisplay.tsx
│   │       └── DeliveryFeed.tsx
│   └── hooks/
│       ├── useSimSocket.ts
│       └── useAgentInterpolation.ts
```

### Map Layers (bottom to top)
1. **Tile Layer** - OpenStreetMap base tiles
2. **Road Overlay** - SVG polylines (gray=normal, yellow→red=friction, blue=flooded)
3. **Agent Layer** - SVG icons (blue=bicycle, orange=motorbike, green=car)
4. **Marker Layer** - Restaurant/consumer pins (toggleable)

### Agent Interpolation

```typescript
function useAgentInterpolation(agents: AgentState[]) {
  const [interpolated, setInterpolated] = useState(agents);

  useAnimationFrame(() => {
    setInterpolated(agents.map(a => ({
      ...a,
      lat: lerp(a.prevLat, a.lat, progress),
      lon: lerp(a.prevLon, a.lon, progress),
    })));
  });

  return interpolated;
}
```

---

## Data Export for ML Training

### Delivery Record Schema

```python
@dataclass
class DeliveryRecord:
    order_id: str
    agent_id: str
    agent_type: str

    order_created: float
    order_assigned: float
    pickup_arrived: float
    food_ready: float
    pickup_departed: float
    delivered: float

    promised_eta: float
    actual_duration: float
    delta_minutes: float

    agent_distance_to_restaurant: float
    agent_current_orders: int
    weather_state: str
    flooded_edge_count: int
    avg_road_friction: float
    hour_of_day: int

    score: int
    rating: str
```

### Export Endpoint

```python
@app.get("/export/deliveries")
async def export_deliveries(format: str = "csv") -> Response:
    records = simulation.get_completed_deliveries()

    if format == "csv":
        df = pd.DataFrame([asdict(r) for r in records])
        return Response(
            content=df.to_csv(index=False),
            media_type="text/csv",
            headers={"Content-Disposition": "attachment; filename=deliveries.csv"}
        )
```

---

## Project Structure

```
lagos-delivery-flux/
├── pyproject.toml
├── README.md
│
├── backend/
│   ├── __init__.py
│   ├── main.py
│   ├── config.py
│   │
│   ├── simulation/
│   │   ├── __init__.py
│   │   ├── engine.py
│   │   ├── graph.py
│   │   ├── agents.py
│   │   ├── orders.py
│   │   ├── weather.py
│   │   ├── dispatcher.py
│   │   └── scoring.py
│   │
│   ├── api/
│   │   ├── __init__.py
│   │   ├── routes.py
│   │   ├── websocket.py
│   │   └── schemas.py
│   │
│   └── data/
│       └── graph_cache/
│
├── frontend/
│   ├── package.json
│   ├── src/
│   │   ├── App.tsx
│   │   ├── components/
│   │   ├── hooks/
│   │   └── types/
│   └── public/
│
└── tests/
    ├── test_graph.py
    ├── test_dispatcher.py
    └── test_simulation.py
```

### Dependencies (pyproject.toml)

```toml
[project]
name = "lagos-delivery-flux"
version = "1.0.0"
requires-python = ">=3.10"
dependencies = [
    "simpy>=4.1",
    "osmnx>=1.9",
    "networkx>=3.2",
    "fastapi>=0.109",
    "uvicorn>=0.27",
    "python-socketio>=5.11",
    "pandas>=2.2",
    "pydantic>=2.6",
]
```

---

## Implementation Phases

### Phase 1: Core Simulation (no UI)
- Set up project structure, dependencies
- Build `RoadGraph` with OSMnx (cache locally)
- Implement `DeliveryAgent` movement along edges
- Basic `OrderGenerator` with Poisson process
- `NearestAvailableDispatcher`
- Console output to verify agents moving
- **Milestone:** Run headless simulation, print scores

### Phase 2: API + WebSocket Bridge
- FastAPI app with `/start`, `/stop`, `/status` endpoints
- Socket.IO broadcasting simulation snapshots
- Pydantic schemas for all payloads
- **Milestone:** Connect with Postman/wscat, see JSON updates

### Phase 3: Frontend Visualization
- React app with Leaflet map centered on Yaba
- WebSocket connection, display agent positions
- D3 agent icons with interpolation
- **Milestone:** Watch dots move on map

### Phase 4: Environmental Dynamics
- Weather controller (flood events)
- Rush hour friction modulation
- Road overlay coloring
- Agent rerouting when blocked
- **Milestone:** See flood appear, agents reroute, score drops

### Phase 5: Polish + Export
- Playback controls (play/pause/speed)
- Scoreboard UI with rolling average
- CSV export endpoint
- Delivery feed showing recent results
- **Milestone:** Full V1 feature set complete

---

## Success Criteria

1. **Observability:** Watch a rider get "stuck" in a Surulere flood and see the Consumer Score drop in real-time
2. **Variability:** Running the same simulation twice yields different results due to stochastic variables
3. **Data Export:** Export `.csv` of every delivery (ETA vs Actual) to begin training an ML model
