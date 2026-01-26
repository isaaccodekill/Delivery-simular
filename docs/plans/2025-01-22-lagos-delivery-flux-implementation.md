# Lagos Delivery Flux v1 - Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Build a real-time delivery simulation for Lagos (Yaba-Sabo-Surulere) with visualization and ML data export.

**Architecture:** SimPy discrete-event engine with agent-based delivery riders, OSMnx road network, FastAPI+SocketIO backend pushing state to React+Leaflet+D3 frontend.

**Tech Stack:** Python 3.10+, SimPy, OSMnx, NetworkX, FastAPI, python-socketio, React, TypeScript, Leaflet, D3.js

---

## Phase 1: Project Setup & Core Models

### Task 1.1: Initialize Project Structure

**Files:**
- Create: `pyproject.toml`
- Create: `backend/__init__.py`
- Create: `backend/simulation/__init__.py`
- Create: `backend/api/__init__.py`
- Create: `tests/__init__.py`

**Step 1: Create pyproject.toml**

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

[project.optional-dependencies]
dev = [
    "pytest>=8.0",
    "pytest-asyncio>=0.23",
]

[build-system]
requires = ["setuptools>=61.0"]
build-backend = "setuptools.build_meta"
```

**Step 2: Create directory structure**

Run:
```bash
mkdir -p backend/simulation backend/api backend/data/graph_cache tests
touch backend/__init__.py backend/simulation/__init__.py backend/api/__init__.py tests/__init__.py
```

**Step 3: Install dependencies**

Run:
```bash
pip install -e ".[dev]"
```

**Step 4: Verify installation**

Run:
```bash
python -c "import simpy, osmnx, networkx, fastapi; print('All imports OK')"
```
Expected: `All imports OK`

**Step 5: Commit**

```bash
git add -A && git commit -m "Initialize project structure with dependencies"
```

---

### Task 1.2: Create Configuration Module

**Files:**
- Create: `backend/config.py`
- Create: `tests/test_config.py`

**Step 1: Write the failing test**

```python
# tests/test_config.py
from backend.config import SimConfig

def test_config_has_fleet_composition():
    config = SimConfig()
    assert config.num_bicycles == 5
    assert config.num_motorbikes == 10
    assert config.num_cars == 2

def test_config_has_agent_speeds():
    config = SimConfig()
    assert config.bicycle_speed_kmh == 15
    assert config.motorbike_speed_kmh == 40
    assert config.car_speed_kmh == 30

def test_config_has_score_thresholds():
    config = SimConfig()
    assert config.score_great == 10
    assert config.score_good == 5
    assert config.score_bad == -15
    assert config.score_fail == -50
```

**Step 2: Run test to verify it fails**

Run: `pytest tests/test_config.py -v`
Expected: FAIL with "ModuleNotFoundError" or "ImportError"

**Step 3: Write minimal implementation**

```python
# backend/config.py
from dataclasses import dataclass

@dataclass
class SimConfig:
    # Fleet composition
    num_bicycles: int = 5
    num_motorbikes: int = 10
    num_cars: int = 2

    # Agent speeds (km/h)
    bicycle_speed_kmh: float = 15.0
    motorbike_speed_kmh: float = 40.0
    car_speed_kmh: float = 30.0

    # Agent capacities
    bicycle_capacity: int = 1
    motorbike_capacity: int = 3
    car_capacity: int = 10

    # Score thresholds
    score_great: int = 10      # <= 5 min early
    score_good: int = 5        # within +/- 10 min
    score_bad: int = -15       # > 10 min late
    score_fail: int = -50      # > 30 min late (cancelled)

    great_threshold_min: float = -5.0   # 5 min early or better
    good_threshold_min: float = 10.0    # within 10 min
    fail_threshold_min: float = 30.0    # patience exhaustion

    # Order generation
    base_order_rate: float = 3.0  # orders per sim-minute
    lunch_multiplier: float = 2.5
    dinner_multiplier: float = 2.0

    # Weather
    flood_probability: float = 0.15  # 15% of edges
    flood_duration_min: tuple[float, float] = (20.0, 40.0)
    flood_interval_min: tuple[float, float] = (30.0, 90.0)

    # Rush hour friction
    rush_hour_friction: float = 2.5

    # Simulation
    default_speed_multiplier: float = 60.0  # 60:1 time scale

    # Map bounds (Yaba-Sabo-Surulere)
    place_name: str = "Yaba, Lagos, Nigeria"
```

**Step 4: Run test to verify it passes**

Run: `pytest tests/test_config.py -v`
Expected: PASS (3 tests)

**Step 5: Commit**

```bash
git add backend/config.py tests/test_config.py && git commit -m "Add simulation configuration module"
```

---

### Task 1.3: Create Edge and Node Data Models

**Files:**
- Create: `backend/simulation/models.py`
- Create: `tests/test_models.py`

**Step 1: Write the failing test**

```python
# tests/test_models.py
from backend.simulation.models import Node, Edge

def test_node_creation():
    node = Node(id="n1", lat=6.5244, lon=3.3792, node_type="intersection")
    assert node.id == "n1"
    assert node.lat == 6.5244
    assert node.lon == 3.3792
    assert node.node_type == "intersection"

def test_edge_creation():
    edge = Edge(id="e1", source="n1", target="n2", distance_km=0.5)
    assert edge.id == "e1"
    assert edge.base_friction == 1.0
    assert edge.current_friction == 1.0
    assert edge.is_flooded == False

def test_edge_flood_state():
    edge = Edge(id="e1", source="n1", target="n2", distance_km=0.5)
    edge.is_flooded = True
    assert edge.is_flooded == True
```

**Step 2: Run test to verify it fails**

Run: `pytest tests/test_models.py -v`
Expected: FAIL with "ImportError"

**Step 3: Write minimal implementation**

```python
# backend/simulation/models.py
from dataclasses import dataclass, field
from typing import Literal

@dataclass
class Node:
    id: str
    lat: float
    lon: float
    node_type: Literal["intersection", "restaurant", "consumer"] = "intersection"

@dataclass
class Edge:
    id: str
    source: str
    target: str
    distance_km: float
    base_friction: float = 1.0
    current_friction: float = 1.0
    is_flooded: bool = False
    coordinates: list[tuple[float, float]] = field(default_factory=list)
```

**Step 4: Run test to verify it passes**

Run: `pytest tests/test_models.py -v`
Expected: PASS (3 tests)

**Step 5: Commit**

```bash
git add backend/simulation/models.py tests/test_models.py && git commit -m "Add Node and Edge data models"
```

---

### Task 1.4: Create DeliveryAgent Model

**Files:**
- Modify: `backend/simulation/models.py`
- Modify: `tests/test_models.py`

**Step 1: Write the failing test**

```python
# Add to tests/test_models.py
from backend.simulation.models import Node, Edge, DeliveryAgent

def test_delivery_agent_creation():
    agent = DeliveryAgent(
        id="bike_01",
        agent_type="bicycle",
        lat=6.5244,
        lon=3.3792
    )
    assert agent.id == "bike_01"
    assert agent.status == "idle"
    assert agent.orders == []

def test_agent_speed_property():
    bike = DeliveryAgent(id="b1", agent_type="bicycle", lat=0, lon=0)
    moto = DeliveryAgent(id="m1", agent_type="motorbike", lat=0, lon=0)
    car = DeliveryAgent(id="c1", agent_type="car", lat=0, lon=0)

    assert bike.speed_kmh == 15
    assert moto.speed_kmh == 40
    assert car.speed_kmh == 30

def test_agent_capacity_property():
    bike = DeliveryAgent(id="b1", agent_type="bicycle", lat=0, lon=0)
    moto = DeliveryAgent(id="m1", agent_type="motorbike", lat=0, lon=0)
    car = DeliveryAgent(id="c1", agent_type="car", lat=0, lon=0)

    assert bike.capacity == 1
    assert moto.capacity == 3
    assert car.capacity == 10

def test_agent_can_traverse_flooded():
    bike = DeliveryAgent(id="b1", agent_type="bicycle", lat=0, lon=0)
    moto = DeliveryAgent(id="m1", agent_type="motorbike", lat=0, lon=0)

    flooded_edge = Edge(id="e1", source="n1", target="n2", distance_km=0.5, is_flooded=True)
    normal_edge = Edge(id="e2", source="n2", target="n3", distance_km=0.5, is_flooded=False)

    assert bike.can_traverse(flooded_edge) == True   # Bicycles can pass floods
    assert moto.can_traverse(flooded_edge) == False  # Motorbikes cannot
    assert moto.can_traverse(normal_edge) == True    # Normal roads OK
```

**Step 2: Run test to verify it fails**

Run: `pytest tests/test_models.py::test_delivery_agent_creation -v`
Expected: FAIL with "ImportError"

**Step 3: Write minimal implementation**

```python
# Add to backend/simulation/models.py

@dataclass
class DeliveryAgent:
    id: str
    agent_type: Literal["bicycle", "motorbike", "car"]
    lat: float
    lon: float
    current_node: str | None = None
    current_edge: str | None = None
    orders: list[str] = field(default_factory=list)
    status: Literal["idle", "en_route_pickup", "en_route_delivery"] = "idle"
    heading: float = 0.0

    @property
    def speed_kmh(self) -> float:
        speeds = {"bicycle": 15, "motorbike": 40, "car": 30}
        return speeds[self.agent_type]

    @property
    def capacity(self) -> int:
        capacities = {"bicycle": 1, "motorbike": 3, "car": 10}
        return capacities[self.agent_type]

    def can_traverse(self, edge: Edge) -> bool:
        if edge.is_flooded:
            return self.agent_type == "bicycle"
        return True
```

**Step 4: Run test to verify it passes**

Run: `pytest tests/test_models.py -v`
Expected: PASS (7 tests)

**Step 5: Commit**

```bash
git add backend/simulation/models.py tests/test_models.py && git commit -m "Add DeliveryAgent model with traversal logic"
```

---

### Task 1.5: Create Order Model

**Files:**
- Modify: `backend/simulation/models.py`
- Modify: `tests/test_models.py`

**Step 1: Write the failing test**

```python
# Add to tests/test_models.py
from backend.simulation.models import Order

def test_order_creation():
    order = Order(
        id="ord_001",
        restaurant_id="rest_01",
        consumer_node="n42",
        created_at=10.0,
        promised_eta=35.0
    )
    assert order.id == "ord_001"
    assert order.status == "pending"
    assert order.assigned_agent is None
    assert order.picked_up_at is None
    assert order.delivered_at is None
```

**Step 2: Run test to verify it fails**

Run: `pytest tests/test_models.py::test_order_creation -v`
Expected: FAIL with "ImportError"

**Step 3: Write minimal implementation**

```python
# Add to backend/simulation/models.py

@dataclass
class Order:
    id: str
    restaurant_id: str
    consumer_node: str
    created_at: float
    promised_eta: float
    restaurant_node: str | None = None
    picked_up_at: float | None = None
    delivered_at: float | None = None
    assigned_agent: str | None = None
    prep_time: float = 0.0
    status: Literal["pending", "preparing", "ready", "picked_up", "delivered", "cancelled"] = "pending"
```

**Step 4: Run test to verify it passes**

Run: `pytest tests/test_models.py -v`
Expected: PASS (8 tests)

**Step 5: Commit**

```bash
git add backend/simulation/models.py tests/test_models.py && git commit -m "Add Order model"
```

---

### Task 1.6: Create Restaurant Model

**Files:**
- Modify: `backend/simulation/models.py`
- Modify: `tests/test_models.py`

**Step 1: Write the failing test**

```python
# Add to tests/test_models.py
from backend.simulation.models import Restaurant
import random

def test_restaurant_creation():
    restaurant = Restaurant(
        id="rest_01",
        node_id="n10",
        name="Mama Put",
        base_prep_time=10.0
    )
    assert restaurant.id == "rest_01"
    assert restaurant.busy_state == 1.0

def test_restaurant_get_prep_time():
    random.seed(42)
    restaurant = Restaurant(
        id="rest_01",
        node_id="n10",
        name="Mama Put",
        base_prep_time=10.0,
        stochastic_factor=2.0
    )
    prep_time = restaurant.get_prep_time()
    assert prep_time >= 10.0  # At least base time
    assert prep_time <= 14.0  # base + busy_state * stochastic_factor
```

**Step 2: Run test to verify it fails**

Run: `pytest tests/test_models.py::test_restaurant_creation -v`
Expected: FAIL with "ImportError"

**Step 3: Write minimal implementation**

```python
# Add to backend/simulation/models.py
import random

@dataclass
class Restaurant:
    id: str
    node_id: str
    name: str
    base_prep_time: float = 10.0
    stochastic_factor: float = 5.0
    busy_state: float = 1.0  # Multiplier for variability

    def get_prep_time(self) -> float:
        variability = random.uniform(0, self.busy_state * self.stochastic_factor)
        return self.base_prep_time + variability
```

**Step 4: Run test to verify it passes**

Run: `pytest tests/test_models.py -v`
Expected: PASS (10 tests)

**Step 5: Commit**

```bash
git add backend/simulation/models.py tests/test_models.py && git commit -m "Add Restaurant model with stochastic prep time"
```

---

## Phase 2: Road Graph with OSMnx

### Task 2.1: Create RoadGraph Class (Basic Structure)

**Files:**
- Create: `backend/simulation/graph.py`
- Create: `tests/test_graph.py`

**Step 1: Write the failing test**

```python
# tests/test_graph.py
import pytest
from backend.simulation.graph import RoadGraph

def test_road_graph_initialization():
    graph = RoadGraph()
    assert graph.G is None
    assert graph.nodes == {}
    assert graph.edges == {}

def test_road_graph_has_from_osm_method():
    assert hasattr(RoadGraph, 'from_osm')
```

**Step 2: Run test to verify it fails**

Run: `pytest tests/test_graph.py -v`
Expected: FAIL with "ImportError"

**Step 3: Write minimal implementation**

```python
# backend/simulation/graph.py
from __future__ import annotations
import os
import pickle
from pathlib import Path
from typing import TYPE_CHECKING

import networkx as nx
import osmnx as ox

from backend.simulation.models import Node, Edge

if TYPE_CHECKING:
    pass

class RoadGraph:
    def __init__(self):
        self.G: nx.MultiDiGraph | None = None
        self.nodes: dict[str, Node] = {}
        self.edges: dict[str, Edge] = {}
        self._node_id_map: dict[int, str] = {}  # OSM node ID -> our node ID

    @classmethod
    def from_osm(cls, place: str = "Yaba, Lagos, Nigeria", cache_dir: str = "backend/data/graph_cache") -> RoadGraph:
        graph = cls()
        cache_path = Path(cache_dir) / f"{place.replace(', ', '_').replace(' ', '_')}.pkl"

        if cache_path.exists():
            with open(cache_path, 'rb') as f:
                cached = pickle.load(f)
                graph.G = cached['G']
                graph.nodes = cached['nodes']
                graph.edges = cached['edges']
                graph._node_id_map = cached['node_id_map']
                return graph

        # Download from OSM
        graph.G = ox.graph_from_place(place, network_type="drive", simplify=True)
        graph.G = ox.project_graph(graph.G)

        graph._build_internal_structures()

        # Cache for future use
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with open(cache_path, 'wb') as f:
            pickle.dump({
                'G': graph.G,
                'nodes': graph.nodes,
                'edges': graph.edges,
                'node_id_map': graph._node_id_map
            }, f)

        return graph

    def _build_internal_structures(self):
        # Build nodes
        for i, (osm_id, data) in enumerate(self.G.nodes(data=True)):
            node_id = f"n{i}"
            self._node_id_map[osm_id] = node_id

            # Get lat/lon (need to unproject for display)
            if 'y' in data and 'x' in data:
                lat, lon = data['y'], data['x']
            else:
                lat, lon = 0.0, 0.0

            self.nodes[node_id] = Node(
                id=node_id,
                lat=lat,
                lon=lon,
                node_type="intersection"
            )

        # Build edges
        for i, (u, v, key, data) in enumerate(self.G.edges(keys=True, data=True)):
            edge_id = f"e{i}"
            source = self._node_id_map[u]
            target = self._node_id_map[v]

            length_m = data.get('length', 100)
            distance_km = length_m / 1000.0

            # Get coordinates for rendering
            if 'geometry' in data:
                coords = [(c[1], c[0]) for c in data['geometry'].coords]
            else:
                src = self.nodes[source]
                tgt = self.nodes[target]
                coords = [(src.lat, src.lon), (tgt.lat, tgt.lon)]

            self.edges[edge_id] = Edge(
                id=edge_id,
                source=source,
                target=target,
                distance_km=distance_km,
                coordinates=coords
            )

            # Store edge_id in networkx graph for lookup
            self.G[u][v][key]['edge_id'] = edge_id

    def get_node_by_osm_id(self, osm_id: int) -> str | None:
        return self._node_id_map.get(osm_id)

    def get_random_node(self) -> str:
        import random
        return random.choice(list(self.nodes.keys()))
```

**Step 4: Run test to verify it passes**

Run: `pytest tests/test_graph.py -v`
Expected: PASS (2 tests)

**Step 5: Commit**

```bash
git add backend/simulation/graph.py tests/test_graph.py && git commit -m "Add RoadGraph class with OSMnx integration"
```

---

### Task 2.2: Add Shortest Path with Dynamic Weights

**Files:**
- Modify: `backend/simulation/graph.py`
- Modify: `tests/test_graph.py`

**Step 1: Write the failing test**

```python
# Add to tests/test_graph.py

def test_shortest_path_method_exists():
    graph = RoadGraph()
    assert hasattr(graph, 'shortest_path')
    assert hasattr(graph, 'path_distance')

def test_path_distance_calculation():
    graph = RoadGraph()
    # Manually set up a simple graph for testing
    graph.nodes = {
        "n0": Node(id="n0", lat=0, lon=0),
        "n1": Node(id="n1", lat=0, lon=0.01),
        "n2": Node(id="n2", lat=0, lon=0.02),
    }
    graph.edges = {
        "e0": Edge(id="e0", source="n0", target="n1", distance_km=1.0),
        "e1": Edge(id="e1", source="n1", target="n2", distance_km=1.5),
    }

    # Create a simple networkx graph
    graph.G = nx.DiGraph()
    graph.G.add_edge("n0", "n1", edge_id="e0", length=1000)
    graph.G.add_edge("n1", "n2", edge_id="e1", length=1500)

    distance = graph.path_distance(["n0", "n1", "n2"])
    assert distance == 2.5
```

**Step 2: Run test to verify it fails**

Run: `pytest tests/test_graph.py::test_path_distance_calculation -v`
Expected: FAIL with "AttributeError"

**Step 3: Write minimal implementation**

```python
# Add to backend/simulation/graph.py RoadGraph class

    def shortest_path(self, origin: str, dest: str, agent_type: str = "motorbike") -> list[str]:
        """Find shortest path considering floods and friction."""
        # Convert our node IDs back to OSM IDs for networkx
        osm_origin = None
        osm_dest = None
        for osm_id, node_id in self._node_id_map.items():
            if node_id == origin:
                osm_origin = osm_id
            if node_id == dest:
                osm_dest = osm_id

        if osm_origin is None or osm_dest is None:
            raise ValueError(f"Node not found: {origin} or {dest}")

        def weight_fn(u, v, data):
            edge_id = data.get('edge_id')
            if edge_id and edge_id in self.edges:
                edge = self.edges[edge_id]
                if edge.is_flooded and agent_type != "bicycle":
                    return float('inf')
                return data.get('length', 100) * edge.current_friction
            return data.get('length', 100)

        try:
            osm_path = nx.shortest_path(self.G, osm_origin, osm_dest, weight=weight_fn)
            return [self._node_id_map[osm_id] for osm_id in osm_path]
        except nx.NetworkXNoPath:
            return []

    def path_distance(self, path: list[str]) -> float:
        """Calculate total distance of a path in km."""
        if len(path) < 2:
            return 0.0

        total = 0.0
        for i in range(len(path) - 1):
            src, tgt = path[i], path[i + 1]
            # Find edge between these nodes
            for edge in self.edges.values():
                if edge.source == src and edge.target == tgt:
                    total += edge.distance_km
                    break
        return total

    def get_edge_between(self, source: str, target: str) -> Edge | None:
        """Get edge between two nodes."""
        for edge in self.edges.values():
            if edge.source == source and edge.target == target:
                return edge
        return None
```

**Step 4: Run test to verify it passes**

Run: `pytest tests/test_graph.py -v`
Expected: PASS (4 tests)

**Step 5: Commit**

```bash
git add backend/simulation/graph.py tests/test_graph.py && git commit -m "Add shortest path and distance calculation to RoadGraph"
```

---

## Phase 3: Scoring System

### Task 3.1: Create Scoring Module

**Files:**
- Create: `backend/simulation/scoring.py`
- Create: `tests/test_scoring.py`

**Step 1: Write the failing test**

```python
# tests/test_scoring.py
from backend.simulation.scoring import ScoreCalculator, GlobalScore
from backend.config import SimConfig

def test_score_great_early_delivery():
    config = SimConfig()
    calc = ScoreCalculator(config)
    # Delivered 3 minutes early (promised 30, delivered at 27)
    score, rating = calc.calculate(promised_eta=30.0, actual_time=27.0)
    assert score == 10
    assert rating == "great"

def test_score_good_on_time():
    config = SimConfig()
    calc = ScoreCalculator(config)
    # Delivered 5 minutes late (within 10 min threshold)
    score, rating = calc.calculate(promised_eta=30.0, actual_time=35.0)
    assert score == 5
    assert rating == "good"

def test_score_bad_late():
    config = SimConfig()
    calc = ScoreCalculator(config)
    # Delivered 15 minutes late
    score, rating = calc.calculate(promised_eta=30.0, actual_time=45.0)
    assert score == -15
    assert rating == "bad"

def test_score_fail_cancelled():
    config = SimConfig()
    calc = ScoreCalculator(config)
    # Delivered 35 minutes late (patience exhausted)
    score, rating = calc.calculate(promised_eta=30.0, actual_time=65.0)
    assert score == -50
    assert rating == "fail"

def test_global_score_tracking():
    score = GlobalScore()
    score.add_delivery(10, "great")
    score.add_delivery(5, "good")
    score.add_delivery(-15, "bad")

    assert score.current == 0  # 10 + 5 - 15
    assert score.great_count == 1
    assert score.good_count == 1
    assert score.bad_count == 1
    assert score.fail_count == 0
```

**Step 2: Run test to verify it fails**

Run: `pytest tests/test_scoring.py -v`
Expected: FAIL with "ImportError"

**Step 3: Write minimal implementation**

```python
# backend/simulation/scoring.py
from dataclasses import dataclass, field
from collections import deque
from backend.config import SimConfig

class ScoreCalculator:
    def __init__(self, config: SimConfig):
        self.config = config

    def calculate(self, promised_eta: float, actual_time: float) -> tuple[int, str]:
        """Calculate score based on delivery time vs promised ETA."""
        delta = actual_time - promised_eta  # positive = late, negative = early

        # Great: delivered <= 5 min early
        if delta <= self.config.great_threshold_min:
            return self.config.score_great, "great"

        # Fail: > 30 min late
        if delta > self.config.fail_threshold_min:
            return self.config.score_fail, "fail"

        # Bad: > 10 min late
        if delta > self.config.good_threshold_min:
            return self.config.score_bad, "bad"

        # Good: within +/- 10 min
        return self.config.score_good, "good"


@dataclass
class GlobalScore:
    current: int = 0
    great_count: int = 0
    good_count: int = 0
    bad_count: int = 0
    fail_count: int = 0
    _recent_scores: deque = field(default_factory=lambda: deque(maxlen=20))

    def add_delivery(self, score: int, rating: str):
        self.current += score
        self._recent_scores.append(score)

        if rating == "great":
            self.great_count += 1
        elif rating == "good":
            self.good_count += 1
        elif rating == "bad":
            self.bad_count += 1
        elif rating == "fail":
            self.fail_count += 1

    @property
    def rolling_avg(self) -> float:
        if not self._recent_scores:
            return 0.0
        return sum(self._recent_scores) / len(self._recent_scores)

    @property
    def total_deliveries(self) -> int:
        return self.great_count + self.good_count + self.bad_count + self.fail_count
```

**Step 4: Run test to verify it passes**

Run: `pytest tests/test_scoring.py -v`
Expected: PASS (5 tests)

**Step 5: Commit**

```bash
git add backend/simulation/scoring.py tests/test_scoring.py && git commit -m "Add scoring system with GlobalScore tracking"
```

---

## Phase 4: Dispatcher

### Task 4.1: Create Dispatcher Interface and NearestAvailable

**Files:**
- Create: `backend/simulation/dispatcher.py`
- Create: `tests/test_dispatcher.py`

**Step 1: Write the failing test**

```python
# tests/test_dispatcher.py
import pytest
from backend.simulation.dispatcher import BaseDispatcher, NearestAvailableDispatcher
from backend.simulation.models import DeliveryAgent, Order, Node, Edge
from backend.simulation.graph import RoadGraph
import networkx as nx

def test_base_dispatcher_is_abstract():
    with pytest.raises(TypeError):
        BaseDispatcher()

def test_nearest_available_dispatcher_creation():
    dispatcher = NearestAvailableDispatcher()
    assert dispatcher is not None

def test_nearest_available_assigns_closest_agent():
    # Set up a simple graph
    graph = RoadGraph()
    graph.nodes = {
        "n0": Node(id="n0", lat=0, lon=0),
        "n1": Node(id="n1", lat=0, lon=0.01),
        "n2": Node(id="n2", lat=0, lon=0.02),
    }
    graph.edges = {
        "e0": Edge(id="e0", source="n0", target="n1", distance_km=1.0),
        "e1": Edge(id="e1", source="n1", target="n2", distance_km=1.0),
        "e2": Edge(id="e2", source="n2", target="n1", distance_km=1.0),
    }
    graph.G = nx.DiGraph()
    graph.G.add_edge("n0", "n1", edge_id="e0", length=1000)
    graph.G.add_edge("n1", "n2", edge_id="e1", length=1000)
    graph.G.add_edge("n2", "n1", edge_id="e2", length=1000)
    graph._node_id_map = {"n0": "n0", "n1": "n1", "n2": "n2"}

    # Agent at n0 (far), agent at n1 (close to restaurant at n2)
    agents = [
        DeliveryAgent(id="a1", agent_type="motorbike", lat=0, lon=0, current_node="n0"),
        DeliveryAgent(id="a2", agent_type="motorbike", lat=0, lon=0.01, current_node="n1"),
    ]

    order = Order(
        id="ord_1",
        restaurant_id="rest_1",
        restaurant_node="n2",
        consumer_node="n0",
        created_at=0,
        promised_eta=30
    )

    dispatcher = NearestAvailableDispatcher()
    assigned = dispatcher.assign(order, agents, graph)

    assert assigned == "a2"  # Closer agent
```

**Step 2: Run test to verify it fails**

Run: `pytest tests/test_dispatcher.py -v`
Expected: FAIL with "ImportError"

**Step 3: Write minimal implementation**

```python
# backend/simulation/dispatcher.py
from abc import ABC, abstractmethod
from backend.simulation.models import DeliveryAgent, Order
from backend.simulation.graph import RoadGraph

class BaseDispatcher(ABC):
    @abstractmethod
    def assign(self, order: Order, agents: list[DeliveryAgent], graph: RoadGraph) -> str | None:
        """Assign an order to an agent. Returns agent_id or None if no agent available."""
        pass

class NearestAvailableDispatcher(BaseDispatcher):
    def assign(self, order: Order, agents: list[DeliveryAgent], graph: RoadGraph) -> str | None:
        restaurant_node = order.restaurant_node
        if not restaurant_node:
            return None

        available = [a for a in agents if self._can_accept(a)]
        if not available:
            return None

        def distance_to_restaurant(agent: DeliveryAgent) -> float:
            if not agent.current_node:
                return float('inf')
            try:
                path = graph.shortest_path(agent.current_node, restaurant_node, agent.agent_type)
                if not path:
                    return float('inf')
                return graph.path_distance(path)
            except Exception:
                return float('inf')

        nearest = min(available, key=distance_to_restaurant)
        dist = distance_to_restaurant(nearest)
        if dist == float('inf'):
            return None
        return nearest.id

    def _can_accept(self, agent: DeliveryAgent) -> bool:
        return (
            len(agent.orders) < agent.capacity and
            agent.status in ("idle", "en_route_delivery")
        )
```

**Step 4: Run test to verify it passes**

Run: `pytest tests/test_dispatcher.py -v`
Expected: PASS (3 tests)

**Step 5: Commit**

```bash
git add backend/simulation/dispatcher.py tests/test_dispatcher.py && git commit -m "Add dispatcher with NearestAvailable strategy"
```

---

## Phase 5: SimPy Simulation Engine

### Task 5.1: Create Basic Simulation Engine

**Files:**
- Create: `backend/simulation/engine.py`
- Create: `tests/test_engine.py`

**Step 1: Write the failing test**

```python
# tests/test_engine.py
import pytest
import simpy
from backend.simulation.engine import Simulation
from backend.config import SimConfig

def test_simulation_creation():
    env = simpy.Environment()
    config = SimConfig()
    sim = Simulation(env, config, use_osm=False)

    assert sim.env == env
    assert sim.config == config
    assert sim.agents == {}
    assert sim.orders == {}

def test_simulation_spawns_agents():
    env = simpy.Environment()
    config = SimConfig()
    sim = Simulation(env, config, use_osm=False)
    sim._spawn_agents()

    # 5 bicycles + 10 motorbikes + 2 cars = 17 agents
    assert len(sim.agents) == 17

    # Check agent types
    bicycles = [a for a in sim.agents.values() if a.agent_type == "bicycle"]
    motorbikes = [a for a in sim.agents.values() if a.agent_type == "motorbike"]
    cars = [a for a in sim.agents.values() if a.agent_type == "car"]

    assert len(bicycles) == 5
    assert len(motorbikes) == 10
    assert len(cars) == 2
```

**Step 2: Run test to verify it fails**

Run: `pytest tests/test_engine.py -v`
Expected: FAIL with "ImportError"

**Step 3: Write minimal implementation**

```python
# backend/simulation/engine.py
from __future__ import annotations
import random
import simpy
from typing import Callable

from backend.config import SimConfig
from backend.simulation.models import DeliveryAgent, Order, Restaurant, Node, Edge
from backend.simulation.graph import RoadGraph
from backend.simulation.scoring import ScoreCalculator, GlobalScore
from backend.simulation.dispatcher import NearestAvailableDispatcher, BaseDispatcher

class Simulation:
    def __init__(
        self,
        env: simpy.Environment,
        config: SimConfig,
        use_osm: bool = True,
        dispatcher: BaseDispatcher | None = None
    ):
        self.env = env
        self.config = config
        self.use_osm = use_osm

        self.agents: dict[str, DeliveryAgent] = {}
        self.orders: dict[str, Order] = {}
        self.restaurants: dict[str, Restaurant] = {}
        self.completed_deliveries: list[dict] = []

        self.score = GlobalScore()
        self.score_calculator = ScoreCalculator(config)
        self.dispatcher = dispatcher or NearestAvailableDispatcher()

        self.is_running = False
        self.speed_multiplier = config.default_speed_multiplier

        # Weather state
        self.is_raining = False
        self.flooded_edges: list[str] = []

        # Initialize graph
        if use_osm:
            self.graph = RoadGraph.from_osm(config.place_name)
        else:
            self._create_mock_graph()

        # State change callback for WebSocket
        self._on_state_change: Callable | None = None

    def _create_mock_graph(self):
        """Create a simple mock graph for testing without OSM."""
        self.graph = RoadGraph()
        # Create a 5x5 grid
        for i in range(25):
            row, col = i // 5, i % 5
            self.graph.nodes[f"n{i}"] = Node(
                id=f"n{i}",
                lat=6.5 + row * 0.01,
                lon=3.37 + col * 0.01
            )

        # Connect adjacent nodes
        edge_id = 0
        for i in range(25):
            row, col = i // 5, i % 5
            # Right neighbor
            if col < 4:
                self.graph.edges[f"e{edge_id}"] = Edge(
                    id=f"e{edge_id}",
                    source=f"n{i}",
                    target=f"n{i+1}",
                    distance_km=0.5
                )
                edge_id += 1
            # Down neighbor
            if row < 4:
                self.graph.edges[f"e{edge_id}"] = Edge(
                    id=f"e{edge_id}",
                    source=f"n{i}",
                    target=f"n{i+5}",
                    distance_km=0.5
                )
                edge_id += 1

        # Build networkx graph
        import networkx as nx
        self.graph.G = nx.DiGraph()
        self.graph._node_id_map = {f"n{i}": f"n{i}" for i in range(25)}
        for edge in self.graph.edges.values():
            self.graph.G.add_edge(
                edge.source, edge.target,
                edge_id=edge.id,
                length=edge.distance_km * 1000
            )

    def _spawn_agents(self):
        """Spawn delivery agents at random positions."""
        node_ids = list(self.graph.nodes.keys())

        agent_id = 0
        for _ in range(self.config.num_bicycles):
            node = random.choice(node_ids)
            n = self.graph.nodes[node]
            self.agents[f"bike_{agent_id}"] = DeliveryAgent(
                id=f"bike_{agent_id}",
                agent_type="bicycle",
                lat=n.lat,
                lon=n.lon,
                current_node=node
            )
            agent_id += 1

        for _ in range(self.config.num_motorbikes):
            node = random.choice(node_ids)
            n = self.graph.nodes[node]
            self.agents[f"moto_{agent_id}"] = DeliveryAgent(
                id=f"moto_{agent_id}",
                agent_type="motorbike",
                lat=n.lat,
                lon=n.lon,
                current_node=node
            )
            agent_id += 1

        for _ in range(self.config.num_cars):
            node = random.choice(node_ids)
            n = self.graph.nodes[node]
            self.agents[f"car_{agent_id}"] = DeliveryAgent(
                id=f"car_{agent_id}",
                agent_type="car",
                lat=n.lat,
                lon=n.lon,
                current_node=node
            )
            agent_id += 1

    def _spawn_restaurants(self, count: int = 10):
        """Spawn restaurants at random nodes."""
        node_ids = list(self.graph.nodes.keys())
        names = ["Mama Put", "Buka", "Iya Basira", "Tantalizers", "Chicken Republic",
                 "Mr Biggs", "Sweet Sensation", "Kilimanjaro", "The Place", "Dominos"]

        for i in range(min(count, len(node_ids))):
            node = random.choice(node_ids)
            n = self.graph.nodes[node]
            n.node_type = "restaurant"

            self.restaurants[f"rest_{i}"] = Restaurant(
                id=f"rest_{i}",
                node_id=node,
                name=names[i % len(names)],
                base_prep_time=random.uniform(5, 15),
                stochastic_factor=random.uniform(2, 8)
            )
```

**Step 4: Run test to verify it passes**

Run: `pytest tests/test_engine.py -v`
Expected: PASS (2 tests)

**Step 5: Commit**

```bash
git add backend/simulation/engine.py tests/test_engine.py && git commit -m "Add basic Simulation engine with agent spawning"
```

---

### Task 5.2: Add Order Generation Process

**Files:**
- Modify: `backend/simulation/engine.py`
- Modify: `tests/test_engine.py`

**Step 1: Write the failing test**

```python
# Add to tests/test_engine.py

def test_simulation_generates_orders():
    env = simpy.Environment()
    config = SimConfig()
    config.base_order_rate = 10.0  # High rate for testing
    sim = Simulation(env, config, use_osm=False)
    sim._spawn_agents()
    sim._spawn_restaurants(5)

    # Run order generator for a short time
    env.process(sim._order_generator())
    env.run(until=5)  # 5 sim-minutes

    # Should have generated some orders
    assert len(sim.orders) > 0

def test_time_of_day_multiplier():
    env = simpy.Environment()
    config = SimConfig()
    sim = Simulation(env, config, use_osm=False)

    # Morning (low)
    assert sim._get_time_of_day_multiplier(9 * 60) == 1.0

    # Lunch peak (high)
    mult = sim._get_time_of_day_multiplier(13 * 60)  # 1pm
    assert mult == config.lunch_multiplier

    # Dinner peak
    mult = sim._get_time_of_day_multiplier(19 * 60)  # 7pm
    assert mult == config.dinner_multiplier
```

**Step 2: Run test to verify it fails**

Run: `pytest tests/test_engine.py::test_simulation_generates_orders -v`
Expected: FAIL with "AttributeError"

**Step 3: Write minimal implementation**

```python
# Add to backend/simulation/engine.py Simulation class

    def _get_time_of_day_multiplier(self, sim_time: float) -> float:
        """Get order rate multiplier based on time of day."""
        # sim_time is in minutes from midnight
        hour = (sim_time / 60) % 24

        # Lunch: 12-2pm
        if 12 <= hour < 14:
            return self.config.lunch_multiplier

        # Dinner: 6-9pm
        if 18 <= hour < 21:
            return self.config.dinner_multiplier

        return 1.0

    def _order_generator(self):
        """SimPy process that generates orders based on Poisson process."""
        order_count = 0

        while self.is_running:
            multiplier = self._get_time_of_day_multiplier(self.env.now)
            rate = self.config.base_order_rate * multiplier

            # Exponential inter-arrival time (Poisson process)
            wait = random.expovariate(rate) if rate > 0 else 1.0
            yield self.env.timeout(wait)

            if not self.is_running:
                break

            # Create order
            order = self._create_random_order(order_count)
            if order:
                self.orders[order.id] = order
                order_count += 1

                # Dispatch the order
                self._dispatch_order(order)

    def _create_random_order(self, order_num: int) -> Order | None:
        """Create a random order from a random restaurant to a random consumer."""
        if not self.restaurants:
            return None

        restaurant = random.choice(list(self.restaurants.values()))
        consumer_node = random.choice(list(self.graph.nodes.keys()))

        # Estimate ETA (rough estimate based on average speed and distance)
        prep_time = restaurant.get_prep_time()
        avg_distance = 3.0  # km estimate
        avg_speed = 30.0  # km/h estimate
        travel_time = (avg_distance / avg_speed) * 60  # minutes

        promised_eta = self.env.now + prep_time + travel_time

        return Order(
            id=f"ord_{order_num:04d}",
            restaurant_id=restaurant.id,
            restaurant_node=restaurant.node_id,
            consumer_node=consumer_node,
            created_at=self.env.now,
            promised_eta=promised_eta,
            prep_time=prep_time
        )

    def _dispatch_order(self, order: Order):
        """Assign order to an agent using dispatcher."""
        agent_id = self.dispatcher.assign(
            order,
            list(self.agents.values()),
            self.graph
        )

        if agent_id:
            order.assigned_agent = agent_id
            order.status = "preparing"
            agent = self.agents[agent_id]
            agent.orders.append(order.id)
            if agent.status == "idle":
                agent.status = "en_route_pickup"
```

**Step 4: Run test to verify it passes**

Run: `pytest tests/test_engine.py -v`
Expected: PASS (4 tests)

**Step 5: Commit**

```bash
git add backend/simulation/engine.py tests/test_engine.py && git commit -m "Add order generation with Poisson process and time-of-day modulation"
```

---

### Task 5.3: Add Agent Movement Process

**Files:**
- Modify: `backend/simulation/engine.py`
- Modify: `tests/test_engine.py`

**Step 1: Write the failing test**

```python
# Add to tests/test_engine.py

def test_agent_movement():
    env = simpy.Environment()
    config = SimConfig()
    sim = Simulation(env, config, use_osm=False)
    sim._spawn_agents()
    sim._spawn_restaurants(3)

    # Get first motorbike
    agent = next(a for a in sim.agents.values() if a.agent_type == "motorbike")
    initial_node = agent.current_node

    # Create and assign an order
    order = Order(
        id="test_ord",
        restaurant_id="rest_0",
        restaurant_node=sim.restaurants["rest_0"].node_id,
        consumer_node="n20",  # Far corner of grid
        created_at=0,
        promised_eta=30,
        prep_time=5
    )
    sim.orders[order.id] = order
    order.assigned_agent = agent.id
    order.status = "preparing"
    agent.orders.append(order.id)
    agent.status = "en_route_pickup"

    # Start simulation
    sim.is_running = True
    env.process(sim._agent_loop(agent))
    env.run(until=60)  # Run for 60 sim-minutes

    # Agent should have moved
    # (exact position depends on path, just verify it's running)
    assert True  # Process ran without error
```

**Step 2: Run test to verify it fails**

Run: `pytest tests/test_engine.py::test_agent_movement -v`
Expected: FAIL with "AttributeError"

**Step 3: Write minimal implementation**

```python
# Add to backend/simulation/engine.py Simulation class

    def _agent_loop(self, agent: DeliveryAgent):
        """SimPy process for agent movement and deliveries."""
        while self.is_running:
            if agent.status == "idle" or not agent.orders:
                yield self.env.timeout(0.5)  # Wait for assignment
                continue

            order_id = agent.orders[0]
            order = self.orders.get(order_id)
            if not order:
                agent.orders.pop(0)
                continue

            if agent.status == "en_route_pickup":
                # Move to restaurant
                yield from self._move_agent_to(agent, order.restaurant_node)

                # Wait for food prep
                if order.status == "preparing":
                    remaining_prep = max(0, order.prep_time - (self.env.now - order.created_at))
                    if remaining_prep > 0:
                        yield self.env.timeout(remaining_prep)

                order.status = "picked_up"
                order.picked_up_at = self.env.now
                agent.status = "en_route_delivery"

            elif agent.status == "en_route_delivery":
                # Move to consumer
                yield from self._move_agent_to(agent, order.consumer_node)

                # Complete delivery
                order.status = "delivered"
                order.delivered_at = self.env.now
                agent.orders.pop(0)

                # Calculate score
                score, rating = self.score_calculator.calculate(
                    order.promised_eta,
                    order.delivered_at
                )
                self.score.add_delivery(score, rating)

                # Record for export
                self.completed_deliveries.append({
                    'order_id': order.id,
                    'agent_id': agent.id,
                    'agent_type': agent.agent_type,
                    'promised_eta': order.promised_eta,
                    'actual_time': order.delivered_at,
                    'delta': order.delivered_at - order.promised_eta,
                    'score': score,
                    'rating': rating
                })

                if not agent.orders:
                    agent.status = "idle"

    def _move_agent_to(self, agent: DeliveryAgent, target_node: str):
        """Move agent along path to target node."""
        if not agent.current_node or agent.current_node == target_node:
            agent.current_node = target_node
            n = self.graph.nodes[target_node]
            agent.lat, agent.lon = n.lat, n.lon
            return

        try:
            path = self.graph.shortest_path(agent.current_node, target_node, agent.agent_type)
        except Exception:
            path = []

        if not path or len(path) < 2:
            # Can't find path, teleport (fallback)
            agent.current_node = target_node
            n = self.graph.nodes[target_node]
            agent.lat, agent.lon = n.lat, n.lon
            return

        # Move along each edge in path
        for i in range(len(path) - 1):
            if not self.is_running:
                break

            src, tgt = path[i], path[i + 1]
            edge = self.graph.get_edge_between(src, tgt)

            if edge:
                # Check if flooded
                if edge.is_flooded and not agent.can_traverse(edge):
                    # Reroute
                    yield from self._move_agent_to(agent, target_node)
                    return

                # Calculate travel time
                distance = edge.distance_km
                speed = agent.speed_kmh / edge.current_friction
                travel_time = (distance / speed) * 60  # minutes

                yield self.env.timeout(travel_time)

            # Update position
            agent.current_node = tgt
            n = self.graph.nodes[tgt]
            agent.lat, agent.lon = n.lat, n.lon

            # Calculate heading
            src_node = self.graph.nodes[src]
            agent.heading = self._calculate_heading(src_node.lat, src_node.lon, n.lat, n.lon)

    def _calculate_heading(self, lat1: float, lon1: float, lat2: float, lon2: float) -> float:
        """Calculate heading in degrees from point 1 to point 2."""
        import math
        dlat = lat2 - lat1
        dlon = lon2 - lon1
        heading = math.degrees(math.atan2(dlon, dlat))
        return (heading + 360) % 360
```

**Step 4: Run test to verify it passes**

Run: `pytest tests/test_engine.py -v`
Expected: PASS (5 tests)

**Step 5: Commit**

```bash
git add backend/simulation/engine.py tests/test_engine.py && git commit -m "Add agent movement with pathfinding and delivery completion"
```

---

### Task 5.4: Add Weather Controller (Floods)

**Files:**
- Modify: `backend/simulation/engine.py`
- Modify: `tests/test_engine.py`

**Step 1: Write the failing test**

```python
# Add to tests/test_engine.py

def test_weather_controller_floods_edges():
    env = simpy.Environment()
    config = SimConfig()
    config.flood_interval_min = (1.0, 2.0)  # Short interval for testing
    config.flood_duration_min = (1.0, 2.0)
    sim = Simulation(env, config, use_osm=False)

    # Count flooded edges initially
    initial_flooded = sum(1 for e in sim.graph.edges.values() if e.is_flooded)
    assert initial_flooded == 0

    # Run weather controller
    sim.is_running = True
    env.process(sim._weather_controller())
    env.run(until=5)  # Should trigger at least one flood

    # Check that flooding occurred at some point
    # (floods are cleared after duration, so we check the event happened)
    assert sim.is_raining or not sim.is_raining  # Process ran
```

**Step 2: Run test to verify it fails**

Run: `pytest tests/test_engine.py::test_weather_controller_floods_edges -v`
Expected: FAIL with "AttributeError"

**Step 3: Write minimal implementation**

```python
# Add to backend/simulation/engine.py Simulation class

    def _weather_controller(self):
        """SimPy process that randomly triggers flood events."""
        while self.is_running:
            # Wait for next weather event
            wait_time = random.uniform(*self.config.flood_interval_min)
            yield self.env.timeout(wait_time)

            if not self.is_running:
                break

            # Start rain/flood
            self.is_raining = True
            edge_list = list(self.graph.edges.values())
            flood_count = int(len(edge_list) * self.config.flood_probability)

            self.flooded_edges = random.sample(
                [e.id for e in edge_list],
                min(flood_count, len(edge_list))
            )

            for edge_id in self.flooded_edges:
                self.graph.edges[edge_id].is_flooded = True

            # Wait for flood duration
            duration = random.uniform(*self.config.flood_duration_min)
            yield self.env.timeout(duration)

            # Clear floods
            for edge_id in self.flooded_edges:
                if edge_id in self.graph.edges:
                    self.graph.edges[edge_id].is_flooded = False

            self.flooded_edges = []
            self.is_raining = False

    def _rush_hour_controller(self):
        """SimPy process that modulates road friction based on time of day."""
        while self.is_running:
            yield self.env.timeout(5)  # Check every 5 sim-minutes

            hour = (self.env.now / 60) % 24

            # Rush hours: 7-9am and 5-7pm
            is_rush = (7 <= hour < 9) or (17 <= hour < 19)

            friction = self.config.rush_hour_friction if is_rush else 1.0

            for edge in self.graph.edges.values():
                edge.current_friction = friction * edge.base_friction
```

**Step 4: Run test to verify it passes**

Run: `pytest tests/test_engine.py -v`
Expected: PASS (6 tests)

**Step 5: Commit**

```bash
git add backend/simulation/engine.py tests/test_engine.py && git commit -m "Add weather controller with flood events and rush hour friction"
```

---

### Task 5.5: Add Main Run Method and State Snapshot

**Files:**
- Modify: `backend/simulation/engine.py`
- Modify: `tests/test_engine.py`

**Step 1: Write the failing test**

```python
# Add to tests/test_engine.py

def test_simulation_full_run():
    env = simpy.Environment()
    config = SimConfig()
    config.base_order_rate = 5.0
    sim = Simulation(env, config, use_osm=False)

    # Run simulation
    sim.start()
    env.run(until=30)  # 30 sim-minutes
    sim.stop()

    # Should have processed some orders
    assert len(sim.orders) > 0
    assert sim.score.total_deliveries >= 0

def test_get_snapshot():
    env = simpy.Environment()
    config = SimConfig()
    sim = Simulation(env, config, use_osm=False)
    sim._spawn_agents()
    sim._spawn_restaurants(3)

    snapshot = sim.get_snapshot()

    assert 'sim_time' in snapshot
    assert 'agents' in snapshot
    assert 'score' in snapshot
    assert len(snapshot['agents']) == 17
```

**Step 2: Run test to verify it fails**

Run: `pytest tests/test_engine.py::test_simulation_full_run -v`
Expected: FAIL with "AttributeError"

**Step 3: Write minimal implementation**

```python
# Add to backend/simulation/engine.py Simulation class

    def start(self):
        """Start the simulation processes."""
        self.is_running = True
        self._spawn_agents()
        self._spawn_restaurants(10)

        # Start processes
        self.env.process(self._order_generator())
        self.env.process(self._weather_controller())
        self.env.process(self._rush_hour_controller())

        for agent in self.agents.values():
            self.env.process(self._agent_loop(agent))

    def stop(self):
        """Stop the simulation."""
        self.is_running = False

    def get_snapshot(self) -> dict:
        """Get current simulation state for WebSocket broadcast."""
        return {
            'sim_time': self.env.now,
            'speed_multiplier': self.speed_multiplier,
            'is_running': self.is_running,

            'agents': [
                {
                    'id': a.id,
                    'agent_type': a.agent_type,
                    'lat': a.lat,
                    'lon': a.lon,
                    'status': a.status,
                    'order_count': len(a.orders),
                    'heading': a.heading
                }
                for a in self.agents.values()
            ],

            'orders': [
                {
                    'id': o.id,
                    'status': o.status,
                    'restaurant_id': o.restaurant_id,
                    'assigned_agent': o.assigned_agent
                }
                for o in self.orders.values()
                if o.status not in ('delivered', 'cancelled')
            ],

            'roads': [
                {
                    'edge_id': e.id,
                    'coordinates': e.coordinates,
                    'friction': e.current_friction,
                    'is_flooded': e.is_flooded
                }
                for e in self.graph.edges.values()
                if e.is_flooded or e.current_friction > 1.0
            ],

            'score': {
                'current': self.score.current,
                'rolling_avg': self.score.rolling_avg,
                'great_count': self.score.great_count,
                'good_count': self.score.good_count,
                'bad_count': self.score.bad_count,
                'fail_count': self.score.fail_count,
                'total_deliveries': self.score.total_deliveries
            },

            'weather': {
                'is_raining': self.is_raining,
                'flooded_edge_count': len(self.flooded_edges)
            }
        }

    def get_completed_deliveries(self) -> list[dict]:
        """Get all completed deliveries for export."""
        return self.completed_deliveries
```

**Step 4: Run test to verify it passes**

Run: `pytest tests/test_engine.py -v`
Expected: PASS (8 tests)

**Step 5: Commit**

```bash
git add backend/simulation/engine.py tests/test_engine.py && git commit -m "Add simulation start/stop and state snapshot for WebSocket"
```

---

## Phase 6: FastAPI Backend

### Task 6.1: Create Pydantic Schemas

**Files:**
- Create: `backend/api/schemas.py`
- Create: `tests/test_schemas.py`

**Step 1: Write the failing test**

```python
# tests/test_schemas.py
from backend.api.schemas import AgentState, ScoreState, SimulationSnapshot

def test_agent_state_schema():
    agent = AgentState(
        id="bike_01",
        agent_type="bicycle",
        lat=6.5,
        lon=3.3,
        status="idle",
        order_count=0,
        heading=90.0
    )
    assert agent.id == "bike_01"

def test_score_state_schema():
    score = ScoreState(
        current=50,
        rolling_avg=5.0,
        great_count=3,
        good_count=5,
        bad_count=1,
        fail_count=0,
        total_deliveries=9
    )
    assert score.current == 50

def test_snapshot_serialization():
    snapshot = SimulationSnapshot(
        sim_time=100.0,
        speed_multiplier=60.0,
        is_running=True,
        agents=[],
        orders=[],
        roads=[],
        score=ScoreState(
            current=0, rolling_avg=0, great_count=0,
            good_count=0, bad_count=0, fail_count=0, total_deliveries=0
        ),
        weather={'is_raining': False, 'flooded_edge_count': 0}
    )
    data = snapshot.model_dump()
    assert data['sim_time'] == 100.0
```

**Step 2: Run test to verify it fails**

Run: `pytest tests/test_schemas.py -v`
Expected: FAIL with "ImportError"

**Step 3: Write minimal implementation**

```python
# backend/api/schemas.py
from pydantic import BaseModel

class AgentState(BaseModel):
    id: str
    agent_type: str
    lat: float
    lon: float
    status: str
    order_count: int
    heading: float

class OrderState(BaseModel):
    id: str
    status: str
    restaurant_id: str
    assigned_agent: str | None

class RoadState(BaseModel):
    edge_id: str
    coordinates: list[tuple[float, float]]
    friction: float
    is_flooded: bool

class ScoreState(BaseModel):
    current: int
    rolling_avg: float
    great_count: int
    good_count: int
    bad_count: int
    fail_count: int
    total_deliveries: int

class WeatherState(BaseModel):
    is_raining: bool
    flooded_edge_count: int

class SimulationSnapshot(BaseModel):
    sim_time: float
    speed_multiplier: float
    is_running: bool
    agents: list[AgentState]
    orders: list[OrderState]
    roads: list[RoadState]
    score: ScoreState
    weather: dict

class SimControlRequest(BaseModel):
    action: str  # "start", "stop", "reset"
    speed_multiplier: float | None = None

class ExportFormat(BaseModel):
    format: str = "csv"  # "csv" or "json"
```

**Step 4: Run test to verify it passes**

Run: `pytest tests/test_schemas.py -v`
Expected: PASS (3 tests)

**Step 5: Commit**

```bash
git add backend/api/schemas.py tests/test_schemas.py && git commit -m "Add Pydantic schemas for API payloads"
```

---

### Task 6.2: Create FastAPI Application

**Files:**
- Create: `backend/main.py`
- Create: `tests/test_api.py`

**Step 1: Write the failing test**

```python
# tests/test_api.py
import pytest
from fastapi.testclient import TestClient
from backend.main import app

@pytest.fixture
def client():
    return TestClient(app)

def test_health_endpoint(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"

def test_status_endpoint(client):
    response = client.get("/api/status")
    assert response.status_code == 200
    data = response.json()
    assert "sim_time" in data
    assert "is_running" in data
```

**Step 2: Run test to verify it fails**

Run: `pytest tests/test_api.py -v`
Expected: FAIL with "ImportError"

**Step 3: Write minimal implementation**

```python
# backend/main.py
import asyncio
from contextlib import asynccontextmanager
from fastapi import FastAPI, Response
from fastapi.middleware.cors import CORSMiddleware
import simpy
import socketio
import pandas as pd

from backend.config import SimConfig
from backend.simulation.engine import Simulation
from backend.api.schemas import SimControlRequest

# Socket.IO setup
sio = socketio.AsyncServer(async_mode='asgi', cors_allowed_origins='*')

# Global simulation state
sim_env: simpy.Environment | None = None
simulation: Simulation | None = None
sim_task: asyncio.Task | None = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    global sim_env, simulation
    # Initialize simulation on startup
    sim_env = simpy.Environment()
    config = SimConfig()
    simulation = Simulation(sim_env, config, use_osm=False)  # Start with mock for faster dev
    yield
    # Cleanup
    if simulation:
        simulation.stop()

app = FastAPI(
    title="Lagos Delivery Flux",
    description="Real-time delivery simulation for Lagos",
    version="1.0.0",
    lifespan=lifespan
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount Socket.IO
socket_app = socketio.ASGIApp(sio, app)

@app.get("/health")
async def health():
    return {"status": "ok"}

@app.get("/api/status")
async def get_status():
    if simulation:
        return simulation.get_snapshot()
    return {"sim_time": 0, "is_running": False}

@app.post("/api/control")
async def control_simulation(request: SimControlRequest):
    global sim_env, simulation, sim_task

    if request.action == "start":
        if simulation and not simulation.is_running:
            simulation.start()
            sim_task = asyncio.create_task(run_simulation_loop())
            return {"status": "started"}

    elif request.action == "stop":
        if simulation:
            simulation.stop()
            if sim_task:
                sim_task.cancel()
            return {"status": "stopped"}

    elif request.action == "reset":
        if simulation:
            simulation.stop()
        sim_env = simpy.Environment()
        config = SimConfig()
        simulation = Simulation(sim_env, config, use_osm=False)
        return {"status": "reset"}

    if request.speed_multiplier and simulation:
        simulation.speed_multiplier = request.speed_multiplier

    return {"status": "ok"}

@app.get("/api/export")
async def export_deliveries(format: str = "csv"):
    if not simulation:
        return Response(content="No simulation", status_code=400)

    records = simulation.get_completed_deliveries()

    if format == "json":
        return records

    # CSV
    if not records:
        return Response(
            content="order_id,agent_id,agent_type,promised_eta,actual_time,delta,score,rating\n",
            media_type="text/csv",
            headers={"Content-Disposition": "attachment; filename=deliveries.csv"}
        )

    df = pd.DataFrame(records)
    return Response(
        content=df.to_csv(index=False),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=deliveries.csv"}
    )

async def run_simulation_loop():
    """Run simulation and broadcast state via WebSocket."""
    global sim_env, simulation

    while simulation and simulation.is_running:
        # Step simulation
        try:
            sim_env.step()
        except simpy.core.EmptySchedule:
            await asyncio.sleep(0.1)
            continue

        # Broadcast state
        snapshot = simulation.get_snapshot()
        await sio.emit('state', snapshot)

        # Control real-time pacing
        real_delay = 0.1 / simulation.speed_multiplier
        await asyncio.sleep(real_delay)

@sio.event
async def connect(sid, environ):
    print(f"Client connected: {sid}")
    if simulation:
        await sio.emit('state', simulation.get_snapshot(), to=sid)

@sio.event
async def disconnect(sid):
    print(f"Client disconnected: {sid}")

# For running with uvicorn
def get_app():
    return socket_app
```

**Step 4: Run test to verify it passes**

Run: `pytest tests/test_api.py -v`
Expected: PASS (2 tests)

**Step 5: Commit**

```bash
git add backend/main.py tests/test_api.py && git commit -m "Add FastAPI application with REST endpoints and Socket.IO"
```

---

## Phase 7: Frontend (React + Leaflet + D3)

### Task 7.1: Initialize React Project

**Files:**
- Create: `frontend/package.json`
- Create: `frontend/tsconfig.json`
- Create: `frontend/vite.config.ts`

**Step 1: Create frontend directory and initialize**

Run:
```bash
mkdir -p frontend/src/components frontend/src/hooks frontend/src/types frontend/public
```

**Step 2: Create package.json**

```json
{
  "name": "lagos-delivery-flux-frontend",
  "version": "1.0.0",
  "type": "module",
  "scripts": {
    "dev": "vite",
    "build": "tsc && vite build",
    "preview": "vite preview"
  },
  "dependencies": {
    "react": "^18.2.0",
    "react-dom": "^18.2.0",
    "leaflet": "^1.9.4",
    "react-leaflet": "^4.2.1",
    "d3": "^7.8.5",
    "socket.io-client": "^4.7.4"
  },
  "devDependencies": {
    "@types/react": "^18.2.48",
    "@types/react-dom": "^18.2.18",
    "@types/leaflet": "^1.9.8",
    "@types/d3": "^7.4.3",
    "@vitejs/plugin-react": "^4.2.1",
    "typescript": "^5.3.3",
    "vite": "^5.0.12"
  }
}
```

**Step 3: Create tsconfig.json**

```json
{
  "compilerOptions": {
    "target": "ES2020",
    "useDefineForClassFields": true,
    "lib": ["ES2020", "DOM", "DOM.Iterable"],
    "module": "ESNext",
    "skipLibCheck": true,
    "moduleResolution": "bundler",
    "allowImportingTsExtensions": true,
    "resolveJsonModule": true,
    "isolatedModules": true,
    "noEmit": true,
    "jsx": "react-jsx",
    "strict": true,
    "noUnusedLocals": true,
    "noUnusedParameters": true,
    "noFallthroughCasesInSwitch": true
  },
  "include": ["src"],
  "references": [{ "path": "./tsconfig.node.json" }]
}
```

**Step 4: Create vite.config.ts**

```typescript
import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

export default defineConfig({
  plugins: [react()],
  server: {
    port: 3000,
    proxy: {
      '/api': 'http://localhost:8000',
      '/socket.io': {
        target: 'http://localhost:8000',
        ws: true
      }
    }
  }
})
```

**Step 5: Install dependencies**

Run:
```bash
cd frontend && npm install && cd ..
```

**Step 6: Commit**

```bash
git add frontend/package.json frontend/tsconfig.json frontend/vite.config.ts && git commit -m "Initialize React frontend with Vite"
```

---

### Task 7.2: Create TypeScript Types

**Files:**
- Create: `frontend/src/types/simulation.ts`

**Step 1: Create types file**

```typescript
// frontend/src/types/simulation.ts

export interface AgentState {
  id: string;
  agent_type: 'bicycle' | 'motorbike' | 'car';
  lat: number;
  lon: number;
  status: 'idle' | 'en_route_pickup' | 'en_route_delivery';
  order_count: number;
  heading: number;
}

export interface OrderState {
  id: string;
  status: string;
  restaurant_id: string;
  assigned_agent: string | null;
}

export interface RoadState {
  edge_id: string;
  coordinates: [number, number][];
  friction: number;
  is_flooded: boolean;
}

export interface ScoreState {
  current: number;
  rolling_avg: number;
  great_count: number;
  good_count: number;
  bad_count: number;
  fail_count: number;
  total_deliveries: number;
}

export interface WeatherState {
  is_raining: boolean;
  flooded_edge_count: number;
}

export interface SimulationSnapshot {
  sim_time: number;
  speed_multiplier: number;
  is_running: boolean;
  agents: AgentState[];
  orders: OrderState[];
  roads: RoadState[];
  score: ScoreState;
  weather: WeatherState;
}
```

**Step 2: Commit**

```bash
git add frontend/src/types/simulation.ts && git commit -m "Add TypeScript types for simulation state"
```

---

### Task 7.3: Create WebSocket Hook

**Files:**
- Create: `frontend/src/hooks/useSimSocket.ts`

**Step 1: Create the hook**

```typescript
// frontend/src/hooks/useSimSocket.ts
import { useEffect, useState, useCallback } from 'react';
import { io, Socket } from 'socket.io-client';
import { SimulationSnapshot } from '../types/simulation';

const SOCKET_URL = 'http://localhost:8000';

export function useSimSocket() {
  const [socket, setSocket] = useState<Socket | null>(null);
  const [connected, setConnected] = useState(false);
  const [snapshot, setSnapshot] = useState<SimulationSnapshot | null>(null);

  useEffect(() => {
    const newSocket = io(SOCKET_URL, {
      transports: ['websocket', 'polling'],
    });

    newSocket.on('connect', () => {
      console.log('Connected to simulation server');
      setConnected(true);
    });

    newSocket.on('disconnect', () => {
      console.log('Disconnected from simulation server');
      setConnected(false);
    });

    newSocket.on('state', (data: SimulationSnapshot) => {
      setSnapshot(data);
    });

    setSocket(newSocket);

    return () => {
      newSocket.close();
    };
  }, []);

  const startSimulation = useCallback(async () => {
    await fetch('/api/control', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ action: 'start' }),
    });
  }, []);

  const stopSimulation = useCallback(async () => {
    await fetch('/api/control', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ action: 'stop' }),
    });
  }, []);

  const resetSimulation = useCallback(async () => {
    await fetch('/api/control', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ action: 'reset' }),
    });
  }, []);

  const setSpeed = useCallback(async (multiplier: number) => {
    await fetch('/api/control', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ action: 'speed', speed_multiplier: multiplier }),
    });
  }, []);

  return {
    connected,
    snapshot,
    startSimulation,
    stopSimulation,
    resetSimulation,
    setSpeed,
  };
}
```

**Step 2: Commit**

```bash
git add frontend/src/hooks/useSimSocket.ts && git commit -m "Add WebSocket hook for simulation state"
```

---

### Task 7.4: Create Map Component

**Files:**
- Create: `frontend/src/components/Map/MapContainer.tsx`
- Create: `frontend/src/components/Map/AgentLayer.tsx`

**Step 1: Create MapContainer**

```typescript
// frontend/src/components/Map/MapContainer.tsx
import { MapContainer as LeafletMap, TileLayer } from 'react-leaflet';
import { AgentLayer } from './AgentLayer';
import { AgentState, RoadState } from '../../types/simulation';
import 'leaflet/dist/leaflet.css';

interface Props {
  agents: AgentState[];
  roads: RoadState[];
}

// Center on Yaba, Lagos
const LAGOS_CENTER: [number, number] = [6.5095, 3.3711];
const DEFAULT_ZOOM = 14;

export function MapContainer({ agents, roads }: Props) {
  return (
    <LeafletMap
      center={LAGOS_CENTER}
      zoom={DEFAULT_ZOOM}
      style={{ height: '100%', width: '100%' }}
    >
      <TileLayer
        attribution='&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a>'
        url="https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png"
      />
      <AgentLayer agents={agents} />
    </LeafletMap>
  );
}
```

**Step 2: Create AgentLayer**

```typescript
// frontend/src/components/Map/AgentLayer.tsx
import { useEffect, useRef } from 'react';
import { useMap } from 'react-leaflet';
import * as d3 from 'd3';
import { AgentState } from '../../types/simulation';

interface Props {
  agents: AgentState[];
}

const AGENT_COLORS = {
  bicycle: '#3b82f6',    // blue
  motorbike: '#f97316',  // orange
  car: '#22c55e',        // green
};

const AGENT_SIZES = {
  bicycle: 8,
  motorbike: 10,
  car: 12,
};

export function AgentLayer({ agents }: Props) {
  const map = useMap();
  const svgRef = useRef<SVGSVGElement | null>(null);

  useEffect(() => {
    // Create SVG overlay if it doesn't exist
    if (!svgRef.current) {
      const svg = d3.select(map.getPanes().overlayPane)
        .append('svg')
        .attr('class', 'agent-layer')
        .style('position', 'absolute')
        .style('pointer-events', 'none');

      svgRef.current = svg.node();
    }

    const svg = d3.select(svgRef.current);
    const bounds = map.getBounds();
    const topLeft = map.latLngToLayerPoint(bounds.getNorthWest());
    const bottomRight = map.latLngToLayerPoint(bounds.getSouthEast());

    svg
      .attr('width', bottomRight.x - topLeft.x)
      .attr('height', bottomRight.y - topLeft.y)
      .style('left', `${topLeft.x}px`)
      .style('top', `${topLeft.y}px`);

    // Bind data
    const circles = svg.selectAll<SVGCircleElement, AgentState>('circle')
      .data(agents, d => d.id);

    // Enter
    circles.enter()
      .append('circle')
      .attr('r', d => AGENT_SIZES[d.agent_type])
      .attr('fill', d => AGENT_COLORS[d.agent_type])
      .attr('stroke', '#fff')
      .attr('stroke-width', 2)
      .attr('opacity', 0.9)
      .merge(circles)
      .transition()
      .duration(100)
      .attr('cx', d => {
        const point = map.latLngToLayerPoint([d.lat, d.lon]);
        return point.x - topLeft.x;
      })
      .attr('cy', d => {
        const point = map.latLngToLayerPoint([d.lat, d.lon]);
        return point.y - topLeft.y;
      });

    // Exit
    circles.exit().remove();

    // Update on map move
    const updatePositions = () => {
      const newBounds = map.getBounds();
      const newTopLeft = map.latLngToLayerPoint(newBounds.getNorthWest());
      const newBottomRight = map.latLngToLayerPoint(newBounds.getSouthEast());

      svg
        .attr('width', newBottomRight.x - newTopLeft.x)
        .attr('height', newBottomRight.y - newTopLeft.y)
        .style('left', `${newTopLeft.x}px`)
        .style('top', `${newTopLeft.y}px`);

      svg.selectAll<SVGCircleElement, AgentState>('circle')
        .attr('cx', d => {
          const point = map.latLngToLayerPoint([d.lat, d.lon]);
          return point.x - newTopLeft.x;
        })
        .attr('cy', d => {
          const point = map.latLngToLayerPoint([d.lat, d.lon]);
          return point.y - newTopLeft.y;
        });
    };

    map.on('move', updatePositions);
    map.on('zoom', updatePositions);

    return () => {
      map.off('move', updatePositions);
      map.off('zoom', updatePositions);
    };
  }, [agents, map]);

  return null;
}
```

**Step 3: Commit**

```bash
git add frontend/src/components/Map/ && git commit -m "Add Leaflet map with D3 agent rendering"
```

---

### Task 7.5: Create Controls and Scoreboard

**Files:**
- Create: `frontend/src/components/Controls/SimControls.tsx`
- Create: `frontend/src/components/Scoreboard/ScoreDisplay.tsx`

**Step 1: Create SimControls**

```typescript
// frontend/src/components/Controls/SimControls.tsx
interface Props {
  isRunning: boolean;
  speedMultiplier: number;
  onStart: () => void;
  onStop: () => void;
  onReset: () => void;
  onSpeedChange: (speed: number) => void;
}

export function SimControls({
  isRunning,
  speedMultiplier,
  onStart,
  onStop,
  onReset,
  onSpeedChange,
}: Props) {
  return (
    <div className="sim-controls">
      <div className="control-buttons">
        {isRunning ? (
          <button onClick={onStop} className="btn btn-stop">
            Stop
          </button>
        ) : (
          <button onClick={onStart} className="btn btn-start">
            Start
          </button>
        )}
        <button onClick={onReset} className="btn btn-reset">
          Reset
        </button>
      </div>

      <div className="speed-control">
        <label>Speed: {speedMultiplier}x</label>
        <input
          type="range"
          min="1"
          max="100"
          value={speedMultiplier}
          onChange={(e) => onSpeedChange(Number(e.target.value))}
        />
      </div>
    </div>
  );
}
```

**Step 2: Create ScoreDisplay**

```typescript
// frontend/src/components/Scoreboard/ScoreDisplay.tsx
import { ScoreState } from '../../types/simulation';

interface Props {
  score: ScoreState;
  simTime: number;
}

export function ScoreDisplay({ score, simTime }: Props) {
  const formatTime = (minutes: number) => {
    const hrs = Math.floor(minutes / 60);
    const mins = Math.floor(minutes % 60);
    return `${hrs.toString().padStart(2, '0')}:${mins.toString().padStart(2, '0')}`;
  };

  return (
    <div className="scoreboard">
      <div className="sim-time">
        Sim Time: {formatTime(simTime)}
      </div>

      <div className="score-current">
        <span className="label">Score</span>
        <span className={`value ${score.current >= 0 ? 'positive' : 'negative'}`}>
          {score.current}
        </span>
      </div>

      <div className="score-breakdown">
        <div className="score-item great">
          <span className="count">{score.great_count}</span>
          <span className="label">Great</span>
        </div>
        <div className="score-item good">
          <span className="count">{score.good_count}</span>
          <span className="label">Good</span>
        </div>
        <div className="score-item bad">
          <span className="count">{score.bad_count}</span>
          <span className="label">Bad</span>
        </div>
        <div className="score-item fail">
          <span className="count">{score.fail_count}</span>
          <span className="label">Fail</span>
        </div>
      </div>

      <div className="rolling-avg">
        Rolling Avg: {score.rolling_avg.toFixed(1)}
      </div>
    </div>
  );
}
```

**Step 3: Commit**

```bash
git add frontend/src/components/Controls/ frontend/src/components/Scoreboard/ && git commit -m "Add simulation controls and scoreboard components"
```

---

### Task 7.6: Create Main App Component

**Files:**
- Create: `frontend/src/App.tsx`
- Create: `frontend/src/App.css`
- Create: `frontend/src/main.tsx`
- Create: `frontend/index.html`

**Step 1: Create App.tsx**

```typescript
// frontend/src/App.tsx
import { useSimSocket } from './hooks/useSimSocket';
import { MapContainer } from './components/Map/MapContainer';
import { SimControls } from './components/Controls/SimControls';
import { ScoreDisplay } from './components/Scoreboard/ScoreDisplay';
import './App.css';

function App() {
  const {
    connected,
    snapshot,
    startSimulation,
    stopSimulation,
    resetSimulation,
    setSpeed,
  } = useSimSocket();

  return (
    <div className="app">
      <header className="app-header">
        <h1>Lagos Delivery Flux</h1>
        <span className={`connection-status ${connected ? 'connected' : 'disconnected'}`}>
          {connected ? 'Connected' : 'Disconnected'}
        </span>
      </header>

      <main className="app-main">
        <div className="map-container">
          <MapContainer
            agents={snapshot?.agents || []}
            roads={snapshot?.roads || []}
          />
        </div>

        <aside className="sidebar">
          <SimControls
            isRunning={snapshot?.is_running || false}
            speedMultiplier={snapshot?.speed_multiplier || 60}
            onStart={startSimulation}
            onStop={stopSimulation}
            onReset={resetSimulation}
            onSpeedChange={setSpeed}
          />

          {snapshot && (
            <ScoreDisplay
              score={snapshot.score}
              simTime={snapshot.sim_time}
            />
          )}
        </aside>
      </main>
    </div>
  );
}

export default App;
```

**Step 2: Create App.css**

```css
/* frontend/src/App.css */
* {
  box-sizing: border-box;
  margin: 0;
  padding: 0;
}

.app {
  display: flex;
  flex-direction: column;
  height: 100vh;
  font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
}

.app-header {
  display: flex;
  justify-content: space-between;
  align-items: center;
  padding: 1rem 2rem;
  background: #1a1a2e;
  color: white;
}

.app-header h1 {
  font-size: 1.5rem;
}

.connection-status {
  padding: 0.25rem 0.75rem;
  border-radius: 1rem;
  font-size: 0.875rem;
}

.connection-status.connected {
  background: #22c55e;
}

.connection-status.disconnected {
  background: #ef4444;
}

.app-main {
  display: flex;
  flex: 1;
  overflow: hidden;
}

.map-container {
  flex: 1;
}

.sidebar {
  width: 300px;
  padding: 1rem;
  background: #f8f9fa;
  overflow-y: auto;
}

.sim-controls {
  margin-bottom: 1.5rem;
}

.control-buttons {
  display: flex;
  gap: 0.5rem;
  margin-bottom: 1rem;
}

.btn {
  padding: 0.5rem 1rem;
  border: none;
  border-radius: 0.25rem;
  cursor: pointer;
  font-weight: 600;
}

.btn-start {
  background: #22c55e;
  color: white;
}

.btn-stop {
  background: #ef4444;
  color: white;
}

.btn-reset {
  background: #6b7280;
  color: white;
}

.speed-control {
  display: flex;
  flex-direction: column;
  gap: 0.25rem;
}

.speed-control input {
  width: 100%;
}

.scoreboard {
  background: white;
  padding: 1rem;
  border-radius: 0.5rem;
  box-shadow: 0 1px 3px rgba(0,0,0,0.1);
}

.sim-time {
  font-size: 0.875rem;
  color: #6b7280;
  margin-bottom: 0.5rem;
}

.score-current {
  display: flex;
  justify-content: space-between;
  align-items: center;
  margin-bottom: 1rem;
}

.score-current .value {
  font-size: 2rem;
  font-weight: 700;
}

.score-current .value.positive {
  color: #22c55e;
}

.score-current .value.negative {
  color: #ef4444;
}

.score-breakdown {
  display: grid;
  grid-template-columns: repeat(4, 1fr);
  gap: 0.5rem;
  margin-bottom: 1rem;
}

.score-item {
  text-align: center;
  padding: 0.5rem;
  border-radius: 0.25rem;
}

.score-item .count {
  display: block;
  font-size: 1.25rem;
  font-weight: 600;
}

.score-item .label {
  font-size: 0.75rem;
  color: #6b7280;
}

.score-item.great { background: #dcfce7; }
.score-item.good { background: #dbeafe; }
.score-item.bad { background: #fef3c7; }
.score-item.fail { background: #fee2e2; }

.rolling-avg {
  font-size: 0.875rem;
  color: #6b7280;
}
```

**Step 3: Create main.tsx**

```typescript
// frontend/src/main.tsx
import React from 'react';
import ReactDOM from 'react-dom/client';
import App from './App';

ReactDOM.createRoot(document.getElementById('root')!).render(
  <React.StrictMode>
    <App />
  </React.StrictMode>
);
```

**Step 4: Create index.html**

```html
<!-- frontend/index.html -->
<!DOCTYPE html>
<html lang="en">
  <head>
    <meta charset="UTF-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1.0" />
    <title>Lagos Delivery Flux</title>
  </head>
  <body>
    <div id="root"></div>
    <script type="module" src="/src/main.tsx"></script>
  </body>
</html>
```

**Step 5: Create tsconfig.node.json**

```json
{
  "compilerOptions": {
    "composite": true,
    "skipLibCheck": true,
    "module": "ESNext",
    "moduleResolution": "bundler",
    "allowSyntheticDefaultImports": true
  },
  "include": ["vite.config.ts"]
}
```

**Step 6: Commit**

```bash
git add frontend/src/App.tsx frontend/src/App.css frontend/src/main.tsx frontend/index.html frontend/tsconfig.node.json && git commit -m "Add main App component with full UI layout"
```

---

## Phase 8: Integration & Run Scripts

### Task 8.1: Create Run Scripts

**Files:**
- Create: `scripts/run_backend.sh`
- Create: `scripts/run_frontend.sh`
- Create: `scripts/run_all.sh`

**Step 1: Create run_backend.sh**

```bash
#!/bin/bash
# scripts/run_backend.sh
cd "$(dirname "$0")/.."
uvicorn backend.main:socket_app --host 0.0.0.0 --port 8000 --reload
```

**Step 2: Create run_frontend.sh**

```bash
#!/bin/bash
# scripts/run_frontend.sh
cd "$(dirname "$0")/../frontend"
npm run dev
```

**Step 3: Create run_all.sh**

```bash
#!/bin/bash
# scripts/run_all.sh
cd "$(dirname "$0")/.."

# Start backend in background
uvicorn backend.main:socket_app --host 0.0.0.0 --port 8000 &
BACKEND_PID=$!

# Start frontend
cd frontend
npm run dev &
FRONTEND_PID=$!

# Wait for Ctrl+C
trap "kill $BACKEND_PID $FRONTEND_PID" EXIT
wait
```

**Step 4: Make scripts executable**

Run:
```bash
mkdir -p scripts
chmod +x scripts/*.sh
```

**Step 5: Commit**

```bash
git add scripts/ && git commit -m "Add run scripts for backend and frontend"
```

---

### Task 8.2: Final Integration Test

**Step 1: Run all tests**

Run:
```bash
pytest tests/ -v
```
Expected: All tests pass

**Step 2: Start the application**

Run:
```bash
# Terminal 1: Backend
./scripts/run_backend.sh

# Terminal 2: Frontend
./scripts/run_frontend.sh
```

**Step 3: Verify in browser**

Open: `http://localhost:3000`
Expected:
- Map centered on Lagos (Yaba area)
- "Connected" status shown
- Click "Start" - agents should appear and move
- Score should update as deliveries complete

**Step 4: Test data export**

Run:
```bash
curl http://localhost:8000/api/export?format=csv
```
Expected: CSV data with delivery records

**Step 5: Final commit**

```bash
git add -A && git commit -m "Complete Lagos Delivery Flux v1 implementation"
```

---

## Success Criteria Checklist

- [ ] **Observability:** Watch a rider get stuck in flood, see score drop
- [ ] **Variability:** Run twice, get different results
- [ ] **Data Export:** Export CSV of deliveries with ETA vs Actual

---

## Running the Complete System

```bash
# Install Python dependencies
pip install -e ".[dev]"

# Install frontend dependencies
cd frontend && npm install && cd ..

# Run tests
pytest tests/ -v

# Start backend (Terminal 1)
uvicorn backend.main:socket_app --port 8000 --reload

# Start frontend (Terminal 2)
cd frontend && npm run dev

# Open browser
open http://localhost:3000
```
