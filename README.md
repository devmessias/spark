# ASYNC_TRACK PoC - Stateful Filtering for Spark SQL Recursive CTEs

Proof-of-concept demonstrating **ASYNC_TRACK_*** operators for recursive CTEs in Spark SQL using **Redis** as external state store.

## Problem

Spark SQL's `WITH RECURSIVE` explores all paths, causing **exponential row explosion** in graphs with cycles or multiple paths to the same node.

## Solution

Use Redis Lua scripts for atomic stateful filtering in recursive CTEs:

```
Spark SQL WITH RECURSIVE
         │
         ▼
    Python UDF
         │
         ▼
  Redis Lua Script (atomic check-and-update)
```

## Operators

| Operator | Use Case | Semantics |
|----------|----------|-----------|
| `ASYNC_TRACK_FIRST(node, level)` | BFS | Keep first occurrence (MIN level) |
| `ASYNC_TRACK_MIN(node, dist)` | SSSP | Keep minimum distance |

## Quick Start

```bash
# 1. Start Redis
docker run -d --name redis -p 6379:6379 redis:alpine

# 2. Run BFS test
uv run --with pyspark --with igraph --with numpy --with redis \
    python scripts/run_async_track_bfs.py -n 50 -p 0.15

# 3. Run SSSP test
uv run --with pyspark --with igraph --with numpy --with redis \
    python scripts/run_async_track_sssp.py -n 50 -p 0.15
```

## Results

Both algorithms achieve **100% accuracy** vs igraph ground truth:

```
BFS:  50/50 correct (100.0%) - PERFECT MATCH!
SSSP: 50/50 correct (100.0%) - PERFECT MATCH!
```

## Scripts

| Script | Description |
|--------|-------------|
| `scripts/run_async_track_bfs.py` | BFS: igraph vs Spark+Redis |
| `scripts/run_async_track_sssp.py` | SSSP: igraph vs Spark+Redis |

## Example: BFS with ASYNC_TRACK_FIRST

```sql
WITH RECURSIVE bfs(node, level) AS (
    SELECT 0 as node, 0 as level

    UNION ALL

    SELECT e.dst, b.level + 1
    FROM bfs b
    JOIN edges e ON e.src = b.node
    WHERE b.level < 20
      AND async_track_first(e.dst, b.level + 1)  -- Redis UDF
)
SELECT node, level FROM bfs
```

## Lua Scripts

### ASYNC_TRACK_FIRST (BFS)

```lua
local key = KEYS[1]
local level = tonumber(ARGV[1])
local stored = redis.call("GET", key)

if stored == false then
    redis.call("SET", key, level)
    return 1  -- first occurrence
end

if level <= tonumber(stored) then
    return 1  -- same level (Spark re-eval)
end

return 0  -- already seen at lower level
```

### ASYNC_TRACK_MIN (SSSP)

```lua
local key = KEYS[1]
local new_dist = tonumber(ARGV[1])
local stored = redis.call("GET", key)

if stored == false then
    redis.call("SET", key, new_dist)
    return 1  -- first occurrence
end

if new_dist <= tonumber(stored) then
    if new_dist < tonumber(stored) then
        redis.call("SET", key, new_dist)
    end
    return 1  -- better or equal distance
end

return 0  -- already found shorter path
```

## Why Redis?

Spark UDFs run in separate executor processes - they cannot share Python global state. Redis provides:

1. **Atomic operations** via Lua scripts
2. **Shared state** across all executors
3. **Fast in-memory** key-value store

## Project Structure

```
poc_distributed_using_key/
├── scripts/
│   ├── run_async_track_bfs.py   # BFS comparison
│   └── run_async_track_sssp.py  # SSSP comparison
├── test_data/
│   └── edges_*.csv              # Test graphs
├── docker-compose.yml           # Redis service
└── README.md
```

## Requirements

- Python 3.9+
- PySpark 4.0+ (for `WITH RECURSIVE` support)
- Redis 6+
- igraph, numpy
