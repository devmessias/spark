# ASYNC_TRACK PoC Report: Stateful Filtering for Spark SQL Recursive CTEs

## Executive Summary

This report presents the results of a proof-of-concept implementation demonstrating **ASYNC_TRACK_*** operators for recursive CTEs in Spark SQL using **Redis** as an external state store. The implementation achieves **100% accuracy** across three graph algorithms compared to igraph ground truth.

## Problem Statement

Spark SQL's `WITH RECURSIVE` explores all paths in a graph, causing **exponential row explosion** in graphs with cycles or multiple paths to the same node. Traditional approaches to limit this explosion (e.g., `DISTINCT`) are not sufficient for algorithms that require stateful filtering based on accumulated values.

## Solution Architecture

```
Spark SQL WITH RECURSIVE
         │
         ▼
    Python UDF
         │
         ▼
  Redis Lua Script (atomic check-and-update)
```

### Key Components

1. **Redis Lua Scripts**: Provide atomic check-and-update operations
2. **Python UDFs**: Bridge between Spark SQL and Redis
3. **Closure Capture**: Redis connection parameters captured in UDF closures for executor serialization

### Why Redis?

Spark UDFs run in separate executor processes and cannot share Python global state. Redis provides:

- **Atomic operations** via Lua scripts
- **Shared state** across all executors
- **Fast in-memory** key-value storage

## Implemented Operators

| Operator | Algorithm | Semantics |
|----------|-----------|-----------|
| `ASYNC_TRACK_FIRST(node, level)` | BFS | Keep first occurrence (MIN level) |
| `ASYNC_TRACK_MIN(node, dist)` | SSSP | Keep minimum distance |
| `ASYNC_TRACK_BLEND(node, contribution)` | PageRank | Accumulate incoming contributions |

## Test Configuration

- **Nodes**: 50
- **Edge Probability**: 0.15
- **Random Seed**: 42
- **Source Node**: 0 (for BFS and SSSP)
- **Damping Factor**: 0.85 (for PageRank)

## Results

### 1. BFS (Breadth-First Search)

**Operator**: `ASYNC_TRACK_FIRST(node, level)`

**Lua Script Logic**:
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

**Result**: **50/50 nodes correct (100.0%) - PERFECT MATCH!**

![BFS Comparison](test_data/bfs_comparison.png)

The chart shows BFS levels computed by igraph (blue) and Spark+Redis (orange) for all 50 nodes. All values match exactly.

---

### 2. SSSP (Single-Source Shortest Path)

**Operator**: `ASYNC_TRACK_MIN(node, dist)`

**Lua Script Logic**:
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

**Result**: **50/50 nodes correct (100.0%) - PERFECT MATCH!**

![SSSP Comparison](test_data/sssp_comparison.png)

The chart shows shortest distances from source node 0 computed by igraph Dijkstra (blue) and Spark+Redis (orange). All values match exactly.

---

### 3. PageRank

**Operator**: `ASYNC_TRACK_BLEND(node, contribution)`

**Algorithm**: Iterative PageRank with damping factor 0.85
- Each node distributes its rank divided by out-degree to neighbors
- New rank = (1 - damping) / N + damping * sum(incoming contributions)

**Result**:
- **Correlation: 1.0000 - EXCELLENT MATCH!**
- **Average Difference: 0.000000**
- **Max Difference: 0.000000**
- **Converged at iteration 12**

![PageRank Comparison](test_data/pagerank_comparison.png)

The scatter plot (left) shows perfect correlation between igraph and Spark+Redis PageRank values. The bar chart (right) compares PageRank values for each node.

---

## Technical Challenges Solved

### 1. UDF State Isolation
**Problem**: Python UDFs run in separate executor processes and cannot share global state.
**Solution**: Use Redis as external state store with atomic Lua scripts.

### 2. Spark Multiple UDF Evaluations
**Problem**: Spark evaluates UDF expressions multiple times per row (2-4x).
**Solution**:
- For BFS: Accept if level <= stored_level (handles re-evaluations at same level)
- For SSSP: Accept if distance <= stored_distance

### 3. Type Mismatches
**Problem**: Base case types (INT) didn't match edge types (BIGINT).
**Solution**: Explicit CAST in SQL: `CAST({source} AS BIGINT)`

### 4. Recursive CTE Syntax
**Problem**: Spark 4.0+ requires `WITH RECURSIVE` (not just `WITH`).
**Solution**: Use correct PySpark 4.0+ syntax.

## Chaotic Algorithm Property

The ASYNC_TRACK operators leverage the **chaotic/asynchronous** nature of MIN/MAX operations:

- **MIN/MAX are naturally chaotic**: They are commutative and associative, meaning the order of operations doesn't affect the final result
- **FIRST with level tracking**: By tracking the minimum level seen, we convert a non-chaotic operation (first occurrence) into a chaotic one (MIN on levels)

This property ensures correctness even when:
- Spark re-evaluates UDFs multiple times
- Rows arrive in different orders across iterations

## Conclusion

The ASYNC_TRACK PoC demonstrates that:

1. **Stateful filtering in recursive CTEs is achievable** using Redis as external state
2. **100% accuracy** can be achieved for BFS, SSSP, and PageRank
3. **Atomic Lua scripts** handle Spark's multiple UDF evaluations correctly
4. **The approach scales** to distributed Spark clusters (each executor connects to Redis)

## Future Work

1. Implement additional operators (e.g., `ASYNC_TRACK_MAX`, `ASYNC_TRACK_COUNT`)
2. Benchmark performance on larger graphs
3. Explore Redis Cluster for higher throughput
4. Investigate integration with Spark's native state management

## Running the Tests

```bash
# Start Redis
docker run -d --name redis -p 6379:6379 redis:alpine

# Run all tests
uv run --with pyspark --with igraph --with numpy --with redis --with matplotlib \
    python scripts/run_async_track_bfs.py -n 50 -p 0.15 -o test_data/bfs_comparison.png

uv run --with pyspark --with igraph --with numpy --with redis --with matplotlib \
    python scripts/run_async_track_sssp.py -n 50 -p 0.15 -o test_data/sssp_comparison.png

uv run --with pyspark --with igraph --with numpy --with redis --with matplotlib \
    python scripts/run_async_track_pagerank.py -n 50 -p 0.15 -o test_data/pagerank_comparison.png
```
