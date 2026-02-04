#!/usr/bin/env python3
"""
SSSP comparison: igraph (ground truth) vs Spark SQL + Redis UDF (ASYNC_TRACK_MIN).

Uses Redis as external state store to share state across Spark executors.
This enables the recursive CTE + UDF approach to work correctly.

Requirements:
- Redis server running on localhost:6379
- pip install redis pyspark igraph numpy
"""

import argparse
import numpy as np
import igraph as ig
import redis
import matplotlib.pyplot as plt
from pathlib import Path

from pyspark.sql import SparkSession
from pyspark.sql.types import BooleanType


# Redis connection settings
REDIS_HOST = "localhost"
REDIS_PORT = 6379
REDIS_DB = 0

# Lua script for ASYNC_TRACK_MIN: keep if distance is <= stored
# Returns True if this is first occurrence OR better/equal distance
# Returns False if already seen with a LOWER distance
LUA_TRACK_MIN = """
local key = KEYS[1]
local new_dist = tonumber(ARGV[1])
local stored = redis.call("GET", key)

if stored == false then
    -- First time seeing this node
    redis.call("SET", key, new_dist)
    return 1
end

local stored_dist = tonumber(stored)
if new_dist <= stored_dist then
    -- Better or equal distance (including Spark re-eval)
    if new_dist < stored_dist then
        redis.call("SET", key, new_dist)
    end
    return 1
end

-- Already found with a shorter distance, reject
return 0
"""


def get_redis_client():
    """Get Redis client connection."""
    return redis.Redis(host=REDIS_HOST, port=REDIS_PORT, db=REDIS_DB)


def clear_redis_state(prefix: str = "sssp:"):
    """Clear all keys with given prefix."""
    r = get_redis_client()
    keys = r.keys(f"{prefix}*")
    if keys:
        r.delete(*keys)


def generate_random_graph(n_nodes: int, edge_prob: float, weight_range: tuple = (1, 10), seed: int = 42):
    """Generate a random directed graph with weighted edges using igraph."""
    np.random.seed(seed)

    edges = []
    weights = []
    for i in range(n_nodes):
        for j in range(n_nodes):
            if i != j and np.random.random() < edge_prob:
                edges.append((i, j))
                weights.append(np.random.randint(weight_range[0], weight_range[1] + 1))

    G = ig.Graph(n=n_nodes, edges=edges, directed=True)
    G.es["weight"] = weights
    return G


def igraph_sssp(G: ig.Graph, source: int) -> dict:
    """SSSP using igraph Dijkstra (ground truth)."""
    distances = G.distances(source=source, weights="weight", mode="out")[0]

    # Convert to dict, excluding unreachable nodes (inf)
    result = {}
    for i, d in enumerate(distances):
        if d != float('inf'):
            result[i] = int(d)
    return result


def create_async_track_min_udf(query_id: str, redis_host: str, redis_port: int):
    """
    Create ASYNC_TRACK_MIN UDF that uses Redis for state.

    Returns True (KEEP) if:
    - First occurrence of node
    - Better or equal distance (Spark re-evaluation)

    Returns False if:
    - Node was already seen with a LOWER distance
    """
    _host = redis_host
    _port = redis_port
    _query_id = query_id
    _lua_script = LUA_TRACK_MIN

    def async_track_min(node, distance: int) -> bool:
        import redis as redis_lib
        r = redis_lib.Redis(host=_host, port=_port, db=0)
        key = f"sssp:{_query_id}:{node}"

        # Atomic check-and-update using Lua script
        script = r.register_script(_lua_script)
        result = script(keys=[key], args=[distance])

        return result == 1

    return async_track_min


def spark_sql_sssp(spark, edges_df, source: int, max_iter: int = 20, query_id: str = "q1") -> dict:
    """
    SSSP using Spark SQL WITH RECURSIVE + Redis-backed ASYNC_TRACK_MIN UDF.

    This implements Bellman-Ford style relaxation with MIN tracking.
    """
    # Clear previous state
    clear_redis_state(f"sssp:{query_id}:")

    # Mark source as visited with distance 0
    r = get_redis_client()
    r.set(f"sssp:{query_id}:{source}", "0")

    # Register UDF with Redis backend
    udf_func = create_async_track_min_udf(query_id, REDIS_HOST, REDIS_PORT)
    spark.udf.register("async_track_min", udf_func, BooleanType())

    # Register edges table
    edges_df.createOrReplaceTempView("edges")

    # SSSP query with ASYNC_TRACK_MIN
    # Cast types to match: node=BIGINT, dist=BIGINT
    query = f"""
    WITH RECURSIVE sssp(node, dist) AS (
        SELECT CAST({source} AS BIGINT) as node, CAST(0 AS BIGINT) as dist

        UNION ALL

        SELECT e.dst, CAST(s.dist + e.weight AS BIGINT)
        FROM sssp s
        JOIN edges e ON e.src = s.node
        WHERE s.dist < 1000000
          AND async_track_min(e.dst, CAST(s.dist + e.weight AS INT))
    )
    SELECT node, MIN(dist) as dist FROM sssp GROUP BY node
    """

    result = spark.sql(query).collect()

    # Convert to dict
    distances = {}
    for row in result:
        distances[row['node']] = row['dist']

    # Cleanup
    clear_redis_state(f"sssp:{query_id}:")

    return distances


def compare_results(ground_truth: dict, spark_result: dict, source: int):
    """Compare igraph and Spark SQL results."""
    print(f"\nSSSP from source node {source}")
    print("=" * 70)
    print(f"{'Node':<8} {'igraph':<12} {'Spark+Redis':<18} {'Match'}")
    print("-" * 70)

    all_nodes = sorted(set(ground_truth.keys()) | set(spark_result.keys()))
    correct = 0
    wrong = 0

    for node in all_nodes:
        gt_dist = ground_truth.get(node, "N/A")
        spark_dist = spark_result.get(node, "N/A")
        match = "OK" if gt_dist == spark_dist else "FAIL"

        if gt_dist == spark_dist:
            correct += 1
        else:
            wrong += 1

        print(f"{node:<8} {str(gt_dist):<12} {str(spark_dist):<18} {match}")

    print("-" * 70)
    total = correct + wrong
    accuracy = 100 * correct / total if total > 0 else 0
    print(f"Results: {correct}/{total} correct ({accuracy:.1f}%)")

    if wrong == 0:
        print("PERFECT MATCH!")
    else:
        print(f"ERRORS: {wrong} nodes have wrong distances")

    return correct, wrong


def plot_comparison(ig_result: dict, spark_result: dict, output_path=None):
    """Create bar chart comparing SSSP distances."""
    fig, ax = plt.subplots(figsize=(12, 6))

    nodes = sorted(ig_result.keys())
    ig_dists = [ig_result.get(n, -1) for n in nodes]
    spark_dists = [spark_result.get(n, -1) for n in nodes]

    x = np.arange(len(nodes))
    width = 0.35

    ax.bar(x - width/2, ig_dists, width, label='igraph', alpha=0.7, color='blue')
    ax.bar(x + width/2, spark_dists, width, label='Spark+Redis', alpha=0.7, color='orange')

    ax.set_xlabel('Node', fontsize=12)
    ax.set_ylabel('Shortest Distance', fontsize=12)
    ax.set_title('SSSP Distance Comparison: igraph vs Spark+Redis', fontsize=14, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')

    # Calculate accuracy
    correct = sum(1 for n in nodes if ig_result.get(n) == spark_result.get(n))
    total = len(nodes)
    accuracy = 100 * correct / total if total > 0 else 0

    ax.text(0.95, 0.95, f'Accuracy: {accuracy:.1f}%\n({correct}/{total} nodes)',
            transform=ax.transAxes, fontsize=12, verticalalignment='top',
            horizontalalignment='right',
            bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.8))

    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"\nSaved plot to {output_path}")

    plt.close()


def main():
    parser = argparse.ArgumentParser(
        description='SSSP: igraph vs Spark SQL + Redis ASYNC_TRACK_MIN'
    )
    parser.add_argument('-n', '--nodes', type=int, default=20, help='Number of nodes')
    parser.add_argument('-p', '--edge-prob', type=float, default=0.15, help='Edge probability')
    parser.add_argument('-s', '--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--source', type=int, default=0, help='Source node for SSSP')
    parser.add_argument('--max-iter', type=int, default=20, help='Max iterations')
    parser.add_argument('--redis-host', type=str, default='localhost', help='Redis host')
    parser.add_argument('--redis-port', type=int, default=6379, help='Redis port')
    parser.add_argument('-o', '--output', type=str, default=None,
                        help='Output path for plot (e.g., test_data/sssp_comparison.png)')
    args = parser.parse_args()

    # Update Redis settings
    global REDIS_HOST, REDIS_PORT
    REDIS_HOST = args.redis_host
    REDIS_PORT = args.redis_port

    # Check Redis connection
    try:
        r = get_redis_client()
        r.ping()
        print(f"Connected to Redis at {REDIS_HOST}:{REDIS_PORT}")
    except redis.ConnectionError:
        print(f"ERROR: Cannot connect to Redis at {REDIS_HOST}:{REDIS_PORT}")
        print("Please start Redis server: redis-server")
        return

    # Generate graph
    print(f"Generating graph: {args.nodes} nodes, edge_prob={args.edge_prob}, seed={args.seed}")
    G = generate_random_graph(args.nodes, args.edge_prob, seed=args.seed)
    print(f"Graph has {G.vcount()} nodes and {G.ecount()} edges")

    # igraph SSSP (ground truth)
    print("\n[1/2] Running igraph Dijkstra SSSP...")
    ig_result = igraph_sssp(G, args.source)

    # Spark SQL + Redis UDF
    print("[2/2] Running Spark SQL + Redis ASYNC_TRACK_MIN UDF...")

    spark = SparkSession.builder \
        .appName("SSSP_ASYNC_TRACK_MIN_REDIS") \
        .master("local[1]") \
        .config("spark.driver.memory", "2g") \
        .config("spark.sql.recursive.cte.maxRowLimit", "10000000") \
        .getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")

    # Convert graph to DataFrame with weights
    edges_list = [(int(e.source), int(e.target), int(e["weight"])) for e in G.es]
    edges_df = spark.createDataFrame(edges_list, ["src", "dst", "weight"])

    spark_result = spark_sql_sssp(spark, edges_df, args.source, args.max_iter)

    spark.stop()

    # Compare
    compare_results(ig_result, spark_result, args.source)

    # Plot if output path specified
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        plot_comparison(ig_result, spark_result, args.output)


if __name__ == '__main__':
    main()
