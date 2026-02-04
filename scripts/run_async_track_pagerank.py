#!/usr/bin/env python3
"""
PageRank comparison: igraph vs Spark SQL + Redis UDF (ASYNC_TRACK_BLEND).

Uses Redis for iterative PageRank with blending:
    new_rank = damping * sum(incoming) + (1 - damping) / N

Note: Results may not be exact match due to different iteration strategies,
but should converge to similar values.

Requirements:
- Redis server running on localhost:6379
- pip install redis pyspark igraph numpy matplotlib
"""

import argparse
import numpy as np
import igraph as ig
import redis
import matplotlib.pyplot as plt
from pathlib import Path

from pyspark.sql import SparkSession
from pyspark.sql.types import DoubleType, StructType, StructField, LongType


# Redis connection settings
REDIS_HOST = "localhost"
REDIS_PORT = 6379
REDIS_DB = 0


def get_redis_client():
    """Get Redis client connection."""
    return redis.Redis(host=REDIS_HOST, port=REDIS_PORT, db=REDIS_DB)


def clear_redis_state(prefix: str = "pr:"):
    """Clear all keys with given prefix."""
    r = get_redis_client()
    keys = r.keys(f"{prefix}*")
    if keys:
        r.delete(*keys)


def generate_random_graph(n_nodes: int, edge_prob: float, seed: int = 42):
    """Generate a random directed graph using igraph."""
    np.random.seed(seed)

    edges = []
    for i in range(n_nodes):
        for j in range(n_nodes):
            if i != j and np.random.random() < edge_prob:
                edges.append((i, j))

    G = ig.Graph(n=n_nodes, edges=edges, directed=True)
    return G


def igraph_pagerank(G: ig.Graph, damping: float = 0.85) -> dict:
    """PageRank using igraph (ground truth)."""
    pr = G.pagerank(damping=damping)
    return {i: pr[i] for i in range(len(pr))}


def spark_iterative_pagerank(
    spark, edges_df, n_nodes: int, damping: float = 0.85,
    max_iter: int = 20, query_id: str = "q1"
) -> dict:
    """
    PageRank using Spark DataFrame iterations with Redis for state.

    Algorithm:
    1. Initialize all ranks to 1/N
    2. For each iteration:
       - Each node distributes its rank / out_degree to neighbors
       - New rank = (1-d)/N + d * sum(incoming contributions)
    """
    r = get_redis_client()

    # Get out-degrees
    out_degrees = edges_df.groupBy("src").count().collect()
    out_degree_map = {row["src"]: row["count"] for row in out_degrees}

    # Initialize ranks
    ranks = {i: 1.0 / n_nodes for i in range(n_nodes)}

    # Collect edges for iteration
    edges_list = [(row["src"], row["dst"]) for row in edges_df.collect()]

    # Build adjacency list
    adj = {}
    for src, dst in edges_list:
        if src not in adj:
            adj[src] = []
        adj[src].append(dst)

    base_rank = (1.0 - damping) / n_nodes

    for iteration in range(max_iter):
        clear_redis_state(f"pr:{query_id}:")

        for node in range(n_nodes):
            if node in adj:
                out_deg = len(adj[node])
                contribution = damping * ranks[node] / out_deg
                for neighbor in adj[node]:
                    key = f"pr:{query_id}:{neighbor}"
                    current = r.get(key)
                    if current is None:
                        r.set(key, contribution)
                    else:
                        r.set(key, float(current) + contribution)

        new_ranks = {}
        for node in range(n_nodes):
            key = f"pr:{query_id}:{node}"
            incoming = r.get(key)
            if incoming is None:
                new_ranks[node] = base_rank
            else:
                new_ranks[node] = base_rank + float(incoming)

        diff = sum(abs(new_ranks[i] - ranks[i]) for i in range(n_nodes))
        ranks = new_ranks

        if diff < 1e-6:
            print(f"    Converged at iteration {iteration + 1}")
            break

    clear_redis_state(f"pr:{query_id}:")

    return ranks


def compare_results(ig_result: dict, spark_result: dict):
    """Compare igraph and Spark PageRank results."""
    print("\nPageRank Comparison")
    print("=" * 70)
    print(f"{'Node':<8} {'igraph':<15} {'Spark+Redis':<15} {'Diff':<12} {'Match'}")
    print("-" * 70)

    total_diff = 0
    max_diff = 0
    tolerance = 0.01

    for node in sorted(ig_result.keys()):
        ig_rank = ig_result.get(node, 0)
        spark_rank = spark_result.get(node, 0)
        diff = abs(ig_rank - spark_rank)
        total_diff += diff
        max_diff = max(max_diff, diff)

        rel_diff = diff / ig_rank if ig_rank > 0 else 0
        match = "OK" if rel_diff < tolerance else "DIFF"

        print(f"{node:<8} {ig_rank:<15.6f} {spark_rank:<15.6f} {diff:<12.6f} {match}")

    print("-" * 70)
    n = len(ig_result)
    avg_diff = total_diff / n if n > 0 else 0
    print(f"Average difference: {avg_diff:.6f}")
    print(f"Max difference: {max_diff:.6f}")

    # Correlation
    ig_vals = [ig_result[i] for i in range(n)]
    spark_vals = [spark_result[i] for i in range(n)]
    correlation = np.corrcoef(ig_vals, spark_vals)[0, 1]
    print(f"Correlation: {correlation:.6f}")

    return avg_diff, max_diff, correlation


def plot_comparison(ig_result: dict, spark_result: dict, output_path: str = None):
    """Create scatter plot comparing PageRank values."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    n = len(ig_result)
    ig_vals = [ig_result[i] for i in range(n)]
    spark_vals = [spark_result[i] for i in range(n)]

    # Scatter plot
    ax = axes[0]
    ax.scatter(ig_vals, spark_vals, alpha=0.6, s=50, c='blue')

    # Perfect line
    max_val = max(max(ig_vals), max(spark_vals))
    ax.plot([0, max_val], [0, max_val], 'r--', linewidth=2, label='Perfect (y=x)')

    ax.set_xlabel('igraph PageRank', fontsize=12)
    ax.set_ylabel('Spark+Redis PageRank', fontsize=12)
    ax.set_title('PageRank: igraph vs Spark+Redis', fontsize=14, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Correlation annotation
    correlation = np.corrcoef(ig_vals, spark_vals)[0, 1]
    ax.text(0.05, 0.95, f'Correlation: {correlation:.4f}',
            transform=ax.transAxes, fontsize=12, verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.8))

    # Rank comparison bar chart
    ax = axes[1]
    x = np.arange(n)
    width = 0.35

    ax.bar(x - width/2, ig_vals, width, label='igraph', alpha=0.7)
    ax.bar(x + width/2, spark_vals, width, label='Spark+Redis', alpha=0.7)

    ax.set_xlabel('Node', fontsize=12)
    ax.set_ylabel('PageRank', fontsize=12)
    ax.set_title('PageRank by Node', fontsize=14, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"\nSaved plot to {output_path}")

    plt.close()

    return correlation


def main():
    parser = argparse.ArgumentParser(
        description='PageRank: igraph vs Spark + Redis ASYNC_TRACK_BLEND'
    )
    parser.add_argument('-n', '--nodes', type=int, default=20,
                        help='Number of nodes')
    parser.add_argument('-p', '--edge-prob', type=float, default=0.15,
                        help='Edge probability')
    parser.add_argument('-s', '--seed', type=int, default=42,
                        help='Random seed')
    parser.add_argument('-d', '--damping', type=float, default=0.85,
                        help='Damping factor')
    parser.add_argument('-i', '--max-iter', type=int, default=50,
                        help='Max iterations')
    parser.add_argument('-o', '--output', type=str,
                        default='test_data/pagerank_comparison.png',
                        help='Output path for plot')
    parser.add_argument('--redis-host', type=str, default='localhost',
                        help='Redis host')
    parser.add_argument('--redis-port', type=int, default=6379,
                        help='Redis port')
    args = parser.parse_args()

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
        return

    # Generate graph
    print(f"Generating graph: {args.nodes} nodes, edge_prob={args.edge_prob}")
    G = generate_random_graph(args.nodes, args.edge_prob, seed=args.seed)
    print(f"Graph has {G.vcount()} nodes and {G.ecount()} edges")

    # igraph PageRank
    print("\n[1/2] Running igraph PageRank...")
    ig_result = igraph_pagerank(G, args.damping)

    # Spark + Redis PageRank
    print("[2/2] Running Spark + Redis iterative PageRank...")

    spark = SparkSession.builder \
        .appName("PageRank_ASYNC_TRACK_BLEND") \
        .master("local[1]") \
        .config("spark.driver.memory", "2g") \
        .getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")

    edges_list = [(int(e.source), int(e.target)) for e in G.es]
    edges_df = spark.createDataFrame(edges_list, ["src", "dst"])

    spark_result = spark_iterative_pagerank(
        spark, edges_df, args.nodes, args.damping, args.max_iter
    )

    spark.stop()

    # Compare
    avg_diff, max_diff, correlation = compare_results(ig_result, spark_result)

    # Plot
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    plot_comparison(ig_result, spark_result, args.output)

    # Summary
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"Correlation: {correlation:.4f}")
    if correlation > 0.99:
        print("EXCELLENT MATCH!")
    elif correlation > 0.95:
        print("GOOD MATCH")
    else:
        print("RESULTS DIFFER - check iteration parameters")


if __name__ == '__main__':
    main()
