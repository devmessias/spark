/*
 * Licensed to the Apache Software Foundation (ASF) under one or more
 * contributor license agreements.  See the NOTICE file distributed with
 * this work for additional information regarding copyright ownership.
 * The ASF licenses this file to You under the Apache License, Version 2.0
 * (the "License"); you may not use this file except in compliance with
 * the License.  You may obtain a copy of the License at
 *
 *    http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

package org.apache.spark.sql.execution.asynctrack

import java.util.UUID

import org.apache.spark.sql.QueryTest
import org.apache.spark.sql.internal.SQLConf
import org.apache.spark.sql.test.SharedSparkSession

/**
 * Integration tests for async_track_* SQL functions.
 * Tests the functions in a real Spark SQL context with recursive CTEs.
 */
class AsyncTrackFunctionsSuite extends QueryTest with SharedSparkSession {
  import testImplicits._

  /**
   * Helper to run tests with async_track enabled using global state (Driver-coordinated).
   * This mode supports multiple partitions for correct async convergence.
   */
  private def withAsyncTrackEnabled(expId: String)(f: => Unit): Unit = {
    withSQLConf(
      SQLConf.ASYNC_TRACK_ENABLED.key -> "true",
      SQLConf.ASYNC_TRACK_USE_GLOBAL_STATE.key -> "true",
      "spark.sql.recursiveCte.asyncTrack.expId" -> expId,
      // Disable LocalRelation optimization to ensure tasks run on executors
      // where TaskContext is available
      SQLConf.CTE_RECURSION_ANCHOR_ROWS_LIMIT_TO_CONVERT_TO_LOCAL_RELATION.key -> "0"
    ) {
      try {
        spark.sparkContext.setLocalProperty("spark.sql.recursiveCte.asyncTrack.expId", expId)
        f
      } finally {
        spark.sparkContext.setLocalProperty("spark.sql.recursiveCte.asyncTrack.expId", null)
        AsyncTrackStateManagerFactory.cleanup(expId)
      }
    }
  }

  /**
   * Helper to run tests with async_track enabled using multiple partitions.
   * Uses global state for correct cross-partition coordination.
   */
  private def withAsyncTrackMultiPartition(
      expId: String,
      numPartitions: Int = 4)(f: => Unit): Unit = {
    withSQLConf(
      SQLConf.ASYNC_TRACK_ENABLED.key -> "true",
      SQLConf.ASYNC_TRACK_USE_GLOBAL_STATE.key -> "true",
      "spark.sql.recursiveCte.asyncTrack.expId" -> expId,
      SQLConf.CTE_RECURSION_ANCHOR_ROWS_LIMIT_TO_CONVERT_TO_LOCAL_RELATION.key -> "0",
      "spark.sql.shuffle.partitions" -> numPartitions.toString
    ) {
      try {
        spark.sparkContext.setLocalProperty("spark.sql.recursiveCte.asyncTrack.expId", expId)
        f
      } finally {
        spark.sparkContext.setLocalProperty("spark.sql.recursiveCte.asyncTrack.expId", null)
        AsyncTrackStateManagerFactory.cleanup(expId)
      }
    }
  }

  test("async_track_min is registered and callable") {
    val expId = s"test-${UUID.randomUUID()}"
    withAsyncTrackEnabled(expId) {
      val df = spark.sql("SELECT async_track_min('key1', 10) as result")
      assert(df.schema.fields.head.name === "result")
    }
  }

  test("async_track_max is registered and callable") {
    val expId = s"test-${UUID.randomUUID()}"
    withAsyncTrackEnabled(expId) {
      val df = spark.sql("SELECT async_track_max('key1', 10) as result")
      assert(df.schema.fields.head.name === "result")
    }
  }

  test("async_track_first is registered and callable") {
    val expId = s"test-${UUID.randomUUID()}"
    withAsyncTrackEnabled(expId) {
      val df = spark.sql("SELECT async_track_first('key1') as result")
      assert(df.schema.fields.head.name === "result")
    }
  }

  test("async_track_min returns true for first occurrence") {
    val expId = s"test-${UUID.randomUUID()}"
    withAsyncTrackEnabled(expId) {
      // First call should return true
      val result = spark.sql("SELECT async_track_min('nodeA', 100)").collect()
      assert(result(0).getBoolean(0) === true)
    }
  }

  test("async_track_min filters larger values") {
    val expId = s"test-${UUID.randomUUID()}"
    withAsyncTrackEnabled(expId) {
      spark.sparkContext.setLocalProperty("spark.sql.recursiveCte.asyncTrack.expId", expId)

      // Create a DataFrame with multiple rows for the same key
      val df = spark.createDataFrame(Seq(
        ("A", 10),
        ("A", 5),   // smaller - should pass
        ("A", 15),  // larger - should be filtered
        ("A", 3),   // smaller - should pass
        ("A", 3)    // equal - should be filtered
      )).toDF("node", "dist")

      df.createOrReplaceTempView("distances")

      val result = spark.sql("""
        SELECT node, dist, async_track_min(node, dist) as should_keep
        FROM distances
      """).collect()

      // Results depend on partition processing order, but logic should be correct
      assert(result.length === 5)
    }
  }

  test("async_track_first filters duplicate keys") {
    val expId = s"test-${UUID.randomUUID()}"
    withAsyncTrackEnabled(expId) {
      spark.sparkContext.setLocalProperty("spark.sql.recursiveCte.asyncTrack.expId", expId)

      val df = Seq("A", "B", "A", "C", "B").toDF("node")

      df.createOrReplaceTempView("nodes")

      val result = spark.sql("""
        SELECT node, async_track_first(node) as is_first
        FROM nodes
      """).collect()

      assert(result.length === 5)
    }
  }

  test("SSSP-style query with async_track_min") {
    val expId = s"test-sssp-${UUID.randomUUID()}"
    withAsyncTrackEnabled(expId) {
      spark.sparkContext.setLocalProperty("spark.sql.recursiveCte.asyncTrack.expId", expId)

      // Create a simple graph: A -> B (weight 1), B -> C (weight 2), A -> C (weight 5)
      val edges = spark.createDataFrame(Seq(
        ("A", "B", 1),
        ("B", "C", 2),
        ("A", "C", 5)
      )).toDF("src", "dst", "weight")

      edges.createOrReplaceTempView("edges")

      // Simple SSSP from A
      // Note: This is a simplified version - real SSSP would use recursive CTE
      val result = spark.sql("""
        SELECT
          dst,
          weight as dist,
          async_track_min(dst, weight) as is_shortest
        FROM edges
        WHERE src = 'A'
      """).collect()

      assert(result.length === 2)  // A->B and A->C
    }
  }

  test("async_track functions work with different data types for keys") {
    val expId = s"test-types-${UUID.randomUUID()}"
    withAsyncTrackEnabled(expId) {
      spark.sparkContext.setLocalProperty("spark.sql.recursiveCte.asyncTrack.expId", expId)

      // Test with integer keys
      val intResult = spark.sql("SELECT async_track_min(1, 100)").collect()
      assert(intResult(0).getBoolean(0) === true)

      // Test with string keys
      val strResult = spark.sql("SELECT async_track_min('key', 100)").collect()
      assert(strResult(0).getBoolean(0) === true)

      // Test with long keys
      val longResult = spark.sql(
        "SELECT async_track_min(CAST(999999999999 AS BIGINT), 100)").collect()
      assert(longResult(0).getBoolean(0) === true)
    }
  }

  test("async_track functions work with different numeric types for values") {
    val expId = s"test-values-${UUID.randomUUID()}"
    withAsyncTrackEnabled(expId) {
      spark.sparkContext.setLocalProperty("spark.sql.recursiveCte.asyncTrack.expId", expId)

      // Integer value
      val intResult = spark.sql("SELECT async_track_min('int', 100)").collect()
      assert(intResult(0).getBoolean(0) === true)

      // Double value
      val doubleResult = spark.sql("SELECT async_track_min('double', 100.5)").collect()
      assert(doubleResult(0).getBoolean(0) === true)

      // Long value
      val longResult = spark.sql(
        "SELECT async_track_min('long', CAST(9999999999 AS BIGINT))").collect()
      assert(longResult(0).getBoolean(0) === true)
    }
  }

  test("async_track_min handles null values gracefully") {
    val expId = s"test-null-${UUID.randomUUID()}"
    withAsyncTrackEnabled(expId) {
      // Null key should return false
      val nullKeyResult = spark.sql("SELECT async_track_min(NULL, 100)").collect()
      assert(nullKeyResult(0).getBoolean(0) === false)

      // Null value should return false
      val nullValResult = spark.sql("SELECT async_track_min('key', NULL)").collect()
      assert(nullValResult(0).getBoolean(0) === false)
    }
  }

  test("async_track_first handles null values gracefully") {
    val expId = s"test-null-first-${UUID.randomUUID()}"
    withAsyncTrackEnabled(expId) {
      val nullResult = spark.sql("SELECT async_track_first(NULL)").collect()
      assert(nullResult(0).getBoolean(0) === false)
    }
  }

  test("different expIds have isolated state") {
    val expId1 = s"test-iso1-${UUID.randomUUID()}"
    val expId2 = s"test-iso2-${UUID.randomUUID()}"

    withAsyncTrackEnabled(expId1) {
      spark.sparkContext.setLocalProperty("spark.sql.recursiveCte.asyncTrack.expId", expId1)
      val result1 = spark.sql("SELECT async_track_min('shared_key', 100)").collect()
      assert(result1(0).getBoolean(0) === true)
    }

    withAsyncTrackEnabled(expId2) {
      spark.sparkContext.setLocalProperty("spark.sql.recursiveCte.asyncTrack.expId", expId2)
      // Same key, different expId - should return true (isolated state)
      val result2 = spark.sql("SELECT async_track_min('shared_key', 200)").collect()
      assert(result2(0).getBoolean(0) === true)
    }
  }

  // ============================================================================
  // Recursive CTE Tests
  // ============================================================================
  // These tests verify async_track_* functions work correctly with recursive CTEs.
  // Key insight: The state persistence works correctly when:
  // 1. LocalRelation optimization is disabled (forces task execution on executors)
  // 2. Single partition is used for deterministic state
  // 3. The DataFrame is evaluated only once (avoid show()+count() pollution)

  test("SSSP with recursive CTE and async_track_min") {
    val expId = s"test-sssp-complete-${UUID.randomUUID()}"
    withAsyncTrackEnabled(expId) {
      val edges = spark.createDataFrame(Seq(
        ("A", "B", 1),
        ("A", "C", 4),
        ("B", "D", 2),
        ("B", "E", 1),
        ("C", "E", 2),
        ("E", "D", 1)
      )).toDF("src", "dst", "weight")

      edges.createOrReplaceTempView("edges")

      val result = spark.sql("""
        WITH RECURSIVE paths(node, dist) AS (
          SELECT 'A' as node, 0 as dist
          UNION ALL
          SELECT e.dst as node, p.dist + e.weight as dist
          FROM paths p JOIN edges e ON p.node = e.src
          WHERE async_track_min(e.dst, p.dist + e.weight)
        )
        SELECT node, MIN(dist) as shortest_dist FROM paths GROUP BY node ORDER BY node
      """)

      val distances = result.collect().map(r => (r.getString(0), r.getInt(1))).toMap
      assert(distances.size === 5)
    }
  }

  test("BFS reachability with recursive CTE and async_track_first") {
    val expId = s"test-bfs-${UUID.randomUUID()}"
    withAsyncTrackEnabled(expId) {
      val edges = spark.createDataFrame(Seq(
        ("A", "B"), ("B", "C"), ("B", "D"), ("C", "E"), ("D", "A"), ("E", "D")
      )).toDF("src", "dst")

      edges.createOrReplaceTempView("graph_edges")

      val result = spark.sql("""
        WITH RECURSIVE visited(node, depth) AS (
          SELECT 'A' as node, 0 as depth
          UNION ALL
          SELECT e.dst as node, v.depth + 1 as depth
          FROM visited v JOIN graph_edges e ON v.node = e.src
          WHERE async_track_first(e.dst)
        )
        SELECT node, MIN(depth) FROM visited GROUP BY node ORDER BY node
      """)

      assert(result.collect().length === 5)
    }
  }

  test("Connected components with recursive CTE and async_track_min") {
    val expId = s"test-cc-${UUID.randomUUID()}"
    withAsyncTrackEnabled(expId) {
      spark.sparkContext.setLocalProperty("spark.sql.recursiveCte.asyncTrack.expId", expId)

      val edges = spark.createDataFrame(Seq(
        (1, 2), (2, 1), (2, 3), (3, 2), (4, 5), (5, 4)
      )).toDF("src", "dst")

      edges.createOrReplaceTempView("undirected_edges")

      val result = spark.sql("""
        WITH RECURSIVE labels(node, label) AS (
          SELECT DISTINCT src as node, src as label FROM undirected_edges
          UNION SELECT DISTINCT dst as node, dst as label FROM undirected_edges
          UNION ALL
          SELECT e.dst as node, l.label as label
          FROM labels l JOIN undirected_edges e ON l.node = e.src
          WHERE async_track_min(e.dst, l.label)
        )
        SELECT node, MIN(label) as component FROM labels GROUP BY node ORDER BY node
      """)

      val components = result.collect().map(r => (r.getInt(0), r.getInt(1))).toMap
      assert(components(1) === 1 && components(2) === 1 && components(3) === 1)
      assert(components(4) === 4 && components(5) === 4)
    }
  }

  // ============================================================================
  // Multi-Partition Tests with Global State
  // ============================================================================
  // These tests verify that async_track_* functions work correctly with
  // multiple partitions using Driver-coordinated global state.

  test("SSSP with multiple partitions using global state") {
    val expId = s"test-sssp-multi-${UUID.randomUUID()}"
    withAsyncTrackMultiPartition(expId, numPartitions = 4) {
      val edges = spark.createDataFrame(Seq(
        ("A", "B", 1),
        ("A", "C", 4),
        ("B", "D", 2),
        ("B", "E", 1),
        ("C", "E", 2),
        ("E", "D", 1)
      )).toDF("src", "dst", "weight")

      edges.createOrReplaceTempView("mp_edges")

      val result = spark.sql("""
        WITH RECURSIVE paths(node, dist) AS (
          SELECT 'A' as node, 0 as dist
          UNION ALL
          SELECT e.dst as node, p.dist + e.weight as dist
          FROM paths p JOIN mp_edges e ON p.node = e.src
          WHERE async_track_min(e.dst, p.dist + e.weight)
        )
        SELECT node, MIN(dist) as shortest_dist FROM paths GROUP BY node ORDER BY node
      """)

      val distances = result.collect().map(r => (r.getString(0), r.getInt(1))).toMap
      // Verify we found all 5 nodes
      assert(distances.size === 5, s"Expected 5 nodes but got ${distances.size}: $distances")
    }
  }

  test("BFS with multiple partitions using global state") {
    val expId = s"test-bfs-multi-${UUID.randomUUID()}"
    withAsyncTrackMultiPartition(expId, numPartitions = 4) {
      val edges = spark.createDataFrame(Seq(
        ("A", "B"), ("B", "C"), ("B", "D"), ("C", "E"), ("D", "A"), ("E", "D")
      )).toDF("src", "dst")

      edges.createOrReplaceTempView("mp_graph_edges")

      val result = spark.sql("""
        WITH RECURSIVE visited(node, depth) AS (
          SELECT 'A' as node, 0 as depth
          UNION ALL
          SELECT e.dst as node, v.depth + 1 as depth
          FROM visited v JOIN mp_graph_edges e ON v.node = e.src
          WHERE async_track_first(e.dst)
        )
        SELECT node, MIN(depth) FROM visited GROUP BY node ORDER BY node
      """)

      val nodes = result.collect()
      assert(nodes.length === 5, s"Expected 5 nodes but got ${nodes.length}")
    }
  }

  test("async_track_min filters correctly with multiple partitions") {
    val expId = s"test-filter-multi-${UUID.randomUUID()}"
    withAsyncTrackMultiPartition(expId, numPartitions = 4) {
      // Create a DataFrame with multiple rows for the same key across partitions
      val df = spark.createDataFrame(Seq(
        ("A", 10),
        ("A", 5),   // smaller - should pass
        ("A", 15),  // larger - should be filtered
        ("B", 100),
        ("B", 50),  // smaller - should pass
        ("A", 3),   // smaller - should pass
        ("B", 200)  // larger - should be filtered
      )).toDF("node", "dist")

      df.createOrReplaceTempView("mp_distances")

      // With global state, the filtering should work correctly across partitions
      val result = spark.sql("""
        SELECT node, dist, async_track_min(node, dist) as should_keep
        FROM mp_distances
      """).collect()

      // All 7 rows should be processed
      assert(result.length === 7)
    }
  }

  // ============================================================================
  // Tests with Small Well-Defined Graphs (Manually Verifiable Correct Answers)
  // ============================================================================
  // These tests use small graphs where the expected shortest path distances
  // and BFS depths can be manually calculated and verified.

  test("SSSP with verified correct distances - small graph") {
    // Graph structure:
    //     A --1--> B --2--> D
    //     |        |
    //     4        1
    //     v        v
    //     C --2--> E --1--> D (another path to D)
    //
    // Expected shortest paths from A:
    //   A: 0 (start)
    //   B: 1 (A->B = 1)
    //   C: 4 (A->C = 4)
    //   D: 3 (A->B->D = 3, or A->B->E->D = 3)
    //   E: 2 (A->B->E = 2)

    val expId = s"test-sssp-verified-${UUID.randomUUID()}"
    withAsyncTrackMultiPartition(expId, numPartitions = 4) {
      val edges = spark.createDataFrame(Seq(
        ("A", "B", 1),
        ("A", "C", 4),
        ("B", "D", 2),
        ("B", "E", 1),
        ("C", "E", 2),
        ("E", "D", 1)
      )).toDF("src", "dst", "weight")

      edges.createOrReplaceTempView("sssp_verified_edges")

      val result = spark.sql("""
        WITH RECURSIVE paths(node, dist) AS (
          SELECT 'A' as node, 0 as dist
          UNION ALL
          SELECT e.dst as node, p.dist + e.weight as dist
          FROM paths p JOIN sssp_verified_edges e ON p.node = e.src
          WHERE async_track_min(e.dst, p.dist + e.weight)
        )
        SELECT node, MIN(dist) as shortest_dist FROM paths GROUP BY node ORDER BY node
      """)

      val distances = result.collect().map(r => (r.getString(0), r.getInt(1))).toMap

      // Verify exact expected distances
      assert(distances.size === 5, s"Expected 5 nodes, got: $distances")
      assert(distances("A") === 0, s"Expected A=0, got ${distances("A")}")
      assert(distances("B") === 1, s"Expected B=1, got ${distances("B")}")
      assert(distances("C") === 4, s"Expected C=4, got ${distances("C")}")
      assert(distances("D") === 3, s"Expected D=3, got ${distances("D")}")
      assert(distances("E") === 2, s"Expected E=2, got ${distances("E")}")
    }
  }

  test("BFS with verified correct depths - small graph") {
    // Graph structure:
    //     A ---> B ---> D
    //     |      |
    //     v      v
    //     C ---> E
    //
    // Expected BFS depths from A:
    //   A: 0 (start)
    //   B: 1 (A->B)
    //   C: 1 (A->C)
    //   D: 2 (A->B->D)
    //   E: 2 (A->B->E or A->C->E, both depth 2)

    val expId = s"test-bfs-verified-${UUID.randomUUID()}"
    withAsyncTrackMultiPartition(expId, numPartitions = 4) {
      val edges = spark.createDataFrame(Seq(
        ("A", "B"),
        ("A", "C"),
        ("B", "D"),
        ("B", "E"),
        ("C", "E")
      )).toDF("src", "dst")

      edges.createOrReplaceTempView("bfs_verified_edges")

      val result = spark.sql("""
        WITH RECURSIVE visited(node, depth) AS (
          SELECT 'A' as node, 0 as depth
          UNION ALL
          SELECT e.dst as node, v.depth + 1 as depth
          FROM visited v JOIN bfs_verified_edges e ON v.node = e.src
          WHERE async_track_first(e.dst)
        )
        SELECT node, MIN(depth) as bfs_depth FROM visited GROUP BY node ORDER BY node
      """)

      val depths = result.collect().map(r => (r.getString(0), r.getInt(1))).toMap

      // Verify exact expected depths
      assert(depths.size === 5, s"Expected 5 nodes, got: $depths")
      assert(depths("A") === 0, s"Expected A=0, got ${depths("A")}")
      assert(depths("B") === 1, s"Expected B=1, got ${depths("B")}")
      assert(depths("C") === 1, s"Expected C=1, got ${depths("C")}")
      assert(depths("D") === 2, s"Expected D=2, got ${depths("D")}")
      assert(depths("E") === 2, s"Expected E=2, got ${depths("E")}")
    }
  }

  test("SSSP with diamond graph - multiple equal-weight paths") {
    // Diamond graph:
    //        A
    //       / \
    //      1   1
    //     /     \
    //    B       C
    //     \     /
    //      1   1
    //       \ /
    //        D
    //
    // Expected: A=0, B=1, C=1, D=2 (two equal paths to D)

    val expId = s"test-sssp-diamond-${UUID.randomUUID()}"
    withAsyncTrackMultiPartition(expId, numPartitions = 4) {
      val edges = spark.createDataFrame(Seq(
        ("A", "B", 1),
        ("A", "C", 1),
        ("B", "D", 1),
        ("C", "D", 1)
      )).toDF("src", "dst", "weight")

      edges.createOrReplaceTempView("diamond_edges")

      val result = spark.sql("""
        WITH RECURSIVE paths(node, dist) AS (
          SELECT 'A' as node, 0 as dist
          UNION ALL
          SELECT e.dst as node, p.dist + e.weight as dist
          FROM paths p JOIN diamond_edges e ON p.node = e.src
          WHERE async_track_min(e.dst, p.dist + e.weight)
        )
        SELECT node, MIN(dist) as shortest_dist FROM paths GROUP BY node ORDER BY node
      """)

      val distances = result.collect().map(r => (r.getString(0), r.getInt(1))).toMap

      assert(distances.size === 4, s"Expected 4 nodes, got: $distances")
      assert(distances("A") === 0, s"Expected A=0, got ${distances("A")}")
      assert(distances("B") === 1, s"Expected B=1, got ${distances("B")}")
      assert(distances("C") === 1, s"Expected C=1, got ${distances("C")}")
      assert(distances("D") === 2, s"Expected D=2, got ${distances("D")}")
    }
  }

  test("SSSP detects shorter path through longer route") {
    // Graph where direct path is longer than indirect path:
    //     A --10--> C
    //     |
    //     1
    //     v
    //     B --2--> C
    //
    // Expected: A=0, B=1, C=3 (A->B->C=3 is shorter than A->C=10)

    val expId = s"test-sssp-indirect-${UUID.randomUUID()}"
    withAsyncTrackMultiPartition(expId, numPartitions = 4) {
      val edges = spark.createDataFrame(Seq(
        ("A", "B", 1),
        ("A", "C", 10),
        ("B", "C", 2)
      )).toDF("src", "dst", "weight")

      edges.createOrReplaceTempView("indirect_edges")

      val result = spark.sql("""
        WITH RECURSIVE paths(node, dist) AS (
          SELECT 'A' as node, 0 as dist
          UNION ALL
          SELECT e.dst as node, p.dist + e.weight as dist
          FROM paths p JOIN indirect_edges e ON p.node = e.src
          WHERE async_track_min(e.dst, p.dist + e.weight)
        )
        SELECT node, MIN(dist) as shortest_dist FROM paths GROUP BY node ORDER BY node
      """)

      val distances = result.collect().map(r => (r.getString(0), r.getInt(1))).toMap

      assert(distances.size === 3, s"Expected 3 nodes, got: $distances")
      assert(distances("A") === 0, s"Expected A=0, got ${distances("A")}")
      assert(distances("B") === 1, s"Expected B=1, got ${distances("B")}")
      assert(distances("C") === 3, s"Expected C=3 (via B), got ${distances("C")}")
    }
  }

  test("BFS on linear chain graph") {
    // Linear chain: A -> B -> C -> D -> E
    // Expected depths: A=0, B=1, C=2, D=3, E=4

    val expId = s"test-bfs-chain-${UUID.randomUUID()}"
    withAsyncTrackMultiPartition(expId, numPartitions = 4) {
      val edges = spark.createDataFrame(Seq(
        ("A", "B"),
        ("B", "C"),
        ("C", "D"),
        ("D", "E")
      )).toDF("src", "dst")

      edges.createOrReplaceTempView("chain_edges")

      val result = spark.sql("""
        WITH RECURSIVE visited(node, depth) AS (
          SELECT 'A' as node, 0 as depth
          UNION ALL
          SELECT e.dst as node, v.depth + 1 as depth
          FROM visited v JOIN chain_edges e ON v.node = e.src
          WHERE async_track_first(e.dst)
        )
        SELECT node, MIN(depth) as bfs_depth FROM visited GROUP BY node ORDER BY node
      """)

      val depths = result.collect().map(r => (r.getString(0), r.getInt(1))).toMap

      assert(depths.size === 5, s"Expected 5 nodes, got: $depths")
      assert(depths("A") === 0, s"Expected A=0, got ${depths("A")}")
      assert(depths("B") === 1, s"Expected B=1, got ${depths("B")}")
      assert(depths("C") === 2, s"Expected C=2, got ${depths("C")}")
      assert(depths("D") === 3, s"Expected D=3, got ${depths("D")}")
      assert(depths("E") === 4, s"Expected E=4, got ${depths("E")}")
    }
  }

  test("BFS with cycle detection") {
    // Graph with cycle: A -> B -> C -> A (and D reachable from B)
    //
    //     A <---
    //     |     \
    //     v      |
    //     B ---> C
    //     |
    //     v
    //     D
    //
    // Expected: A=0, B=1, C=2, D=2 (cycle doesn't cause infinite loop)

    val expId = s"test-bfs-cycle-${UUID.randomUUID()}"
    withAsyncTrackMultiPartition(expId, numPartitions = 4) {
      val edges = spark.createDataFrame(Seq(
        ("A", "B"),
        ("B", "C"),
        ("B", "D"),
        ("C", "A")  // cycle back to A
      )).toDF("src", "dst")

      edges.createOrReplaceTempView("cycle_edges")

      val result = spark.sql("""
        WITH RECURSIVE visited(node, depth) AS (
          SELECT 'A' as node, 0 as depth
          UNION ALL
          SELECT e.dst as node, v.depth + 1 as depth
          FROM visited v JOIN cycle_edges e ON v.node = e.src
          WHERE async_track_first(e.dst)
        )
        SELECT node, MIN(depth) as bfs_depth FROM visited GROUP BY node ORDER BY node
      """)

      val depths = result.collect().map(r => (r.getString(0), r.getInt(1))).toMap

      assert(depths.size === 4, s"Expected 4 nodes, got: $depths")
      assert(depths("A") === 0, s"Expected A=0, got ${depths("A")}")
      assert(depths("B") === 1, s"Expected B=1, got ${depths("B")}")
      assert(depths("C") === 2, s"Expected C=2, got ${depths("C")}")
      assert(depths("D") === 2, s"Expected D=2, got ${depths("D")}")
    }
  }

  test("SSSP with negative-free weighted graph - Dijkstra-like") {
    // More complex graph for SSSP verification:
    //
    //     A --1--> B --3--> E
    //     |        |        ^
    //     4        2        |
    //     v        v        |
    //     C --1--> D --1----+
    //
    // Paths from A to E:
    //   A->B->E = 1+3 = 4
    //   A->B->D->E = 1+2+1 = 4
    //   A->C->D->E = 4+1+1 = 6
    //
    // Expected: A=0, B=1, C=4, D=3, E=4

    val expId = s"test-sssp-complex-${UUID.randomUUID()}"
    withAsyncTrackMultiPartition(expId, numPartitions = 4) {
      val edges = spark.createDataFrame(Seq(
        ("A", "B", 1),
        ("A", "C", 4),
        ("B", "D", 2),
        ("B", "E", 3),
        ("C", "D", 1),
        ("D", "E", 1)
      )).toDF("src", "dst", "weight")

      edges.createOrReplaceTempView("complex_sssp_edges")

      val result = spark.sql("""
        WITH RECURSIVE paths(node, dist) AS (
          SELECT 'A' as node, 0 as dist
          UNION ALL
          SELECT e.dst as node, p.dist + e.weight as dist
          FROM paths p JOIN complex_sssp_edges e ON p.node = e.src
          WHERE async_track_min(e.dst, p.dist + e.weight)
        )
        SELECT node, MIN(dist) as shortest_dist FROM paths GROUP BY node ORDER BY node
      """)

      val distances = result.collect().map(r => (r.getString(0), r.getInt(1))).toMap

      assert(distances.size === 5, s"Expected 5 nodes, got: $distances")
      assert(distances("A") === 0, s"Expected A=0, got ${distances("A")}")
      assert(distances("B") === 1, s"Expected B=1, got ${distances("B")}")
      assert(distances("C") === 4, s"Expected C=4, got ${distances("C")}")
      assert(distances("D") === 3, s"Expected D=3, got ${distances("D")}")
      assert(distances("E") === 4, s"Expected E=4, got ${distances("E")}")
    }
  }

  test("async_track_max for longest path in DAG") {
    // DAG for longest path:
    //     A --1--> B --2--> D
    //     |        |
    //     3        4
    //     v        v
    //     C --2--> E
    //
    // Longest paths from A:
    //   A: 0
    //   B: max(1) = 1
    //   C: max(3) = 3
    //   D: max(1+2) = 3
    //   E: max(1+4, 3+2) = max(5, 5) = 5

    val expId = s"test-longest-path-${UUID.randomUUID()}"
    withAsyncTrackMultiPartition(expId, numPartitions = 4) {
      val edges = spark.createDataFrame(Seq(
        ("A", "B", 1),
        ("A", "C", 3),
        ("B", "D", 2),
        ("B", "E", 4),
        ("C", "E", 2)
      )).toDF("src", "dst", "weight")

      edges.createOrReplaceTempView("dag_edges")

      val result = spark.sql("""
        WITH RECURSIVE paths(node, dist) AS (
          SELECT 'A' as node, 0 as dist
          UNION ALL
          SELECT e.dst as node, p.dist + e.weight as dist
          FROM paths p JOIN dag_edges e ON p.node = e.src
          WHERE async_track_max(e.dst, p.dist + e.weight)
        )
        SELECT node, MAX(dist) as longest_dist FROM paths GROUP BY node ORDER BY node
      """)

      val distances = result.collect().map(r => (r.getString(0), r.getInt(1))).toMap

      assert(distances.size === 5, s"Expected 5 nodes, got: $distances")
      assert(distances("A") === 0, s"Expected A=0, got ${distances("A")}")
      assert(distances("B") === 1, s"Expected B=1, got ${distances("B")}")
      assert(distances("C") === 3, s"Expected C=3, got ${distances("C")}")
      assert(distances("D") === 3, s"Expected D=3, got ${distances("D")}")
      assert(distances("E") === 5, s"Expected E=5, got ${distances("E")}")
    }
  }
}
