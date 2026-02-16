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
 * Debug tests to understand state persistence issues in recursive CTEs.
 */
class AsyncTrackDebugTest extends QueryTest with SharedSparkSession {
  import testImplicits._

  private def withAsyncTrackEnabled(expId: String)(f: => Unit): Unit = {
    withSQLConf(
      SQLConf.ASYNC_TRACK_ENABLED.key -> "true",
      "spark.sql.recursiveCte.asyncTrack.expId" -> expId,
      // Disable LocalRelation optimization to force task execution
      SQLConf.CTE_RECURSION_ANCHOR_ROWS_LIMIT_TO_CONVERT_TO_LOCAL_RELATION.key -> "0"
    ) {
      try {
        // Set local property on SparkContext (propagates to TaskContext)
        spark.sparkContext.setLocalProperty("spark.sql.recursiveCte.asyncTrack.expId", expId)
        f
      } finally {
        spark.sparkContext.setLocalProperty("spark.sql.recursiveCte.asyncTrack.expId", null)
        AsyncTrackStateManagerFactory.cleanup(expId)
      }
    }
  }

  test("Debug: verify Factory caching across multiple SQL calls") {
    val expId = s"debug-cache-${UUID.randomUUID()}"
    withAsyncTrackEnabled(expId) {
      // First call - should create new manager and return true
      val r1 = spark.sql("SELECT async_track_min('key1', 100)").collect()
      println(s"First call async_track_min('key1', 100): ${r1(0).getBoolean(0)}")
      assert(r1(0).getBoolean(0) === true, "First call should return true")

      // Second call with same key, larger value - should return false (100 < 200)
      val r2 = spark.sql("SELECT async_track_min('key1', 200)").collect()
      println(s"Second call async_track_min('key1', 200): ${r2(0).getBoolean(0)}")
      // Note: If this returns true, state was NOT persisted between SQL calls

      // Third call with smaller value - should return true (50 < 100)
      val r3 = spark.sql("SELECT async_track_min('key1', 50)").collect()
      println(s"Third call async_track_min('key1', 50): ${r3(0).getBoolean(0)}")

      // Print Factory stats
      val stats = AsyncTrackStateManagerFactory.getStats
      println(s"Factory stats: $stats")
    }
  }

  test("Debug: simple recursive CTE with detailed output") {
    val expId = s"debug-cte-${UUID.randomUUID()}"
    withAsyncTrackEnabled(expId) {
      // Simple 2-node graph: A -> B
      val edges = Seq(("A", "B", 1)).toDF("src", "dst", "weight")
      edges.createOrReplaceTempView("simple_edges")

      println("\n=== Debug: Simple Recursive CTE ===")
      println(s"expId: $expId")

      // First, test without async_track_min to verify recursive CTE works
      println("\n--- Test 1: Recursive CTE without async_track_min ---")
      val baseline = spark.sql("""
        WITH RECURSIVE paths(node, dist, depth) AS (
          SELECT 'A' as node, 0 as dist, 0 as depth
          UNION ALL
          SELECT e.dst, p.dist + e.weight, p.depth + 1
          FROM paths p JOIN simple_edges e ON p.node = e.src
          WHERE p.depth < 2
        )
        SELECT * FROM paths ORDER BY depth
      """)
      baseline.show()
      println(s"Baseline count: ${baseline.count()}")

      // Now test with async_track_min
      println("\n--- Test 2: Recursive CTE with async_track_min ---")
      val result = spark.sql("""
        WITH RECURSIVE paths(node, dist) AS (
          SELECT 'A' as node, 0 as dist
          UNION ALL
          SELECT e.dst, p.dist + e.weight
          FROM paths p JOIN simple_edges e ON p.node = e.src
          WHERE async_track_min(e.dst, p.dist + e.weight)
        )
        SELECT * FROM paths
      """)
      result.show()
      println(s"Result count: ${result.count()}")

      // Factory stats
      val stats = AsyncTrackStateManagerFactory.getStats
      println(s"Factory stats: $stats")
    }
  }

  test("Debug: check if state persists in single partition mode") {
    val expId = s"debug-single-${UUID.randomUUID()}"

    withSQLConf(
      SQLConf.ASYNC_TRACK_ENABLED.key -> "true",
      SQLConf.CTE_RECURSION_ANCHOR_ROWS_LIMIT_TO_CONVERT_TO_LOCAL_RELATION.key -> "0",
      "spark.sql.shuffle.partitions" -> "1"  // Force single partition
    ) {
      spark.sparkContext.setLocalProperty("spark.sql.recursiveCte.asyncTrack.expId", expId)

      try {
        val edges = Seq(
          ("A", "B", 1),
          ("B", "C", 1)
        ).toDF("src", "dst", "weight")
        edges.createOrReplaceTempView("chain_edges")

        println("\n=== Debug: Single Partition Mode ===")

        val result = spark.sql("""
          WITH RECURSIVE paths(node, dist) AS (
            SELECT 'A' as node, 0 as dist
            UNION ALL
            SELECT e.dst, p.dist + e.weight
            FROM paths p JOIN chain_edges e ON p.node = e.src
            WHERE async_track_min(e.dst, p.dist + e.weight)
          )
          SELECT * FROM paths ORDER BY dist
        """)
        result.show()
        println(s"Result count: ${result.count()}")
        println(s"Expected: 3 (A, B, C)")

        val stats = AsyncTrackStateManagerFactory.getStats
        println(s"Factory stats: $stats")

      } finally {
        spark.sparkContext.setLocalProperty("spark.sql.recursiveCte.asyncTrack.expId", null)
        AsyncTrackStateManagerFactory.cleanup(expId)
      }
    }
  }

  test("Debug: single evaluation - collect only once") {
    val expId = s"debug-collect-once-${UUID.randomUUID()}"

    withSQLConf(
      SQLConf.ASYNC_TRACK_ENABLED.key -> "true",
      SQLConf.CTE_RECURSION_ANCHOR_ROWS_LIMIT_TO_CONVERT_TO_LOCAL_RELATION.key -> "0",
      "spark.sql.shuffle.partitions" -> "1"
    ) {
      spark.sparkContext.setLocalProperty("spark.sql.recursiveCte.asyncTrack.expId", expId)

      try {
        val edges = Seq(
          ("A", "B", 1),
          ("B", "C", 1),
          ("C", "D", 1)
        ).toDF("src", "dst", "weight")
        edges.createOrReplaceTempView("chain_edges_2")

        println("\n=== Debug: Single Evaluation (collect once) ===")

        val result = spark.sql("""
          WITH RECURSIVE paths(node, dist) AS (
            SELECT 'A' as node, 0 as dist
            UNION ALL
            SELECT e.dst, p.dist + e.weight
            FROM paths p JOIN chain_edges_2 e ON p.node = e.src
            WHERE async_track_min(e.dst, p.dist + e.weight)
          )
          SELECT * FROM paths ORDER BY dist
        """)

        // IMPORTANT: Only call collect() ONCE to avoid state pollution
        val collected = result.collect()
        println(s"Collected rows:")
        collected.foreach(row => println(s"  ${row.getString(0)}, ${row.getInt(1)}"))
        println(s"Total count: ${collected.length}")
        println(s"Expected: 4 (A:0, B:1, C:2, D:3)")

        val stats = AsyncTrackStateManagerFactory.getStats
        println(s"Factory stats: $stats")

        // The test should pass if all 4 nodes are found
        assert(collected.length == 4, s"Expected 4 rows but got ${collected.length}")

      } finally {
        spark.sparkContext.setLocalProperty("spark.sql.recursiveCte.asyncTrack.expId", null)
        AsyncTrackStateManagerFactory.cleanup(expId)
      }
    }
  }

  test("Debug: SSSP with single collect") {
    val expId = s"debug-sssp-${UUID.randomUUID()}"

    withSQLConf(
      SQLConf.ASYNC_TRACK_ENABLED.key -> "true",
      SQLConf.CTE_RECURSION_ANCHOR_ROWS_LIMIT_TO_CONVERT_TO_LOCAL_RELATION.key -> "0",
      "spark.sql.shuffle.partitions" -> "1"
    ) {
      spark.sparkContext.setLocalProperty("spark.sql.recursiveCte.asyncTrack.expId", expId)

      try {
        // Graph with multiple paths
        val edges = Seq(
          ("A", "B", 1),
          ("A", "C", 4),
          ("B", "D", 2),
          ("B", "E", 1),
          ("C", "E", 2),
          ("E", "D", 1)
        ).toDF("src", "dst", "weight")
        edges.createOrReplaceTempView("sssp_edges")

        println("\n=== Debug: SSSP with single collect ===")

        val result = spark.sql("""
          WITH RECURSIVE paths(node, dist) AS (
            SELECT 'A' as node, 0 as dist
            UNION ALL
            SELECT e.dst, p.dist + e.weight
            FROM paths p JOIN sssp_edges e ON p.node = e.src
            WHERE async_track_min(e.dst, p.dist + e.weight)
          )
          SELECT node, MIN(dist) as shortest_dist
          FROM paths
          GROUP BY node
          ORDER BY node
        """)

        val collected = result.collect()
        println(s"SSSP results:")
        collected.foreach(row => println(s"  ${row.getString(0)}: ${row.getInt(1)}"))

        val distances = collected.map(r => (r.getString(0), r.getInt(1))).toMap
        println(s"Expected distances: A:0, B:1, C:4, D:3, E:2")
        println(s"Actual: $distances")

        val stats = AsyncTrackStateManagerFactory.getStats
        println(s"Factory stats: $stats")

        // Should have 5 nodes
        assert(distances.size == 5, s"Expected 5 nodes but got ${distances.size}")

      } finally {
        spark.sparkContext.setLocalProperty("spark.sql.recursiveCte.asyncTrack.expId", null)
        AsyncTrackStateManagerFactory.cleanup(expId)
      }
    }
  }
}
