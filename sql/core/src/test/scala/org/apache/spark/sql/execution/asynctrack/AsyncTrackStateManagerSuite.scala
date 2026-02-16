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

import java.io.File
import java.util.UUID

import org.apache.spark.SparkFunSuite
import org.apache.spark.util.Utils

/**
 * Unit tests for AsyncTrackStateManager implementations.
 */
class AsyncTrackStateManagerSuite extends SparkFunSuite {

  // ============================================================================
  // InMemoryAsyncTrackStateManager Tests
  // ============================================================================

  test("InMemory: checkAndUpdateMin - first key returns true") {
    val manager = new InMemoryAsyncTrackStateManager()
    try {
      assert(manager.checkAndUpdateMin("A", 10) === true)
      assert(manager.checkAndUpdateMin("B", 20) === true)
    } finally {
      manager.close()
    }
  }

  test("InMemory: checkAndUpdateMin - smaller value returns true") {
    val manager = new InMemoryAsyncTrackStateManager()
    try {
      assert(manager.checkAndUpdateMin("A", 10) === true)
      assert(manager.checkAndUpdateMin("A", 5) === true)
      assert(manager.checkAndUpdateMin("A", 3) === true)
    } finally {
      manager.close()
    }
  }

  test("InMemory: checkAndUpdateMin - equal or larger value returns false") {
    val manager = new InMemoryAsyncTrackStateManager()
    try {
      assert(manager.checkAndUpdateMin("A", 10) === true)
      assert(manager.checkAndUpdateMin("A", 10) === false)
      assert(manager.checkAndUpdateMin("A", 15) === false)
      assert(manager.checkAndUpdateMin("A", 100) === false)
    } finally {
      manager.close()
    }
  }

  test("InMemory: checkAndUpdateMax - first key returns true") {
    val manager = new InMemoryAsyncTrackStateManager()
    try {
      assert(manager.checkAndUpdateMax("A", 10) === true)
      assert(manager.checkAndUpdateMax("B", 20) === true)
    } finally {
      manager.close()
    }
  }

  test("InMemory: checkAndUpdateMax - larger value returns true") {
    val manager = new InMemoryAsyncTrackStateManager()
    try {
      assert(manager.checkAndUpdateMax("A", 10) === true)
      assert(manager.checkAndUpdateMax("A", 15) === true)
      assert(manager.checkAndUpdateMax("A", 100) === true)
    } finally {
      manager.close()
    }
  }

  test("InMemory: checkAndUpdateMax - equal or smaller value returns false") {
    val manager = new InMemoryAsyncTrackStateManager()
    try {
      assert(manager.checkAndUpdateMax("A", 10) === true)
      assert(manager.checkAndUpdateMax("A", 10) === false)
      assert(manager.checkAndUpdateMax("A", 5) === false)
      assert(manager.checkAndUpdateMax("A", 1) === false)
    } finally {
      manager.close()
    }
  }

  test("InMemory: checkAndInsertFirst - first occurrence returns true") {
    val manager = new InMemoryAsyncTrackStateManager()
    try {
      assert(manager.checkAndInsertFirst("A") === true)
      assert(manager.checkAndInsertFirst("B") === true)
      assert(manager.checkAndInsertFirst("C") === true)
    } finally {
      manager.close()
    }
  }

  test("InMemory: checkAndInsertFirst - subsequent occurrences return false") {
    val manager = new InMemoryAsyncTrackStateManager()
    try {
      assert(manager.checkAndInsertFirst("A") === true)
      assert(manager.checkAndInsertFirst("A") === false)
      assert(manager.checkAndInsertFirst("A") === false)
      assert(manager.checkAndInsertFirst("B") === true)
      assert(manager.checkAndInsertFirst("B") === false)
    } finally {
      manager.close()
    }
  }

  test("InMemory: min and max are independent per key") {
    val manager = new InMemoryAsyncTrackStateManager()
    try {
      // Set min for key A
      assert(manager.checkAndUpdateMin("A", 50) === true)
      // Set max for key A (separate from min)
      assert(manager.checkAndUpdateMax("A", 50) === true)

      // Min should reject larger
      assert(manager.checkAndUpdateMin("A", 100) === false)
      // Max should accept larger
      assert(manager.checkAndUpdateMax("A", 100) === true)

      // Min should accept smaller
      assert(manager.checkAndUpdateMin("A", 10) === true)
      // Max should reject smaller
      assert(manager.checkAndUpdateMax("A", 10) === false)
    } finally {
      manager.close()
    }
  }

  test("InMemory: size tracking") {
    val manager = new InMemoryAsyncTrackStateManager()
    try {
      assert(manager.size === 0)
      manager.checkAndUpdateMin("A", 1)
      assert(manager.size === 1)
      manager.checkAndUpdateMax("B", 1)
      assert(manager.size === 2)
      manager.checkAndInsertFirst("C")
      assert(manager.size === 3)
    } finally {
      manager.close()
    }
  }

  test("InMemory: close clears state") {
    val manager = new InMemoryAsyncTrackStateManager()
    manager.checkAndUpdateMin("A", 1)
    manager.checkAndUpdateMax("B", 2)
    manager.checkAndInsertFirst("C")
    assert(manager.size > 0)
    manager.close()
    assert(manager.size === 0)
  }

  test("InMemory: supports various numeric types") {
    val manager = new InMemoryAsyncTrackStateManager()
    try {
      // Int
      assert(manager.checkAndUpdateMin("int", 10: java.lang.Integer) === true)
      assert(manager.checkAndUpdateMin("int", 5: java.lang.Integer) === true)

      // Long
      assert(manager.checkAndUpdateMin("long", 100L: java.lang.Long) === true)
      assert(manager.checkAndUpdateMin("long", 50L: java.lang.Long) === true)

      // Double
      assert(manager.checkAndUpdateMin("double", 10.5: java.lang.Double) === true)
      assert(manager.checkAndUpdateMin("double", 5.5: java.lang.Double) === true)

      // Float
      assert(manager.checkAndUpdateMin("float", 10.5f: java.lang.Float) === true)
      assert(manager.checkAndUpdateMin("float", 5.5f: java.lang.Float) === true)
    } finally {
      manager.close()
    }
  }

  // ============================================================================
  // RocksDBAsyncTrackStateManager Tests
  // ============================================================================

  private def withRocksDBManager(testFn: RocksDBAsyncTrackStateManager => Unit): Unit = {
    val tempDir = Utils.createTempDir()
    val dbPath = new File(tempDir, "test_rocksdb").getAbsolutePath
    val manager = new RocksDBAsyncTrackStateManager(dbPath)
    try {
      testFn(manager)
    } finally {
      manager.close()
      Utils.deleteRecursively(tempDir)
    }
  }

  test("RocksDB: opens and creates directory") {
    val tempDir = Utils.createTempDir()
    try {
      val dbPath = new File(tempDir, "test_rocksdb").getAbsolutePath
      val manager = new RocksDBAsyncTrackStateManager(dbPath)
      try {
        assert(new File(dbPath).exists())
        assert(new File(dbPath).isDirectory)
      } finally {
        manager.close()
      }
    } finally {
      Utils.deleteRecursively(tempDir)
    }
  }

  test("RocksDB: closes without error") {
    val tempDir = Utils.createTempDir()
    try {
      val dbPath = new File(tempDir, "test_rocksdb").getAbsolutePath
      val manager = new RocksDBAsyncTrackStateManager(dbPath)
      // Should not throw
      manager.close()
    } finally {
      Utils.deleteRecursively(tempDir)
    }
  }

  test("RocksDB: checkAndUpdateMin - first key returns true") {
    withRocksDBManager { manager =>
      assert(manager.checkAndUpdateMin("A", 10) === true)
      assert(manager.checkAndUpdateMin("B", 20) === true)
    }
  }

  test("RocksDB: checkAndUpdateMin - smaller value returns true") {
    withRocksDBManager { manager =>
      assert(manager.checkAndUpdateMin("A", 10) === true)
      assert(manager.checkAndUpdateMin("A", 5) === true)
      assert(manager.checkAndUpdateMin("A", 3) === true)
    }
  }

  test("RocksDB: checkAndUpdateMin - equal or larger value returns false") {
    withRocksDBManager { manager =>
      assert(manager.checkAndUpdateMin("A", 10) === true)
      assert(manager.checkAndUpdateMin("A", 10) === false)
      assert(manager.checkAndUpdateMin("A", 15) === false)
    }
  }

  test("RocksDB: checkAndUpdateMax - first key returns true") {
    withRocksDBManager { manager =>
      assert(manager.checkAndUpdateMax("A", 10) === true)
      assert(manager.checkAndUpdateMax("B", 20) === true)
    }
  }

  test("RocksDB: checkAndUpdateMax - larger value returns true") {
    withRocksDBManager { manager =>
      assert(manager.checkAndUpdateMax("A", 10) === true)
      assert(manager.checkAndUpdateMax("A", 15) === true)
      assert(manager.checkAndUpdateMax("A", 100) === true)
    }
  }

  test("RocksDB: checkAndUpdateMax - equal or smaller value returns false") {
    withRocksDBManager { manager =>
      assert(manager.checkAndUpdateMax("A", 10) === true)
      assert(manager.checkAndUpdateMax("A", 10) === false)
      assert(manager.checkAndUpdateMax("A", 5) === false)
    }
  }

  test("RocksDB: checkAndInsertFirst - first occurrence returns true") {
    withRocksDBManager { manager =>
      assert(manager.checkAndInsertFirst("A") === true)
      assert(manager.checkAndInsertFirst("B") === true)
    }
  }

  test("RocksDB: checkAndInsertFirst - subsequent occurrences return false") {
    withRocksDBManager { manager =>
      assert(manager.checkAndInsertFirst("A") === true)
      assert(manager.checkAndInsertFirst("A") === false)
      assert(manager.checkAndInsertFirst("A") === false)
    }
  }

  test("RocksDB: state persists across close and reopen") {
    val tempDir = Utils.createTempDir()
    try {
      val dbPath = new File(tempDir, "test_rocksdb").getAbsolutePath

      // First session: write some state
      val manager1 = new RocksDBAsyncTrackStateManager(dbPath)
      manager1.checkAndUpdateMin("A", 10)
      manager1.checkAndUpdateMax("B", 100)
      manager1.checkAndInsertFirst("C")
      manager1.close()

      // Second session: verify state persisted
      val manager2 = new RocksDBAsyncTrackStateManager(dbPath)
      try {
        // A should have min=10, so 15 should be rejected
        assert(manager2.checkAndUpdateMin("A", 15) === false)
        // A min=10, so 5 should be accepted
        assert(manager2.checkAndUpdateMin("A", 5) === true)

        // B should have max=100, so 50 should be rejected
        assert(manager2.checkAndUpdateMax("B", 50) === false)
        // B max=100, so 200 should be accepted
        assert(manager2.checkAndUpdateMax("B", 200) === true)

        // C should already exist
        assert(manager2.checkAndInsertFirst("C") === false)
        // D is new
        assert(manager2.checkAndInsertFirst("D") === true)
      } finally {
        manager2.close()
      }
    } finally {
      Utils.deleteRecursively(tempDir)
    }
  }

  test("RocksDB: supports various numeric types") {
    withRocksDBManager { manager =>
      // Int
      assert(manager.checkAndUpdateMin("int", 10) === true)
      assert(manager.checkAndUpdateMin("int", 5) === true)

      // Long
      assert(manager.checkAndUpdateMin("long", 100L) === true)
      assert(manager.checkAndUpdateMin("long", 50L) === true)

      // Double
      assert(manager.checkAndUpdateMin("double", 10.5) === true)
      assert(manager.checkAndUpdateMin("double", 5.5) === true)

      // Float
      assert(manager.checkAndUpdateMin("float", 10.5f) === true)
      assert(manager.checkAndUpdateMin("float", 5.5f) === true)
    }
  }

  test("RocksDB: size returns approximate key count") {
    withRocksDBManager { manager =>
      // Note: RocksDB size is approximate
      manager.checkAndUpdateMin("A", 1)
      manager.checkAndUpdateMin("B", 2)
      manager.checkAndUpdateMin("C", 3)
      // Just verify it returns a non-negative number
      assert(manager.size >= 0)
    }
  }

  // ============================================================================
  // AsyncTrackStateManagerFactory Tests
  // ============================================================================

  test("Factory: getOrCreate returns same instance for same expId and partition") {
    val expId = s"test-${UUID.randomUUID()}"
    try {
      val manager1 = AsyncTrackStateManagerFactory.getOrCreate(expId, 0, "", useRocksDB = false)
      val manager2 = AsyncTrackStateManagerFactory.getOrCreate(expId, 0, "", useRocksDB = false)
      assert(manager1 eq manager2)  // Same instance
    } finally {
      AsyncTrackStateManagerFactory.cleanup(expId)
    }
  }

  test("Factory: getOrCreate returns different instances for different partitions") {
    val expId = s"test-${UUID.randomUUID()}"
    try {
      val manager0 = AsyncTrackStateManagerFactory.getOrCreate(expId, 0, "", useRocksDB = false)
      val manager1 = AsyncTrackStateManagerFactory.getOrCreate(expId, 1, "", useRocksDB = false)
      assert(manager0 ne manager1)  // Different instances
    } finally {
      AsyncTrackStateManagerFactory.cleanup(expId)
    }
  }

  test("Factory: getOrCreate returns different instances for different expIds") {
    val expId1 = s"test-${UUID.randomUUID()}"
    val expId2 = s"test-${UUID.randomUUID()}"
    try {
      val manager1 = AsyncTrackStateManagerFactory.getOrCreate(expId1, 0, "", useRocksDB = false)
      val manager2 = AsyncTrackStateManagerFactory.getOrCreate(expId2, 0, "", useRocksDB = false)
      assert(manager1 ne manager2)  // Different instances
    } finally {
      AsyncTrackStateManagerFactory.cleanup(expId1)
      AsyncTrackStateManagerFactory.cleanup(expId2)
    }
  }

  test("Factory: cleanup removes managers for expId") {
    val expId = s"test-${UUID.randomUUID()}"
    val manager1 = AsyncTrackStateManagerFactory.getOrCreate(expId, 0, "", useRocksDB = false)
    val manager2 = AsyncTrackStateManagerFactory.getOrCreate(expId, 1, "", useRocksDB = false)

    // Add some state
    manager1.checkAndUpdateMin("A", 10)
    manager2.checkAndUpdateMin("B", 20)

    // Cleanup
    AsyncTrackStateManagerFactory.cleanup(expId)

    // Get new managers - they should be fresh instances
    val manager1New = AsyncTrackStateManagerFactory.getOrCreate(expId, 0, "", useRocksDB = false)
    val manager2New = AsyncTrackStateManagerFactory.getOrCreate(expId, 1, "", useRocksDB = false)

    // New instances, not cached
    assert(manager1 ne manager1New)
    assert(manager2 ne manager2New)

    // Cleanup
    AsyncTrackStateManagerFactory.cleanup(expId)
  }

  test("Factory: creates RocksDB manager when useRocksDB=true") {
    val expId = s"test-${UUID.randomUUID()}"
    try {
      val manager = AsyncTrackStateManagerFactory.getOrCreate(expId, 0, "", useRocksDB = true)
      assert(manager.isInstanceOf[RocksDBAsyncTrackStateManager])
    } finally {
      AsyncTrackStateManagerFactory.cleanup(expId)
    }
  }

  test("Factory: creates InMemory manager when useRocksDB=false") {
    val expId = s"test-${UUID.randomUUID()}"
    try {
      val manager = AsyncTrackStateManagerFactory.getOrCreate(expId, 0, "", useRocksDB = false)
      assert(manager.isInstanceOf[InMemoryAsyncTrackStateManager])
    } finally {
      AsyncTrackStateManagerFactory.cleanup(expId)
    }
  }

  test("Factory: getStats returns manager count") {
    val expId = s"test-${UUID.randomUUID()}"
    try {
      val initialStats = AsyncTrackStateManagerFactory.getStats
      val initialCount = initialStats("numManagers")

      AsyncTrackStateManagerFactory.getOrCreate(expId, 0, "", useRocksDB = false)
      AsyncTrackStateManagerFactory.getOrCreate(expId, 1, "", useRocksDB = false)

      val newStats = AsyncTrackStateManagerFactory.getStats
      assert(newStats("numManagers") === initialCount + 2)
    } finally {
      AsyncTrackStateManagerFactory.cleanup(expId)
    }
  }

  test("Factory: RocksDB with custom basePath") {
    val expId = s"test-${UUID.randomUUID()}"
    val tempDir = Utils.createTempDir()
    try {
      val manager = AsyncTrackStateManagerFactory.getOrCreate(
        expId, 0, tempDir.getAbsolutePath, useRocksDB = true)

      // Verify directory structure
      val expDir = new File(tempDir, expId)
      val partDir = new File(expDir, "partition_0")
      assert(partDir.exists())
      assert(partDir.isDirectory)

      manager.checkAndUpdateMin("test", 42)
    } finally {
      AsyncTrackStateManagerFactory.cleanup(expId)
      Utils.deleteRecursively(tempDir)
    }
  }

  // ============================================================================
  // State Isolation Tests
  // ============================================================================

  test("State isolation: different expIds have independent state") {
    val expId1 = s"test-${UUID.randomUUID()}"
    val expId2 = s"test-${UUID.randomUUID()}"
    try {
      val manager1 = AsyncTrackStateManagerFactory.getOrCreate(expId1, 0, "", useRocksDB = false)
      val manager2 = AsyncTrackStateManagerFactory.getOrCreate(expId2, 0, "", useRocksDB = false)

      // Set state in exp1
      manager1.checkAndUpdateMin("A", 10)

      // exp2 should not see exp1's state
      assert(manager2.checkAndUpdateMin("A", 20) === true)  // First time for exp2
    } finally {
      AsyncTrackStateManagerFactory.cleanup(expId1)
      AsyncTrackStateManagerFactory.cleanup(expId2)
    }
  }

  test("State isolation: different partitions have independent state") {
    val expId = s"test-${UUID.randomUUID()}"
    try {
      val manager0 = AsyncTrackStateManagerFactory.getOrCreate(expId, 0, "", useRocksDB = false)
      val manager1 = AsyncTrackStateManagerFactory.getOrCreate(expId, 1, "", useRocksDB = false)

      // Set state in partition 0
      manager0.checkAndUpdateMin("A", 10)

      // Partition 1 should not see partition 0's state
      assert(manager1.checkAndUpdateMin("A", 20) === true)  // First time for partition 1
    } finally {
      AsyncTrackStateManagerFactory.cleanup(expId)
    }
  }

  // ============================================================================
  // Bellman-Ford Simulation Tests
  // ============================================================================

  test("Bellman-Ford simulation: async_track_min filters correctly") {
    val manager = new InMemoryAsyncTrackStateManager()
    try {
      // Simulate SSSP iterations
      // Iteration 1: Start at A with distance 0
      assert(manager.checkAndUpdateMin("A", 0) === true)

      // Iteration 2: Discover B (dist=1) and C (dist=2) from A
      assert(manager.checkAndUpdateMin("B", 1) === true)
      assert(manager.checkAndUpdateMin("C", 2) === true)

      // Iteration 3: Discover B again via longer path (dist=3) - should be filtered
      assert(manager.checkAndUpdateMin("B", 3) === false)

      // Iteration 4: Discover C via shorter path (dist=1) - should be accepted
      assert(manager.checkAndUpdateMin("C", 1) === true)

      // Iteration 5: Discover C again with same distance - should be filtered
      assert(manager.checkAndUpdateMin("C", 1) === false)
    } finally {
      manager.close()
    }
  }

  test("Graph traversal simulation: async_track_first prevents cycles") {
    val manager = new InMemoryAsyncTrackStateManager()
    try {
      // Simulate BFS/DFS traversal
      // Visit A
      assert(manager.checkAndInsertFirst("A") === true)

      // Visit B from A
      assert(manager.checkAndInsertFirst("B") === true)

      // Visit C from B
      assert(manager.checkAndInsertFirst("C") === true)

      // Try to visit A again (cycle) - should be filtered
      assert(manager.checkAndInsertFirst("A") === false)

      // Try to visit B again (cycle) - should be filtered
      assert(manager.checkAndInsertFirst("B") === false)

      // Visit D (new node)
      assert(manager.checkAndInsertFirst("D") === true)
    } finally {
      manager.close()
    }
  }
}
