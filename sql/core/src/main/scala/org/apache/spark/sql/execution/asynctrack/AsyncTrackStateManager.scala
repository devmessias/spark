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
import java.nio.ByteBuffer
import java.util.concurrent.ConcurrentHashMap

import scala.jdk.CollectionConverters._

import org.rocksdb.{Options, RocksDB => NativeRocksDB, RocksDBException}

import org.apache.spark.internal.Logging
import org.apache.spark.sql.execution.streaming.state.RocksDBLoader
import org.apache.spark.util.Utils

/**
 * Interface for async_track state management.
 * Implementations must be thread-safe for concurrent access within a partition.
 */
trait AsyncTrackStateManager {

  /**
   * Check if value is less than current stored value for key.
   * If key is new or value < current, stores the new value and returns true.
   * Otherwise returns false.
   */
  def checkAndUpdateMin(key: Any, value: Any): Boolean

  /**
   * Check if value is greater than current stored value for key.
   * If key is new or value > current, stores the new value and returns true.
   * Otherwise returns false.
   */
  def checkAndUpdateMax(key: Any, value: Any): Boolean

  /**
   * Check if key has been seen before.
   * If key is new, marks it as seen and returns true.
   * Otherwise returns false.
   */
  def checkAndInsertFirst(key: Any): Boolean

  /**
   * Close the state manager and release resources.
   * Note: This does NOT delete persisted state files.
   */
  def close(): Unit

  /**
   * Get the number of unique keys tracked (approximate for RocksDB).
   */
  def size: Long
}

/**
 * In-memory implementation for small state.
 * Simpler, no serialization overhead.
 */
class InMemoryAsyncTrackStateManager extends AsyncTrackStateManager with Logging {
  private val minState = new ConcurrentHashMap[Any, Any]()
  private val maxState = new ConcurrentHashMap[Any, Any]()
  private val seen = ConcurrentHashMap.newKeySet[Any]()

  override def checkAndUpdateMin(key: Any, value: Any): Boolean = {
    var updated = false
    minState.compute(key, (_, current) => {
      if (current == null || compare(value, current) < 0) {
        updated = true
        value
      } else {
        current
      }
    })
    updated
  }

  override def checkAndUpdateMax(key: Any, value: Any): Boolean = {
    var updated = false
    maxState.compute(key, (_, current) => {
      if (current == null || compare(value, current) > 0) {
        updated = true
        value
      } else {
        current
      }
    })
    updated
  }

  override def checkAndInsertFirst(key: Any): Boolean = seen.add(key)

  override def close(): Unit = {
    minState.clear()
    maxState.clear()
    seen.clear()
  }

  override def size: Long = minState.size() + maxState.size() + seen.size()

  private def compare(a: Any, b: Any): Int = {
    (a, b) match {
      case (x: java.lang.Integer, y: java.lang.Integer) => x.compareTo(y)
      case (x: java.lang.Long, y: java.lang.Long) => x.compareTo(y)
      case (x: java.lang.Double, y: java.lang.Double) => x.compareTo(y)
      case (x: java.lang.Float, y: java.lang.Float) => x.compareTo(y)
      case (x: Comparable[_], y) => x.asInstanceOf[Comparable[Any]].compareTo(y)
      case _ => 0
    }
  }
}

/**
 * RocksDB-based implementation of AsyncTrackStateManager.
 * Provides persistence between iterations.
 *
 * @param dbPath Path to RocksDB database directory
 */
class RocksDBAsyncTrackStateManager(dbPath: String) extends AsyncTrackStateManager with Logging {

  // Load RocksDB native library
  RocksDBLoader.loadLibrary()

  // Create directory if needed
  new File(dbPath).mkdirs()

  // RocksDB options
  private val options = new Options()
    .setCreateIfMissing(true)
    .setMaxOpenFiles(100)
    .setWriteBufferSize(4 * 1024 * 1024) // 4MB write buffer

  // Open RocksDB
  private val db: NativeRocksDB = NativeRocksDB.open(options, dbPath)

  logInfo(s"Opened RocksDB at $dbPath")

  override def checkAndUpdateMin(key: Any, value: Any): Boolean = synchronized {
    val keyBytes = serializeKey(key, "min")
    val newValue = toDouble(value)

    try {
      val currentBytes = db.get(keyBytes)

      if (currentBytes == null) {
        db.put(keyBytes, doubleToBytes(newValue))
        true
      } else {
        val currentValue = bytesToDouble(currentBytes)
        if (newValue < currentValue) {
          db.put(keyBytes, doubleToBytes(newValue))
          true
        } else {
          false
        }
      }
    } catch {
      case e: RocksDBException =>
        logError(s"RocksDB error in checkAndUpdateMin", e)
        throw e
    }
  }

  override def checkAndUpdateMax(key: Any, value: Any): Boolean = synchronized {
    val keyBytes = serializeKey(key, "max")
    val newValue = toDouble(value)

    try {
      val currentBytes = db.get(keyBytes)

      if (currentBytes == null) {
        db.put(keyBytes, doubleToBytes(newValue))
        true
      } else {
        val currentValue = bytesToDouble(currentBytes)
        if (newValue > currentValue) {
          db.put(keyBytes, doubleToBytes(newValue))
          true
        } else {
          false
        }
      }
    } catch {
      case e: RocksDBException =>
        logError(s"RocksDB error in checkAndUpdateMax", e)
        throw e
    }
  }

  override def checkAndInsertFirst(key: Any): Boolean = synchronized {
    val keyBytes = serializeKey(key, "first")
    val markerBytes = Array[Byte](1)

    try {
      val currentBytes = db.get(keyBytes)

      if (currentBytes == null) {
        db.put(keyBytes, markerBytes)
        true
      } else {
        false
      }
    } catch {
      case e: RocksDBException =>
        logError(s"RocksDB error in checkAndInsertFirst", e)
        throw e
    }
  }

  override def close(): Unit = {
    logInfo(s"Closing RocksDB at $dbPath")
    try {
      db.close()
      options.close()
    } catch {
      case e: Exception =>
        logWarning(s"Error closing RocksDB at $dbPath", e)
    }
  }

  override def size: Long = {
    try {
      db.getLongProperty("rocksdb.estimate-num-keys")
    } catch {
      case _: RocksDBException => -1L
    }
  }

  // Serialization helpers

  private def serializeKey(key: Any, prefix: String): Array[Byte] = {
    val keyStr = key match {
      case s: String => s
      case utf8: org.apache.spark.unsafe.types.UTF8String => utf8.toString
      case other => other.toString
    }
    s"$prefix:$keyStr".getBytes("UTF-8")
  }

  private def toDouble(value: Any): Double = value match {
    case i: Int => i.toDouble
    case l: Long => l.toDouble
    case d: Double => d
    case f: Float => f.toDouble
    case d: java.math.BigDecimal => d.doubleValue()
    case d: org.apache.spark.sql.types.Decimal => d.toDouble
    case s: Short => s.toDouble
    case b: Byte => b.toDouble
    case ji: java.lang.Integer => ji.toDouble
    case jl: java.lang.Long => jl.toDouble
    case jd: java.lang.Double => jd.toDouble
    case jf: java.lang.Float => jf.toDouble
    case other =>
      throw new IllegalArgumentException(s"Cannot convert ${other.getClass} to Double")
  }

  private def doubleToBytes(d: Double): Array[Byte] = {
    val buffer = ByteBuffer.allocate(8)
    buffer.putDouble(d)
    buffer.array()
  }

  private def bytesToDouble(bytes: Array[Byte]): Double = {
    val buffer = ByteBuffer.wrap(bytes)
    buffer.getDouble
  }
}

/**
 * Global state implementation using Driver-coordinated RPC.
 * This enables correct async convergence across multiple partitions
 * by maintaining a single source of truth on the Driver.
 *
 * Each state operation sends an RPC to the AsyncTrackCoordinator on the Driver.
 * This is slower than partition-local state but ensures global consistency.
 *
 * @param expId Experiment identifier for state isolation
 */
class GlobalAsyncTrackStateManager(expId: String) extends AsyncTrackStateManager with Logging {

  private val client = org.apache.spark.AsyncTrackClient.getOrCreate()

  logInfo(s"Created GlobalAsyncTrackStateManager for exp=$expId")

  override def checkAndUpdateMin(key: Any, value: Any): Boolean = {
    val doubleValue = toDouble(value)
    client.checkAndUpdateMin(expId, key, doubleValue)
  }

  override def checkAndUpdateMax(key: Any, value: Any): Boolean = {
    val doubleValue = toDouble(value)
    client.checkAndUpdateMax(expId, key, doubleValue)
  }

  override def checkAndInsertFirst(key: Any): Boolean = {
    client.checkFirst(expId, key)
  }

  override def close(): Unit = {
    // Nothing to close locally - state is on the Driver
    logInfo(s"Closing GlobalAsyncTrackStateManager for exp=$expId")
  }

  override def size: Long = {
    try {
      val stats = client.getStats(expId)
      stats.minKeys + stats.maxKeys + stats.firstKeys
    } catch {
      case _: Exception => -1L
    }
  }

  private def toDouble(value: Any): Double = value match {
    case i: Int => i.toDouble
    case l: Long => l.toDouble
    case d: Double => d
    case f: Float => f.toDouble
    case d: java.math.BigDecimal => d.doubleValue()
    case d: org.apache.spark.sql.types.Decimal => d.toDouble
    case s: Short => s.toDouble
    case b: Byte => b.toDouble
    case ji: java.lang.Integer => ji.toDouble
    case jl: java.lang.Long => jl.toDouble
    case jd: java.lang.Double => jd.toDouble
    case jf: java.lang.Float => jf.toDouble
    case other =>
      throw new IllegalArgumentException(s"Cannot convert ${other.getClass} to Double")
  }
}

/**
 * Factory for creating and managing AsyncTrackStateManager instances.
 *
 * Supports two modes:
 * 1. Global state (default): Uses Driver-coordinated RPC for correct async convergence
 *    across multiple partitions.
 * 2. Local state: Uses partition-local RocksDB for faster performance but only
 *    correct with single partition.
 *
 * State file structure (local mode):
 * {basePath}/async_track/{expId}/partition_{partitionId}/
 */
object AsyncTrackStateManagerFactory extends Logging {

  // Local state managers keyed by (expId, partitionId)
  private val localManagers = new ConcurrentHashMap[(String, Int), AsyncTrackStateManager]()

  // Global state managers keyed by expId only (shared across partitions)
  private val globalManagers = new ConcurrentHashMap[String, AsyncTrackStateManager]()

  /**
   * Get or create a global state manager for the given experiment.
   * Global managers use Driver-coordinated RPC for cross-partition state.
   *
   * @param expId Experiment identifier for state isolation
   * @return Global state manager instance
   */
  def getOrCreateGlobal(expId: String): AsyncTrackStateManager = {
    globalManagers.computeIfAbsent(expId, { _ =>
      logInfo(s"Creating GlobalAsyncTrackStateManager for exp=$expId")
      new GlobalAsyncTrackStateManager(expId)
    })
  }

  /**
   * Get or create a state manager for the given experiment and partition.
   * This method provides partition-local state (legacy behavior).
   *
   * @param expId Experiment identifier for state isolation
   * @param partitionId Partition index
   * @param basePath Base directory for state files (empty = use temp dir)
   * @param useRocksDB Whether to use RocksDB (true) or InMemory (false)
   * @return State manager instance
   */
  def getOrCreate(
      expId: String,
      partitionId: Int,
      basePath: String = "",
      useRocksDB: Boolean = true): AsyncTrackStateManager = {

    val key = (expId, partitionId)

    localManagers.computeIfAbsent(key, { _ =>
      if (useRocksDB) {
        val dbPath = buildDbPath(basePath, expId, partitionId)
        logInfo(s"Creating RocksDB AsyncTrackStateManager for exp=$expId, partition=$partitionId")
        new RocksDBAsyncTrackStateManager(dbPath)
      } else {
        logInfo(s"Creating InMemory AsyncTrackStateManager for exp=$expId, partition=$partitionId")
        new InMemoryAsyncTrackStateManager()
      }
    })
  }

  private def buildDbPath(basePath: String, expId: String, partitionId: Int): String = {
    val base = if (basePath.isEmpty) {
      new File(System.getProperty("java.io.tmpdir"), "async_track").getAbsolutePath
    } else {
      basePath
    }
    new File(new File(base, expId), s"partition_$partitionId").getAbsolutePath
  }

  /**
   * Cleanup all state for an experiment.
   * Handles both local and global state managers.
   */
  def cleanup(expId: String): Unit = {
    logInfo(s"Cleaning up AsyncTrack state for exp=$expId")

    // Cleanup local managers
    val keysToRemove = localManagers.keys().asScala.filter(_._1 == expId).toSeq
    keysToRemove.foreach { key =>
      Option(localManagers.remove(key)).foreach { manager =>
        try {
          manager.close()
        } catch {
          case e: Exception =>
            logWarning(s"Error closing local state manager for $key", e)
        }
      }
    }

    // Cleanup global manager
    Option(globalManagers.remove(expId)).foreach { manager =>
      try {
        manager.close()
      } catch {
        case e: Exception =>
          logWarning(s"Error closing global state manager for $expId", e)
      }
    }

    // Cleanup Driver-side global state via RPC
    try {
      org.apache.spark.AsyncTrackClient.getOrCreate().cleanup(expId)
    } catch {
      case e: Exception =>
        logWarning(s"Error cleaning up Driver-side state for $expId", e)
    }

    // Delete local state files
    val basePath = System.getProperty("java.io.tmpdir")
    val expDir = new File(new File(basePath, "async_track"), expId)
    if (expDir.exists()) {
      try {
        Utils.deleteRecursively(expDir)
        logInfo(s"Deleted state directory: ${expDir.getAbsolutePath}")
      } catch {
        case e: Exception =>
          logWarning(s"Error deleting state directory: ${expDir.getAbsolutePath}", e)
      }
    }
  }

  /**
   * Cleanup all state (all experiments).
   */
  def cleanupAll(): Unit = {
    logInfo("Cleaning up all AsyncTrack state")

    // Close local managers
    localManagers.values().asScala.foreach { manager =>
      try {
        manager.close()
      } catch {
        case e: Exception =>
          logWarning("Error closing local state manager", e)
      }
    }
    localManagers.clear()

    // Close global managers
    globalManagers.values().asScala.foreach { manager =>
      try {
        manager.close()
      } catch {
        case e: Exception =>
          logWarning("Error closing global state manager", e)
      }
    }
    globalManagers.clear()

    // Delete local state files
    val basePath = System.getProperty("java.io.tmpdir")
    val asyncTrackDir = new File(basePath, "async_track")
    if (asyncTrackDir.exists()) {
      Utils.deleteRecursively(asyncTrackDir)
    }
  }

  /**
   * Get stats for debugging.
   */
  def getStats: Map[String, Long] = {
    var localSize = 0L
    var globalSize = 0L

    localManagers.values().asScala.foreach { manager =>
      localSize += manager.size
    }

    globalManagers.values().asScala.foreach { manager =>
      globalSize += manager.size
    }

    Map(
      "numLocalManagers" -> localManagers.size().toLong,
      "numGlobalManagers" -> globalManagers.size().toLong,
      "localKeys" -> localSize,
      "globalKeys" -> globalSize
    )
  }
}
