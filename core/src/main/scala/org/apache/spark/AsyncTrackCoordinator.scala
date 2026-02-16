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

package org.apache.spark

import java.util.concurrent.ConcurrentHashMap

import org.apache.spark.internal.Logging
import org.apache.spark.rpc.{RpcCallContext, RpcEnv, ThreadSafeRpcEndpoint}

/**
 * A coordinator that handles global async_track state for recursive CTEs.
 * This enables asynchronous convergence across multiple partitions by providing
 * a single source of truth for tracked state (min, max, first-seen values).
 *
 * The coordinator runs on the Driver and receives state check/update requests
 * from executors via RPC. This is similar to how BarrierCoordinator works,
 * but for maintaining global state rather than synchronization.
 *
 * State is organized by expId (experiment ID) which isolates state between
 * different recursive CTE executions.
 */
private[spark] object AsyncTrackCoordinator {
  val ENDPOINT_NAME = "asyncTrackCoordinator"
}

private[spark] class AsyncTrackCoordinator(
    override val rpcEnv: RpcEnv) extends ThreadSafeRpcEndpoint with Logging {

  // Global state maps organized by expId
  // Structure: expId -> (key -> value)
  // Using java.lang.Double/Boolean for proper null handling in ConcurrentHashMap
  private val minStates =
    new ConcurrentHashMap[String, ConcurrentHashMap[Any, java.lang.Double]]()
  private val maxStates =
    new ConcurrentHashMap[String, ConcurrentHashMap[Any, java.lang.Double]]()
  private val firstSeenStates =
    new ConcurrentHashMap[String, ConcurrentHashMap[Any, java.lang.Boolean]]()

  // Statistics for monitoring
  @volatile private var totalMinChecks = 0L
  @volatile private var totalMaxChecks = 0L
  @volatile private var totalFirstChecks = 0L

  private def getMinState(expId: String): ConcurrentHashMap[Any, java.lang.Double] = {
    minStates.computeIfAbsent(expId, _ => new ConcurrentHashMap[Any, java.lang.Double]())
  }

  private def getMaxState(expId: String): ConcurrentHashMap[Any, java.lang.Double] = {
    maxStates.computeIfAbsent(expId, _ => new ConcurrentHashMap[Any, java.lang.Double]())
  }

  private def getFirstSeenState(expId: String): ConcurrentHashMap[Any, java.lang.Boolean] = {
    firstSeenStates.computeIfAbsent(expId, _ => new ConcurrentHashMap[Any, java.lang.Boolean]())
  }

  /**
   * Check and update minimum value for a key.
   * Returns true if value < current (or key is new), false otherwise.
   */
  private def handleCheckAndUpdateMin(expId: String, key: Any, value: Double): Boolean = {
    totalMinChecks += 1
    val state = getMinState(expId)
    var updated = false
    val javaValue: java.lang.Double = value

    state.compute(key, (_, current: java.lang.Double) => {
      if (current == null || value < current.doubleValue()) {
        updated = true
        javaValue
      } else {
        current
      }
    })

    updated
  }

  /**
   * Check and update maximum value for a key.
   * Returns true if value > current (or key is new), false otherwise.
   */
  private def handleCheckAndUpdateMax(expId: String, key: Any, value: Double): Boolean = {
    totalMaxChecks += 1
    val state = getMaxState(expId)
    var updated = false
    val javaValue: java.lang.Double = value

    state.compute(key, (_, current: java.lang.Double) => {
      if (current == null || value > current.doubleValue()) {
        updated = true
        javaValue
      } else {
        current
      }
    })

    updated
  }

  /**
   * Check if key has been seen before.
   * Returns true if key is new, false if already seen.
   */
  private def handleCheckFirst(expId: String, key: Any): Boolean = {
    totalFirstChecks += 1
    val state = getFirstSeenState(expId)
    val existing: java.lang.Boolean = state.putIfAbsent(key, java.lang.Boolean.TRUE)
    existing == null // true if newly inserted
  }

  /**
   * Cleanup all state for an experiment.
   */
  private def handleCleanup(expId: String): Unit = {
    logInfo(s"Cleaning up AsyncTrack state for expId=$expId")
    minStates.remove(expId)
    maxStates.remove(expId)
    firstSeenStates.remove(expId)
  }

  /**
   * Get stats for monitoring.
   */
  private def handleGetStats(expId: String): AsyncTrackStats = {
    val minState = Option(minStates.get(expId))
    val maxState = Option(maxStates.get(expId))
    val firstState = Option(firstSeenStates.get(expId))

    AsyncTrackStats(
      minKeys = minState.map(_.size().toLong).getOrElse(0L),
      maxKeys = maxState.map(_.size().toLong).getOrElse(0L),
      firstKeys = firstState.map(_.size().toLong).getOrElse(0L),
      totalMinChecks = totalMinChecks,
      totalMaxChecks = totalMaxChecks,
      totalFirstChecks = totalFirstChecks
    )
  }

  override def receiveAndReply(context: RpcCallContext): PartialFunction[Any, Unit] = {
    case AsyncTrackCheckMin(expId, key, value) =>
      val result = handleCheckAndUpdateMin(expId, key, value)
      context.reply(result)

    case AsyncTrackCheckMax(expId, key, value) =>
      val result = handleCheckAndUpdateMax(expId, key, value)
      context.reply(result)

    case AsyncTrackCheckFirst(expId, key) =>
      val result = handleCheckFirst(expId, key)
      context.reply(result)

    case AsyncTrackCleanup(expId) =>
      handleCleanup(expId)
      context.reply(true)

    case AsyncTrackGetStats(expId) =>
      val stats = handleGetStats(expId)
      context.reply(stats)
  }

  override def onStop(): Unit = {
    logInfo("Stopping AsyncTrackCoordinator, clearing all state")
    minStates.clear()
    maxStates.clear()
    firstSeenStates.clear()
    super.onStop()
  }
}

// RPC Message types for AsyncTrackCoordinator

private[spark] sealed trait AsyncTrackCoordinatorMessage extends Serializable

/**
 * Check and update minimum value for a key.
 * @param expId Experiment ID for state isolation
 * @param key The key to track
 * @param value The value to compare (as Double for serialization)
 */
private[spark] case class AsyncTrackCheckMin(
    expId: String,
    key: Any,
    value: Double) extends AsyncTrackCoordinatorMessage

/**
 * Check and update maximum value for a key.
 */
private[spark] case class AsyncTrackCheckMax(
    expId: String,
    key: Any,
    value: Double) extends AsyncTrackCoordinatorMessage

/**
 * Check if key has been seen before (first occurrence).
 */
private[spark] case class AsyncTrackCheckFirst(
    expId: String,
    key: Any) extends AsyncTrackCoordinatorMessage

/**
 * Cleanup all state for an experiment.
 */
private[spark] case class AsyncTrackCleanup(
    expId: String) extends AsyncTrackCoordinatorMessage

/**
 * Get statistics for an experiment.
 */
private[spark] case class AsyncTrackGetStats(
    expId: String) extends AsyncTrackCoordinatorMessage

/**
 * Statistics response from the coordinator.
 */
private[spark] case class AsyncTrackStats(
    minKeys: Long,
    maxKeys: Long,
    firstKeys: Long,
    totalMinChecks: Long,
    totalMaxChecks: Long,
    totalFirstChecks: Long) extends Serializable
