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

import scala.concurrent.duration._

import org.apache.spark.internal.Logging
import org.apache.spark.rpc.{RpcEndpointRef, RpcTimeout}
import org.apache.spark.util.RpcUtils

/**
 * Client for communicating with AsyncTrackCoordinator from executors.
 * Provides a simple interface for async_track state operations.
 *
 * This client uses synchronous RPC calls to the Driver for global state
 * coordination. Each operation blocks until the Driver responds.
 *
 * Usage:
 * {{{
 *   val client = AsyncTrackClient.getOrCreate()
 *   val result = client.checkAndUpdateMin(expId, key, value)
 * }}}
 */
private[spark] class AsyncTrackClient extends Logging {

  // Get reference to the AsyncTrackCoordinator on the Driver
  private lazy val coordinator: RpcEndpointRef = {
    val env = SparkEnv.get
    if (env == null) {
      throw new SparkException("SparkEnv is not initialized")
    }
    RpcUtils.makeDriverRef(AsyncTrackCoordinator.ENDPOINT_NAME, env.conf, env.rpcEnv)
  }

  // Timeout for RPC calls (configurable, default 30 seconds)
  private lazy val rpcTimeout: RpcTimeout = {
    val env = SparkEnv.get
    val timeoutSec = env.conf.getLong("spark.sql.asyncTrack.rpc.timeout", 30)
    new RpcTimeout(timeoutSec.seconds, "spark.sql.asyncTrack.rpc.timeout")
  }

  /**
   * Check and update minimum value for a key.
   * Returns true if value < current (or key is new), false otherwise.
   *
   * @param expId Experiment ID for state isolation
   * @param key The key to track
   * @param value The value to compare
   * @return true if this value should be kept, false if filtered
   */
  def checkAndUpdateMin(expId: String, key: Any, value: Double): Boolean = {
    val msg = AsyncTrackCheckMin(expId, key, value)
    coordinator.askSync[Boolean](msg, rpcTimeout)
  }

  /**
   * Check and update maximum value for a key.
   * Returns true if value > current (or key is new), false otherwise.
   */
  def checkAndUpdateMax(expId: String, key: Any, value: Double): Boolean = {
    val msg = AsyncTrackCheckMax(expId, key, value)
    coordinator.askSync[Boolean](msg, rpcTimeout)
  }

  /**
   * Check if key has been seen before.
   * Returns true if key is new, false if already seen.
   */
  def checkFirst(expId: String, key: Any): Boolean = {
    val msg = AsyncTrackCheckFirst(expId, key)
    coordinator.askSync[Boolean](msg, rpcTimeout)
  }

  /**
   * Cleanup all state for an experiment.
   */
  def cleanup(expId: String): Unit = {
    val msg = AsyncTrackCleanup(expId)
    coordinator.askSync[Boolean](msg, rpcTimeout)
  }

  /**
   * Get statistics for an experiment.
   */
  def getStats(expId: String): AsyncTrackStats = {
    val msg = AsyncTrackGetStats(expId)
    coordinator.askSync[AsyncTrackStats](msg, rpcTimeout)
  }
}

/**
 * Companion object for AsyncTrackClient.
 * Provides a singleton instance per JVM for efficiency.
 */
private[spark] object AsyncTrackClient {
  @volatile private var instance: AsyncTrackClient = _

  /**
   * Get or create the singleton AsyncTrackClient instance.
   * Thread-safe via double-checked locking.
   */
  def getOrCreate(): AsyncTrackClient = {
    if (instance == null) {
      synchronized {
        if (instance == null) {
          instance = new AsyncTrackClient()
        }
      }
    }
    instance
  }

  /**
   * Reset the client instance (for testing).
   */
  private[spark] def reset(): Unit = synchronized {
    instance = null
  }
}
