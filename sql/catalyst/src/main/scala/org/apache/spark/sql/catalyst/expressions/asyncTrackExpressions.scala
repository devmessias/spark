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

package org.apache.spark.sql.catalyst.expressions

import org.apache.spark.{SparkException, TaskContext}
import org.apache.spark.sql.catalyst.InternalRow
import org.apache.spark.sql.catalyst.expressions.codegen.CodegenFallback
import org.apache.spark.sql.internal.SQLConf
import org.apache.spark.sql.types.{AbstractDataType, AnyDataType, BooleanType, DataType, NumericType}
import org.apache.spark.util.Utils

/**
 * Interface for async_track state management.
 * The actual implementation is in sql/core module (AsyncTrackStateManagerFactory).
 * We use reflection to load it at runtime to avoid circular dependencies.
 */
trait AsyncTrackStateManagerLike {
  def checkAndUpdateMin(key: Any, value: Any): Boolean
  def checkAndUpdateMax(key: Any, value: Any): Boolean
  def checkAndInsertFirst(key: Any): Boolean
}

/**
 * Base trait for async_track expressions that maintain partition-local state
 * for filtering duplicate rows in recursive CTEs.
 */
trait AsyncTrackExpression extends Nondeterministic with CodegenFallback {

  override def nullable: Boolean = false
  override def dataType: DataType = BooleanType
  override def stateful: Boolean = true

  @transient protected var stateManager: AsyncTrackStateManagerLike = _
  @transient protected var expId: String = _

  protected def validateEnabled(): Unit = {
    if (!SQLConf.get.getConf(SQLConf.ASYNC_TRACK_ENABLED)) {
      throw new SparkException(
        errorClass = "ASYNC_TRACK_NOT_ENABLED",
        messageParameters = Map.empty,
        cause = null)
    }
  }

  protected def getExpId(): String = {
    val id = TaskContext.get().getLocalProperty("spark.sql.recursiveCte.asyncTrack.expId")
    if (id == null || id.isEmpty) {
      throw new SparkException(
        errorClass = "ASYNC_TRACK_NO_EXP_ID",
        messageParameters = Map.empty,
        cause = null)
    }
    id
  }

  protected def getBasePath(): String = {
    SQLConf.get.getConf(SQLConf.ASYNC_TRACK_BASE_PATH) match {
      case "" | null => ""
      case path => path
    }
  }

  protected def useGlobalState(): Boolean = {
    SQLConf.get.getConf(SQLConf.ASYNC_TRACK_USE_GLOBAL_STATE)
  }

  /**
   * Load StateManager via reflection to avoid compile-time dependency on core module.
   * Uses global state (Driver-coordinated) or local state (partition-local) based on config.
   */
  protected def loadStateManager(partitionIndex: Int): AsyncTrackStateManagerLike = {
    val factoryClass = Utils.classForName(
      "org.apache.spark.sql.execution.asynctrack.AsyncTrackStateManagerFactory")

    val manager = if (useGlobalState()) {
      // Use global state manager (Driver-coordinated)
      val getOrCreateGlobalMethod = factoryClass.getMethod(
        "getOrCreateGlobal",
        classOf[String])
      getOrCreateGlobalMethod.invoke(null, expId)
    } else {
      // Use local state manager (partition-local RocksDB)
      val getOrCreateMethod = factoryClass.getMethod(
        "getOrCreate",
        classOf[String],
        classOf[Int],
        classOf[String],
        classOf[Boolean])
      getOrCreateMethod.invoke(
        null, // static method (actually object companion)
        expId,
        Integer.valueOf(partitionIndex),
        getBasePath(),
        java.lang.Boolean.TRUE)
    }

    // Wrap in our interface using reflection
    new AsyncTrackStateManagerLike {
      private val mgr = manager
      private val checkMinMethod = mgr.getClass.getMethod(
        "checkAndUpdateMin", classOf[Object], classOf[Object])
      private val checkMaxMethod = mgr.getClass.getMethod(
        "checkAndUpdateMax", classOf[Object], classOf[Object])
      private val checkFirstMethod = mgr.getClass.getMethod(
        "checkAndInsertFirst", classOf[Object])

      override def checkAndUpdateMin(key: Any, value: Any): Boolean =
        checkMinMethod.invoke(mgr, key.asInstanceOf[AnyRef], value.asInstanceOf[AnyRef])
          .asInstanceOf[java.lang.Boolean].booleanValue()

      override def checkAndUpdateMax(key: Any, value: Any): Boolean =
        checkMaxMethod.invoke(mgr, key.asInstanceOf[AnyRef], value.asInstanceOf[AnyRef])
          .asInstanceOf[java.lang.Boolean].booleanValue()

      override def checkAndInsertFirst(key: Any): Boolean =
        checkFirstMethod.invoke(mgr, key.asInstanceOf[AnyRef])
          .asInstanceOf[java.lang.Boolean].booleanValue()
    }
  }

  override protected def initializeInternal(partitionIndex: Int): Unit = {
    validateEnabled()
    expId = getExpId()
    stateManager = loadStateManager(partitionIndex)
  }
}

/**
 * async_track_min(key, value) - Returns true if value < current (or key is new).
 *
 * Tracks minimum value per key across iterations of a recursive CTE.
 * This enables efficient shortest-path algorithms by filtering out
 * rows that would not improve the solution.
 *
 * Equivalent to POC Lua script:
 *   if current == nil then SET; return 1 end
 *   if new < current then SET; return 1 end
 *   return 0
 */
@ExpressionDescription(
  usage = """
    _FUNC_(key, value) - Returns true if this is the first occurrence of key,
    or if value is less than the previously tracked minimum for this key.
    Used in recursive CTEs to filter duplicate rows during graph algorithms.
  """,
  arguments = """
    Arguments:
      * key - The key to track (any comparable type)
      * value - The value to compare and potentially update (numeric type)
  """,
  examples = """
    Examples:
      > WITH RECURSIVE sp(node, dist) AS (
      >   SELECT 'A', 0
      >   UNION ALL
      >   SELECT e.dst, sp.dist + 1
      >   FROM sp JOIN edges e ON sp.node = e.src
      >   WHERE _FUNC_(e.dst, sp.dist + 1)
      > )
      > SELECT * FROM sp;
  """,
  note = """
    Requires spark.sql.recursiveCte.asyncTrack.enabled = true and
    spark.sql.recursiveCte.asyncTrack.expId to be set via setLocalProperty.
  """,
  since = "4.1.0",
  group = "misc_funcs")
case class AsyncTrackMinExpression(keyExpr: Expression, valueExpr: Expression)
    extends BinaryExpression
    with AsyncTrackExpression
    with ImplicitCastInputTypes {

  override def left: Expression = keyExpr
  override def right: Expression = valueExpr

  override def inputTypes: Seq[AbstractDataType] =
    Seq(AnyDataType, NumericType)

  override def prettyName: String = "async_track_min"

  override protected def evalInternal(input: InternalRow): Any = {
    val key = keyExpr.eval(input)
    val value = valueExpr.eval(input)

    if (key == null || value == null) {
      false
    } else {
      stateManager.checkAndUpdateMin(key, value)
    }
  }

  override protected def withNewChildrenInternal(
      newLeft: Expression,
      newRight: Expression): AsyncTrackMinExpression = {
    copy(keyExpr = newLeft, valueExpr = newRight)
  }
}

/**
 * async_track_max(key, value) - Returns true if value > current (or key is new).
 *
 * Tracks maximum value per key across iterations of a recursive CTE.
 */
@ExpressionDescription(
  usage = """
    _FUNC_(key, value) - Returns true if this is the first occurrence of key,
    or if value is greater than the previously tracked maximum for this key.
  """,
  arguments = """
    Arguments:
      * key - The key to track (any comparable type)
      * value - The value to compare and potentially update (numeric type)
  """,
  examples = """
    Examples:
      > WITH RECURSIVE paths(node, score) AS (
      >   SELECT 'A', 100
      >   UNION ALL
      >   SELECT e.dst, paths.score * e.weight
      >   FROM paths JOIN edges e ON paths.node = e.src
      >   WHERE _FUNC_(e.dst, paths.score * e.weight)
      > )
      > SELECT * FROM paths;
  """,
  since = "4.1.0",
  group = "misc_funcs")
case class AsyncTrackMaxExpression(keyExpr: Expression, valueExpr: Expression)
    extends BinaryExpression
    with AsyncTrackExpression
    with ImplicitCastInputTypes {

  override def left: Expression = keyExpr
  override def right: Expression = valueExpr

  override def inputTypes: Seq[AbstractDataType] =
    Seq(AnyDataType, NumericType)

  override def prettyName: String = "async_track_max"

  override protected def evalInternal(input: InternalRow): Any = {
    val key = keyExpr.eval(input)
    val value = valueExpr.eval(input)

    if (key == null || value == null) {
      false
    } else {
      stateManager.checkAndUpdateMax(key, value)
    }
  }

  override protected def withNewChildrenInternal(
      newLeft: Expression,
      newRight: Expression): AsyncTrackMaxExpression = {
    copy(keyExpr = newLeft, valueExpr = newRight)
  }
}

/**
 * async_track_first(key) - Returns true if key is new (first occurrence).
 *
 * Tracks first occurrence of each key across iterations of a recursive CTE.
 * This enables efficient graph traversal by filtering out previously visited nodes.
 */
@ExpressionDescription(
  usage = """
    _FUNC_(key) - Returns true only the first time this key is encountered.
    Subsequent occurrences of the same key return false.
  """,
  arguments = """
    Arguments:
      * key - The key to track (any comparable type)
  """,
  examples = """
    Examples:
      > WITH RECURSIVE visited(node) AS (
      >   SELECT 'A'
      >   UNION ALL
      >   SELECT e.dst
      >   FROM visited JOIN edges e ON visited.node = e.src
      >   WHERE _FUNC_(e.dst)
      > )
      > SELECT * FROM visited;
  """,
  since = "4.1.0",
  group = "misc_funcs")
case class AsyncTrackFirstExpression(keyExpr: Expression)
    extends UnaryExpression
    with AsyncTrackExpression
    with ImplicitCastInputTypes {

  override def child: Expression = keyExpr

  override def inputTypes: Seq[AbstractDataType] = Seq(AnyDataType)

  override def prettyName: String = "async_track_first"

  override protected def evalInternal(input: InternalRow): Any = {
    val key = keyExpr.eval(input)

    if (key == null) {
      false
    } else {
      stateManager.checkAndInsertFirst(key)
    }
  }

  override protected def withNewChildInternal(
      newChild: Expression): AsyncTrackFirstExpression = {
    copy(keyExpr = newChild)
  }
}
