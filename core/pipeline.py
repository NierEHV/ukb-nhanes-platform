"""轻量级 DAG 流水线编排器"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Optional

logger = logging.getLogger(__name__)


class StageStatus(Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    SKIPPED = "skipped"


@dataclass
class StageResult:
    stage_name: str
    status: StageStatus
    duration: float
    error: Optional[str] = None
    artifacts: dict[str, Any] = field(default_factory=dict)


class PipelineStage:
    """单个流水线阶段"""

    def __init__(
        self,
        name: str,
        func: Callable[..., Any],
        depends_on: list[str] = None,
        description: str = "",
        skip_if: Optional[Callable[..., bool]] = None,
    ):
        self.name = name
        self.func = func
        self.depends_on = depends_on or []
        self.description = description
        self.skip_if = skip_if
        self.status = StageStatus.PENDING
        self.result: Optional[StageResult] = None

    def __repr__(self) -> str:
        deps = f", depends={self.depends_on}" if self.depends_on else ""
        return f"Stage({self.name}{deps})"


class Pipeline:
    """轻量级 DAG 流水线，按依赖关系自动排序执行"""

    def __init__(self, name: str = "pipeline"):
        self.name = name
        self._stages: dict[str, PipelineStage] = {}
        self._results: dict[str, StageResult] = {}
        self._context: dict[str, Any] = {}

    def add_stage(self, stage: PipelineStage) -> "Pipeline":
        """添加流水线阶段"""
        self._stages[stage.name] = stage
        return self

    def add_stages(self, *stages: PipelineStage) -> "Pipeline":
        """批量添加阶段"""
        for stage in stages:
            self.add_stage(stage)
        return self

    def run(self, context: dict[str, Any] = None) -> dict[str, StageResult]:
        """按拓扑序执行所有阶段"""
        if context:
            self._context.update(context)

        ordered = self._topological_sort()

        logger.info(f"{'='*60}\nPipeline: {self.name}\nStages: {len(ordered)}\n{'='*60}")

        for stage in ordered:
            if stage.skip_if and stage.skip_if(self._context):
                logger.info(f"  [skip]  {stage.name}: skipped")
                self._results[stage.name] = StageResult(
                    stage_name=stage.name,
                    status=StageStatus.SKIPPED,
                    duration=0.0,
                )
                continue

            logger.info(f"  [run]  {stage.name}: {stage.description or 'running...'}")
            stage.status = StageStatus.RUNNING
            start = time.time()

            try:
                # 传递依赖阶段的 artifacts
                kwargs = {}
                for dep in stage.depends_on:
                    if dep in self._results:
                        kwargs[f"_{dep}_result"] = self._results[dep]

                result = stage.func(context=self._context, **kwargs)
                elapsed = time.time() - start

                artifacts = {}
                if result is not None:
                    if isinstance(result, dict):
                        artifacts = result
                        self._context.update(result)
                    else:
                        artifacts = {"output": result}
                        self._context[stage.name] = result

                self._results[stage.name] = StageResult(
                    stage_name=stage.name,
                    status=StageStatus.COMPLETED,
                    duration=elapsed,
                    artifacts=artifacts,
                )
                stage.status = StageStatus.COMPLETED
                logger.info(f"  [OK] {stage.name}: completed ({elapsed:.2f}s)")

            except Exception as e:
                elapsed = time.time() - start
                self._results[stage.name] = StageResult(
                    stage_name=stage.name,
                    status=StageStatus.FAILED,
                    duration=elapsed,
                    error=str(e),
                )
                stage.status = StageStatus.FAILED
                logger.info(f"  [FAIL] {stage.name}: FAILED ({elapsed:.2f}s)")
                logger.info(f"     Error: {e}")
                raise

        logger.info("Pipeline finished.")
        return self._results

    def _topological_sort(self) -> list[PipelineStage]:
        """拓扑排序，使依赖在前。检测循环依赖。"""
        visited = set()
        visiting = set()  # 当前 DFS 路径上的节点，用于检测 back edge
        sorted_stages: list[PipelineStage] = []

        def dfs(stage_name: str) -> None:
            if stage_name in visited:
                return
            if stage_name in visiting:
                raise ValueError(
                    f"检测到循环依赖: 阶段 '{stage_name}' 通过依赖链引用了自身"
                )
            visiting.add(stage_name)
            stage = self._stages.get(stage_name)
            if not stage:
                visiting.discard(stage_name)
                return
            for dep in stage.depends_on:
                if dep not in self._stages:
                    raise ValueError(
                        f"阶段 '{stage_name}' 依赖了不存在的阶段: '{dep}'"
                    )
                dfs(dep)
            visiting.discard(stage_name)
            visited.add(stage_name)
            sorted_stages.append(stage)

        for name in self._stages:
            dfs(name)

        return sorted_stages

    def get_result(self, stage_name: str) -> Optional[StageResult]:
        return self._results.get(stage_name)

    def is_successful(self) -> bool:
        return all(
            r.status == StageStatus.COMPLETED for r in self._results.values()
        )

    def summary(self) -> str:
        lines = [f"\nPipeline '{self.name}' summary:"]
        for name, result in self._results.items():
            status_icon = {
                StageStatus.COMPLETED: "[OK]",
                StageStatus.FAILED: "[FAIL]",
                StageStatus.SKIPPED: "[skip]",
                StageStatus.RUNNING: "[run]",
                StageStatus.PENDING: "⏳",
            }.get(result.status, "❓")
            lines.append(
                f"  {status_icon} {name}: {result.status.value} ({result.duration:.2f}s)"
            )
        return "\n".join(lines)
