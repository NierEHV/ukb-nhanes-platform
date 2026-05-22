"""流水线编排模块测试"""

from core.pipeline import Pipeline, PipelineStage, StageStatus


def test_pipeline_empty():
    """测试空流水线"""
    pipeline = Pipeline("test")
    results = pipeline.run()
    assert len(results) == 0
    assert pipeline.is_successful()


def test_single_stage():
    """测试单个阶段"""
    pipeline = Pipeline("test")

    def simple_step(context, **kwargs):
        return {"result": 42}

    pipeline.add_stage(PipelineStage("step1", simple_step, description="简单步骤"))
    results = pipeline.run()

    assert "step1" in results
    assert results["step1"].status == StageStatus.COMPLETED
    assert results["step1"].artifacts["result"] == 42


def test_dependency_order():
    """测试依赖排序"""
    pipeline = Pipeline("test")
    execution_order = []

    def step_a(context, **kwargs):
        execution_order.append("a")
        return {}

    def step_b(context, **kwargs):
        execution_order.append("b")
        return {}

    def step_c(context, **kwargs):
        execution_order.append("c")
        return {}

    pipeline.add_stages(
        PipelineStage("c", step_c, depends_on=["a"]),
        PipelineStage("a", step_a),
        PipelineStage("b", step_b, depends_on=["a"]),
    )

    pipeline.run()

    # a 应该在 b 和 c 之前执行
    assert execution_order.index("a") < execution_order.index("b")
    assert execution_order.index("a") < execution_order.index("c")


def test_context_passing():
    """测试上下文传递"""
    pipeline = Pipeline("test")

    def set_value(context, **kwargs):
        context["value"] = 100
        return {"set": True}

    def use_value(context, **kwargs):
        val = context.get("value", 0)
        return {"doubled": val * 2}

    pipeline.add_stages(
        PipelineStage("set", set_value),
        PipelineStage("use", use_value, depends_on=["set"]),
    )

    results = pipeline.run()
    assert results["use"].artifacts["doubled"] == 200


def test_stage_failure():
    """测试阶段失败"""
    pipeline = Pipeline("test")

    def failing_step(context, **kwargs):
        raise ValueError("intentional failure")

    def good_step(context, **kwargs):
        return {"ok": True}

    pipeline.add_stages(
        PipelineStage("good", good_step),
        PipelineStage("bad", failing_step, depends_on=["good"]),
    )

    import pytest as _pytest
    with _pytest.raises(ValueError):
        pipeline.run()

    assert pipeline.get_result("good").status == StageStatus.COMPLETED
    assert pipeline.get_result("bad").status == StageStatus.FAILED


def test_skip_condition():
    """测试跳过条件"""
    pipeline = Pipeline("test")

    def always_step(context, **kwargs):
        return {"executed": True}

    pipeline.add_stage(PipelineStage(
        "skippable", always_step,
        skip_if=lambda ctx: True,
    ))

    results = pipeline.run()
    assert results["skippable"].status == StageStatus.SKIPPED


def test_summary():
    """测试流水线摘要"""
    pipeline = Pipeline("test")

    def ok_step(context, **kwargs):
        return {"result": "ok"}

    pipeline.add_stage(PipelineStage("only", ok_step))
    pipeline.run()

    summary = pipeline.summary()
    assert "test" in summary
    assert "only" in summary


def test_multiple_stages():
    """测试多个阶段"""
    pipeline = Pipeline("multi")

    results_list = []

    def s1(context, **kwargs):
        results_list.append(1)
        return {"v": 1}

    def s2(context, **kwargs):
        results_list.append(2)
        return {"v": 2}

    def s3(context, **kwargs):
        results_list.append(3)
        return {"v": 3}

    pipeline.add_stages(
        PipelineStage("s1", s1),
        PipelineStage("s2", s2, depends_on=["s1"]),
        PipelineStage("s3", s3, depends_on=["s2"]),
    )

    pipeline.run()
    assert results_list == [1, 2, 3]
