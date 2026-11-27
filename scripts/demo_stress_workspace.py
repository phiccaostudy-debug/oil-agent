"""Multi-file Stress-Test Demo for SMCA (3 interlocking bugs + 360-line log noise + 9router/OpenAI/Gemini)."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Sequence

from ssm_agent.agents import (
    AgentOrchestrator,
    GeminiLLMClient,
    OpenAICompatibleLLMClient,
)
from ssm_agent.bridge.embedder import build_embedder
from ssm_agent.core.config import AppConfig
from ssm_agent.core.types import (
    ExecutionPlan,
    ExecutorAction,
    PlanStep,
    StepExecutionOutcome,
)
from ssm_agent.memory import RawMemoryStore
from ssm_agent.memory.raw_store import estimate_token_count
from ssm_agent.routing import SkillRouter
from ssm_agent.ssm import PurePyTorchSelectiveSSM, SSMContextEngine, UnifiedStateIndex
from ssm_agent.tools import build_real_workspace_skills, register_builtin_memory_skills

ZERO_HINT_GOAL = (
    "Chạy pytest, tự điều tra toàn bộ nguyên nhân khiến các bài test thất bại, "
    "sửa sạch lỗi trong mã nguồn và chạy lại pytest để xác nhận toàn bộ test đều pass "
    "mà không làm hỏng các test đang xanh."
)


def _scaffold_stress_project(project_dir: Path) -> None:
    """Tạo mini-project xử lý đơn hàng gồm 9+ file với 3 bug liên hoàn và 360 dòng nhiễu log."""
    src_dir = project_dir / "src"
    tests_dir = project_dir / "tests"
    src_dir.mkdir(parents=True, exist_ok=True)
    tests_dir.mkdir(parents=True, exist_ok=True)

    (src_dir / "__init__.py").write_text("", encoding="utf-8")

    (src_dir / "models.py").write_text(
        '"""Domain dataclasses for order processing."""\n\n'
        "from __future__ import annotations\n\n"
        "from dataclasses import dataclass, field\n\n\n"
        "@dataclass(frozen=True)\n"
        "class LineItem:\n"
        "    sku: str\n"
        "    unit_price: float\n"
        "    quantity: int\n\n\n"
        "@dataclass(frozen=True)\n"
        "class Coupon:\n"
        "    code: str\n"
        "    discount_pct: float\n"
        "    max_discount_amount: float\n\n\n"
        "@dataclass\n"
        "class Order:\n"
        "    order_id: str\n"
        "    items: list[LineItem] = field(default_factory=list)\n"
        "    coupon: Coupon | None = None\n"
        '    customer_tier: str = "standard"\n\n\n'
        "@dataclass(frozen=True)\n"
        "class Invoice:\n"
        "    order_id: str\n"
        "    subtotal: float\n"
        "    discount: float\n"
        "    tax: float\n"
        "    shipping: float\n"
        "    total: float\n"
        "    status: str\n",
        encoding="utf-8",
    )

    (src_dir / "config.py").write_text(
        '"""Pricing and shipping constants."""\n\n'
        "TAX_RATE: float = 0.10\n"
        "BASE_SHIPPING_FEE: float = 15.0\n"
        "FREE_SHIPPING_THRESHOLD: float = 200.0\n"
        "DEFAULT_CURRENCY: str = 'USD'\n",
        encoding="utf-8",
    )

    (src_dir / "logger_utils.py").write_text(
        '"""Verbose telemetry emitter simulating noisy production logs."""\n\n'
        "def emit_order_trace_logs(order_id: str, line_count: int = 360) -> None:\n"
        "    for i in range(line_count):\n"
        "        shard = i % 16\n"
        "        level = 'DEBUG' if i % 3 != 0 else 'INFO'\n"
        "        print(\n"
        "            f'[{level}] order_id={order_id} trace_seq={i:04d} '\n"
        "            f'shard=wh_{shard:02d} cache_hit=True rtt_ms={4 + (i % 11)}'\n"
        "        )\n",
        encoding="utf-8",
    )

    # BUG 2: Boundary check `available > qty` instead of `available >= qty`
    (src_dir / "inventory.py").write_text(
        '"""Warehouse stock reservation and release manager."""\n\n'
        "from __future__ import annotations\n\n\n"
        "class InventoryManager:\n"
        "    def __init__(self, initial_stock: dict[str, int] | None = None) -> None:\n"
        "        self._stock: dict[str, int] = dict(initial_stock or {})\n\n"
        "    def get_stock(self, sku: str) -> int:\n"
        "        return self._stock.get(sku, 0)\n\n"
        "    def reserve_stock(self, sku: str, qty: int) -> bool:\n"
        "        if qty <= 0:\n"
        '            raise ValueError("qty must be positive")\n'
        "        available = self._stock.get(sku, 0)\n"
        "        # BUG: rejects exact boundary when available == qty\n"
        "        if available > qty:\n"
        "            self._stock[sku] = available - qty\n"
        "            return True\n"
        "        return False\n\n"
        "    def release_stock(self, sku: str, qty: int) -> None:\n"
        "        if qty <= 0:\n"
        '            raise ValueError("qty must be positive")\n'
        "        self._stock[sku] = self._stock.get(sku, 0) + qty\n",
        encoding="utf-8",
    )

    # BUG 1: Applies tax BEFORE subtracting coupon discount
    (src_dir / "pricing.py").write_text(
        '"""Invoice pricing, coupon discounting, and tax calculation."""\n\n'
        "from __future__ import annotations\n\n"
        "from src.config import TAX_RATE\n"
        "from src.models import Coupon, LineItem\n\n\n"
        "def calculate_subtotal(items: list[LineItem]) -> float:\n"
        "    return round(sum(item.unit_price * item.quantity for item in items), 2)\n\n\n"
        "def calculate_discount(subtotal: float, coupon: Coupon | None) -> float:\n"
        "    if coupon is None or subtotal <= 0:\n"
        "        return 0.0\n"
        "    raw_discount = subtotal * (coupon.discount_pct / 100.0)\n"
        "    return round(min(raw_discount, coupon.max_discount_amount), 2)\n\n\n"
        "def calculate_invoice_totals(\n"
        "    items: list[LineItem],\n"
        "    coupon: Coupon | None,\n"
        "    shipping_fee: float,\n"
        ") -> tuple[float, float, float, float]:\n"
        "    subtotal = calculate_subtotal(items)\n"
        "    discount = calculate_discount(subtotal, coupon)\n"
        "    discounted_subtotal = max(0.0, round(subtotal - discount, 2))\n"
        "    # BUG: tax calculated on raw subtotal BEFORE discount instead of discounted_subtotal\n"
        "    tax = round(subtotal * TAX_RATE, 2)\n"
        "    total = round(discounted_subtotal + tax + shipping_fee, 2)\n"
        "    return subtotal, discount, tax, total\n",
        encoding="utf-8",
    )

    # BUG 3: Forgets inventory rollback on failure AND passes shipping_fee=0.0 instead of threshold rule
    (src_dir / "pipeline.py").write_text(
        '"""End-to-end order processing pipeline."""\n\n'
        "from __future__ import annotations\n\n"
        "from src.config import BASE_SHIPPING_FEE, FREE_SHIPPING_THRESHOLD\n"
        "from src.inventory import InventoryManager\n"
        "from src.logger_utils import emit_order_trace_logs\n"
        "from src.models import Invoice, Order\n"
        "from src.pricing import calculate_invoice_totals, calculate_subtotal\n\n\n"
        "def process_order(\n"
        "    order: Order,\n"
        "    inventory: InventoryManager,\n"
        "    simulate_payment_fail: bool = False,\n"
        "    emit_trace: bool = False,\n"
        ") -> Invoice:\n"
        "    if emit_trace:\n"
        "        emit_order_trace_logs(order.order_id, line_count=360)\n\n"
        "    reserved: list[tuple[str, int]] = []\n"
        "    for item in order.items:\n"
        "        if not inventory.reserve_stock(item.sku, item.quantity):\n"
        "            # BUG: forgets to call inventory.release_stock for previously reserved items\n"
        "            return Invoice(\n"
        "                order_id=order.order_id,\n"
        "                subtotal=0.0,\n"
        "                discount=0.0,\n"
        "                tax=0.0,\n"
        "                shipping=0.0,\n"
        "                total=0.0,\n"
        '                status="REJECTED_OUT_OF_STOCK",\n'
        "            )\n"
        "        reserved.append((item.sku, item.quantity))\n"
        "\n"
        "    if simulate_payment_fail:\n"
        "        # BUG: forgets to release reserved stock when payment fails\n"
        "        return Invoice(\n"
        "            order_id=order.order_id,\n"
        "            subtotal=0.0,\n"
        "            discount=0.0,\n"
        "            tax=0.0,\n"
        "            shipping=0.0,\n"
        "            total=0.0,\n"
        '            status="FAILED_PAYMENT",\n'
        "        )\n"
        "\n"
        "    subtotal_check = calculate_subtotal(order.items)\n"
        "    # BUG: always passes shipping_fee=0.0 instead of checking FREE_SHIPPING_THRESHOLD\n"
        "    shipping_fee = 0.0\n"
        "    subtotal, discount, tax, total = calculate_invoice_totals(\n"
        "        order.items,\n"
        "        order.coupon,\n"
        "        shipping_fee,\n"
        "    )\n"
        "    _ = (subtotal_check, BASE_SHIPPING_FEE, FREE_SHIPPING_THRESHOLD)\n"
        "    return Invoice(\n"
        "        order_id=order.order_id,\n"
        "        subtotal=subtotal,\n"
        "        discount=discount,\n"
        "        tax=tax,\n"
        "        shipping=shipping_fee,\n"
        "        total=total,\n"
        '        status="CONFIRMED",\n'
        "    )\n",
        encoding="utf-8",
    )

    (tests_dir / "conftest.py").write_text(
        "import sys\n"
        "from pathlib import Path\n\n"
        "ROOT = Path(__file__).resolve().parents[1]\n"
        "if str(ROOT) not in sys.path:\n"
        "    sys.path.insert(0, str(ROOT))\n",
        encoding="utf-8",
    )

    (tests_dir / "test_inventory.py").write_text(
        "from src.inventory import InventoryManager\n\n\n"
        "def test_reserve_partial_stock() -> None:\n"
        '    inv = InventoryManager({"SKU_A": 10})\n'
        '    assert inv.reserve_stock("SKU_A", 4) is True\n'
        '    assert inv.get_stock("SKU_A") == 6\n\n\n'
        "def test_release_restores_stock() -> None:\n"
        '    inv = InventoryManager({"SKU_A": 2})\n'
        '    inv.release_stock("SKU_A", 3)\n'
        '    assert inv.get_stock("SKU_A") == 5\n\n\n'
        "def test_reserve_exact_remaining_stock() -> None:\n"
        '    inv = InventoryManager({"SKU_EXACT": 5})\n'
        '    assert inv.reserve_stock("SKU_EXACT", 5) is True\n'
        '    assert inv.get_stock("SKU_EXACT") == 0\n',
        encoding="utf-8",
    )

    (tests_dir / "test_pricing.py").write_text(
        "from src.models import Coupon, LineItem\n"
        "from src.pricing import calculate_invoice_totals\n\n\n"
        "def test_no_coupon_invoice() -> None:\n"
        '    items = [LineItem("SKU_1", 50.0, 2)]\n'
        "    subtotal, discount, tax, total = calculate_invoice_totals(items, None, 15.0)\n"
        "    assert (subtotal, discount, tax, total) == (100.0, 0.0, 10.0, 125.0)\n\n\n"
        "def test_coupon_cap_respected() -> None:\n"
        '    items = [LineItem("SKU_1", 100.0, 2)]\n'
        '    coupon = Coupon("BIG50", discount_pct=50.0, max_discount_amount=30.0)\n'
        "    subtotal, discount, _, _ = calculate_invoice_totals(items, coupon, 0.0)\n"
        "    assert subtotal == 200.0\n"
        "    assert discount == 30.0\n\n\n"
        "def test_tax_applied_after_discount() -> None:\n"
        '    items = [LineItem("SKU_1", 100.0, 1)]\n'
        '    coupon = Coupon("SAVE20", discount_pct=20.0, max_discount_amount=50.0)\n'
        "    subtotal, discount, tax, total = calculate_invoice_totals(items, coupon, 0.0)\n"
        "    assert subtotal == 100.0\n"
        "    assert discount == 20.0\n"
        "    assert tax == 8.0, f'Expected tax=8.0 on discounted 80.0, got {tax}'\n"
        "    assert total == 88.0\n",
        encoding="utf-8",
    )

    (tests_dir / "test_pipeline.py").write_text(
        "from src.inventory import InventoryManager\n"
        "from src.models import Coupon, LineItem, Order\n"
        "from src.pipeline import process_order\n\n\n"
        "def test_successful_free_shipping_order() -> None:\n"
        '    inv = InventoryManager({"SKU_PRO": 10})\n'
        '    order = Order("ORD-FREE", [LineItem("SKU_PRO", 250.0, 1)])\n'
        "    inv_out = process_order(order, inv)\n"
        '    assert inv_out.status == "CONFIRMED"\n'
        "    assert inv_out.shipping == 0.0\n"
        "    assert inv_out.total == 275.0\n"
        '    assert inv.get_stock("SKU_PRO") == 9\n\n\n'
        "def test_small_order_charges_shipping_after_noisy_logs() -> None:\n"
        '    inv = InventoryManager({"SKU_STD": 10})\n'
        '    order = Order("ORD-NOISY-991", [LineItem("SKU_STD", 50.0, 2)], coupon=Coupon("TEN", 10.0, 50.0))\n'
        "    inv_out = process_order(order, inv, emit_trace=True)\n"
        '    assert inv_out.status == "CONFIRMED"\n'
        "    assert inv_out.shipping == 15.0, f'Expected shipping=15.0 for subtotal<200, got {inv_out.shipping}'\n"
        "    assert inv_out.tax == 9.0\n"
        "    assert inv_out.total == 114.0\n\n\n"
        "def test_failed_order_rolls_back_reserved_stock() -> None:\n"
        '    inv = InventoryManager({"SKU_A": 5, "SKU_B": 1})\n'
        '    order1 = Order("ORD-OOS", [LineItem("SKU_A", 20.0, 2), LineItem("SKU_B", 30.0, 5)])\n'
        "    res1 = process_order(order1, inv)\n"
        '    assert res1.status == "REJECTED_OUT_OF_STOCK"\n'
        '    assert inv.get_stock("SKU_A") == 5, f"Stock leak on SKU_A: got {inv.get_stock(\'SKU_A\')}"\n\n'
        '    order2 = Order("ORD-PAYFAIL", [LineItem("SKU_A", 20.0, 3)])\n'
        "    res2 = process_order(order2, inv, simulate_payment_fail=True)\n"
        '    assert res2.status == "FAILED_PAYMENT"\n'
        '    assert inv.get_stock("SKU_A") == 5, f"Stock leak on payment fail: got {inv.get_stock(\'SKU_A\')}"\n',
        encoding="utf-8",
    )

    subprocess.run(["git", "init"], cwd=str(project_dir), check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "stress@smca.local"], cwd=str(project_dir), check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "SMCA Stress"], cwd=str(project_dir), check=True, capture_output=True)
    subprocess.run(["git", "add", "."], cwd=str(project_dir), check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init 9-file stress project"], cwd=str(project_dir), check=True, capture_output=True)


class _BriefingTrackerLLMProxy:
    """Wrapper đo max_planner_briefing_tokens thực nhận mà không sửa AgentOrchestrator."""

    def __init__(self, inner: Any, verbose: bool = False) -> None:
        self._inner = inner
        self._verbose = verbose
        self.max_planner_briefing_tokens: int = 0
        self.briefing_tokens_history: list[int] = []

    def generate_plan(
        self,
        system_prompt: str,
        user_goal: str,
        briefing_xml: str,
        capability_domains: Sequence[str],
    ) -> ExecutionPlan:
        tok = estimate_token_count(briefing_xml)
        self.briefing_tokens_history.append(tok)
        self.max_planner_briefing_tokens = max(self.max_planner_briefing_tokens, tok)
        plan = self._inner.generate_plan(
            system_prompt=system_prompt,
            user_goal=user_goal,
            briefing_xml=briefing_xml,
            capability_domains=capability_domains,
        )
        if self._verbose:
            print(
                f"  [Planner] briefing={tok} tok -> plan={plan.plan_id} "
                f"({len(plan.steps)} steps): {plan.rationale_summary[:100]}",
                flush=True,
            )
        return plan

    def decide_executor_action(self, *args: Any, **kwargs: Any) -> ExecutorAction:
        action = self._inner.decide_executor_action(*args, **kwargs)
        if self._verbose:
            step = kwargs.get("step") or (args[1] if len(args) > 1 else None)
            sid = getattr(step, "step_id", "?")
            print(
                f"    [Executor:{sid}] {action.action_type} skill={action.skill_id} args={action.arguments}",
                flush=True,
            )
        return action

    def synthesize_final_response(self, *args: Any, **kwargs: Any) -> str:
        return self._inner.synthesize_final_response(*args, **kwargs)


class MockStressWorkspaceLLMClient:
    """Mock client mô phỏng đầy đủ chẩn đoán -> vá 3 file -> re-test toàn bộ 9 test cases."""

    def __init__(self) -> None:
        self._plan_calls = 0
        self.total_calls = 0
        self.usage_metadata = {"promptTokenCount": 0, "candidatesTokenCount": 0}

    def generate_plan(
        self,
        system_prompt: str,
        user_goal: str,
        briefing_xml: str,
        capability_domains: Sequence[str],
    ) -> ExecutionPlan:
        self.total_calls += 1
        self._plan_calls += 1
        if self._plan_calls == 1:
            return ExecutionPlan(
                plan_id="stress_plan_1",
                rationale_summary="Run pytest across the workspace to locate all failing test cases.",
                steps=[
                    PlanStep(
                        step_id="step_run_pytest",
                        intent="Run pytest across tests to inspect all failing assertions",
                        expected_outcome="Collect failing test locations",
                        anchor_hints=["tests"],
                    )
                ],
            )
        return ExecutionPlan(
            plan_id="stress_plan_2",
            rationale_summary="Fix boundary bug in inventory.py, tax order in pricing.py, and rollback+shipping in pipeline.py.",
            steps=[
                PlanStep(
                    step_id="step_fix_inventory",
                    intent="Read src/inventory.py and patch boundary bug with fs_write_patch",
                    expected_outcome="test_inventory.py bug fixed",
                    anchor_hints=["src/inventory.py", "reserve_stock"],
                ),
                PlanStep(
                    step_id="step_fix_pricing",
                    intent="Read src/pricing.py and patch tax calculation with fs_write_patch",
                    expected_outcome="test_pricing.py bug fixed",
                    anchor_hints=["src/pricing.py", "calculate_invoice_totals"],
                ),
                PlanStep(
                    step_id="step_fix_pipeline",
                    intent="Read src/pipeline.py and patch rollback and shipping threshold with fs_write_patch",
                    expected_outcome="test_pipeline.py bugs fixed",
                    anchor_hints=["src/pipeline.py", "process_order"],
                ),
                PlanStep(
                    step_id="step_verify_all",
                    intent="Check git status diff and run pytest on all tests to confirm 100% pass",
                    expected_outcome="EXIT_CODE=0 with all 9 tests passing",
                    anchor_hints=["tests"],
                ),
            ],
        )

    def decide_executor_action(
        self,
        system_prompt: str,
        step: PlanStep,
        plan_header: str,
        unlocked_tool_schemas: Sequence[dict[str, Any]],
        scratchpad: Sequence[dict[str, Any]],
    ) -> ExecutorAction:
        self.total_calls += 1
        called = [item.get("tool") for item in scratchpad if item.get("kind") == "observation"]

        if step.step_id == "step_run_pytest":
            if "run_pytest_target" not in called:
                return ExecutorAction(
                    action_type="CALL_TOOL",
                    skill_id="run_pytest_target",
                    arguments={"target": "."},
                )
            return ExecutorAction(action_type="COMPLETE_STEP", summary="Initial pytest completed.")

        if step.step_id == "step_fix_inventory":
            if "fs_read_file" not in called:
                return ExecutorAction(
                    action_type="CALL_TOOL",
                    skill_id="fs_read_file",
                    arguments={"path": "src/inventory.py", "start_line": 1, "end_line": 60},
                )
            if "fs_write_patch" not in called:
                return ExecutorAction(
                    action_type="CALL_TOOL",
                    skill_id="fs_write_patch",
                    arguments={
                        "path": "src/inventory.py",
                        "old_text": "        # BUG: rejects exact boundary when available == qty\n        if available > qty:",
                        "new_text": "        if available >= qty:",
                    },
                )
            return ExecutorAction(action_type="COMPLETE_STEP", summary="Fixed >= check in src/inventory.py.")

        if step.step_id == "step_fix_pricing":
            if "fs_read_file" not in called:
                return ExecutorAction(
                    action_type="CALL_TOOL",
                    skill_id="fs_read_file",
                    arguments={"path": "src/pricing.py", "start_line": 1, "end_line": 60},
                )
            if "fs_write_patch" not in called:
                return ExecutorAction(
                    action_type="CALL_TOOL",
                    skill_id="fs_write_patch",
                    arguments={
                        "path": "src/pricing.py",
                        "old_text": "    # BUG: tax calculated on raw subtotal BEFORE discount instead of discounted_subtotal\n    tax = round(subtotal * TAX_RATE, 2)",
                        "new_text": "    tax = round(discounted_subtotal * TAX_RATE, 2)",
                    },
                )
            return ExecutorAction(action_type="COMPLETE_STEP", summary="Fixed post-discount tax in src/pricing.py.")

        if step.step_id == "step_fix_pipeline":
            if "fs_read_file" not in called:
                return ExecutorAction(
                    action_type="CALL_TOOL",
                    skill_id="fs_read_file",
                    arguments={"path": "src/pipeline.py", "start_line": 1, "end_line": 100},
                )
            if "fs_write_patch" not in called:
                return ExecutorAction(
                    action_type="CALL_TOOL",
                    skill_id="fs_write_patch",
                    arguments={
                        "path": "src/pipeline.py",
                        "old_text": (
                            "        if not inventory.reserve_stock(item.sku, item.quantity):\n"
                            "            # BUG: forgets to call inventory.release_stock for previously reserved items\n"
                            "            return Invoice(\n"
                            "                order_id=order.order_id,\n"
                            "                subtotal=0.0,\n"
                            "                discount=0.0,\n"
                            "                tax=0.0,\n"
                            "                shipping=0.0,\n"
                            "                total=0.0,\n"
                            '                status="REJECTED_OUT_OF_STOCK",\n'
                            "            )\n"
                            "        reserved.append((item.sku, item.quantity))\n\n"
                            "    if simulate_payment_fail:\n"
                            "        # BUG: forgets to release reserved stock when payment fails\n"
                            "        return Invoice(\n"
                            "            order_id=order.order_id,\n"
                            "            subtotal=0.0,\n"
                            "            discount=0.0,\n"
                            "            tax=0.0,\n"
                            "            shipping=0.0,\n"
                            "            total=0.0,\n"
                            '            status="FAILED_PAYMENT",\n'
                            "        )\n\n"
                            "    subtotal_check = calculate_subtotal(order.items)\n"
                            "    # BUG: always passes shipping_fee=0.0 instead of checking FREE_SHIPPING_THRESHOLD\n"
                            "    shipping_fee = 0.0"
                        ),
                        "new_text": (
                            "        if not inventory.reserve_stock(item.sku, item.quantity):\n"
                            "            for rel_sku, rel_qty in reserved:\n"
                            "                inventory.release_stock(rel_sku, rel_qty)\n"
                            "            return Invoice(\n"
                            "                order_id=order.order_id,\n"
                            "                subtotal=0.0,\n"
                            "                discount=0.0,\n"
                            "                tax=0.0,\n"
                            "                shipping=0.0,\n"
                            "                total=0.0,\n"
                            '                status="REJECTED_OUT_OF_STOCK",\n'
                            "            )\n"
                            "        reserved.append((item.sku, item.quantity))\n\n"
                            "    if simulate_payment_fail:\n"
                            "        for rel_sku, rel_qty in reserved:\n"
                            "            inventory.release_stock(rel_sku, rel_qty)\n"
                            "        return Invoice(\n"
                            "            order_id=order.order_id,\n"
                            "            subtotal=0.0,\n"
                            "            discount=0.0,\n"
                            "            tax=0.0,\n"
                            "            shipping=0.0,\n"
                            "            total=0.0,\n"
                            '            status="FAILED_PAYMENT",\n'
                            "        )\n\n"
                            "    subtotal_check = calculate_subtotal(order.items)\n"
                            "    shipping_fee = 0.0 if subtotal_check >= FREE_SHIPPING_THRESHOLD else BASE_SHIPPING_FEE"
                        ),
                    },
                )
            return ExecutorAction(action_type="COMPLETE_STEP", summary="Fixed rollback and shipping fee in src/pipeline.py.")

        if step.step_id == "step_verify_all":
            if "git_status_diff" not in called:
                return ExecutorAction(
                    action_type="CALL_TOOL",
                    skill_id="git_status_diff",
                    arguments={"include_diff": False},
                )
            if "run_pytest_target" not in called:
                return ExecutorAction(
                    action_type="CALL_TOOL",
                    skill_id="run_pytest_target",
                    arguments={"target": "."},
                )
            last_obs = scratchpad[-1]["content"] if scratchpad else ""
            if "EXIT_CODE=0" in last_obs:
                return ExecutorAction(
                    action_type="COMPLETE_STEP",
                    summary="Verified git status and confirmed EXIT_CODE=0 (all 9 tests passed).",
                )
            return ExecutorAction(action_type="BLOCKED", summary=f"Tests still failing: {last_obs}")

        return ExecutorAction(action_type="COMPLETE_STEP", summary=f"Done {step.step_id}")

    def synthesize_final_response(
        self,
        user_input: str,
        briefing_xml: str,
        step_outcomes: Sequence[StepExecutionOutcome],
    ) -> str:
        self.total_calls += 1
        return "\n".join(
            f"- {o.step_id} [{o.status}] tools={list(o.invoked_skills)}: {o.executor_summary}"
            for o in step_outcomes
        )


def run_stress_demo(
    provider: str = "mock",
    base_url: str | None = None,
    api_key: str | None = None,
    model: str | None = None,
    max_replans: int = 6,
    max_tool_calls: int = 8,
    keep_workspace: bool = False,
) -> int:
    cfg = AppConfig.from_yaml(Path("configs/default_mvp.yaml"))
    base_dir = Path(tempfile.mkdtemp(prefix="smca_stress_ws_"))
    project_dir = base_dir / "order_system"
    memory_dir = base_dir / "smca_memory"
    _scaffold_stress_project(project_dir)

    store = RawMemoryStore(memory_dir)
    try:
        idx = UnifiedStateIndex(d_route=cfg.ssm.d_route)
        backbone = PurePyTorchSelectiveSSM(
            d_model=cfg.ssm.d_model,
            d_state=cfg.ssm.d_state,
            num_layers=cfg.ssm.num_layers,
        )
        embedder = build_embedder(cfg.embedder)
        engine = SSMContextEngine(
            raw_store=store,
            unified_index=idx,
            backbone=backbone,
            embedder=embedder,
            d_route=cfg.ssm.d_route,
        )
        router = SkillRouter(
            ssm_engine=engine,
            raw_store=store,
            unified_index=idx,
            embedder=embedder,
            replan_surprise_threshold=cfg.routing.replan_surprise_threshold,
        )
        register_builtin_memory_skills(router, engine, store)
        for desc, fn in build_real_workspace_skills(project_dir):
            router.register_skill(desc, fn)

        resolved_base_url: str | None = None
        resolved_model: str = "mock"
        raw_llm: Any

        if provider == "gemini":
            resolved_key = (api_key or os.environ.get("GEMINI_API_KEY", "")).strip()
            if not resolved_key:
                raise SystemExit("ERROR: --provider gemini requires --api-key or GEMINI_API_KEY.")
            resolved_model = model or os.environ.get("GEMINI_MODEL", "gemini-flash-lite-latest")
            raw_llm = GeminiLLMClient(api_key=resolved_key, model=resolved_model)
        elif provider == "openai":
            resolved_base_url = (base_url or os.environ.get("OPENAI_BASE_URL", "")).strip() or None
            resolved_key = (api_key or os.environ.get("OPENAI_API_KEY", "not-needed")).strip()
            resolved_model = model or os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
            print(
                f"OpenAI-Compatible Gateway -> base_url={resolved_base_url or 'https://api.openai.com/v1'} "
                f"model={resolved_model}"
            )
            raw_llm = OpenAICompatibleLLMClient(
                model=resolved_model,
                api_key=resolved_key,
                base_url=resolved_base_url,
            )
        else:
            raw_llm = MockStressWorkspaceLLMClient()

        llm_proxy = _BriefingTrackerLLMProxy(raw_llm, verbose=(provider != "mock"))
        orch = AgentOrchestrator(
            raw_store=store,
            ssm_engine=engine,
            skill_router=router,
            planner_llm=llm_proxy,
            executor_llm=llm_proxy,
            max_replans_per_turn=max_replans,
            max_tool_calls_per_step=max_tool_calls,
            planner_token_budget=cfg.orchestrator.planner_token_budget,
        )

        result = orch.run_turn(ZERO_HINT_GOAL)

        verify_proc = subprocess.run(
            [sys.executable, "-m", "pytest", "-v"],
            cwd=str(project_dir),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
        )

        passed_count = verify_proc.stdout.count(" PASSED")
        failed_count = verify_proc.stdout.count(" FAILED")
        usage = getattr(raw_llm, "usage_metadata", {"promptTokenCount": 0, "candidatesTokenCount": 0})
        total_calls = getattr(raw_llm, "total_calls", 0)
        active_model = getattr(raw_llm, "active_model", resolved_model)

        print(f"\n================ SMCA MULTI-FILE STRESS-TEST SUMMARY ({provider}) ================")
        print(f"Workspace Dir              : {project_dir}")
        print(f"Provider / Model           : {provider} / {active_model}" + (f" ({resolved_base_url})" if resolved_base_url else ""))
        print(f"Registered Skills          : {len(router._descriptors)} ({router.get_total_registered_schema_tokens()} schema tokens)")
        print(f"Plans Executed             : {len(result.executed_plans)} (replan_count={result.replan_count})")
        print("Step Execution Trace:")
        for o in result.step_outcomes:
            print(
                f"  - {o.step_id} [{o.status}] skills={list(o.invoked_skills)} "
                f"max_surprise={o.max_surprise_observed:.3f}"
            )
        print(f"Max Planner Briefing Tokens: {llm_proxy.max_planner_briefing_tokens} / {cfg.orchestrator.planner_token_budget} (history={llm_proxy.briefing_tokens_history})")
        print(f"Total API Calls & Tokens   : {total_calls} calls | prompt={usage.get('promptTokenCount', 0)} | completion={usage.get('candidatesTokenCount', 0)}")
        print(f"Independent Pytest Exit    : {verify_proc.returncode} (passed={passed_count}, failed={failed_count})")
        print(f"Independent Pytest Tail    :\n{verify_proc.stdout.strip().splitlines()[-1] if verify_proc.stdout.strip() else ''}")
        print(f"Final Agent Response:\n{result.final_response}")
        print("====================================================================================")

        return 0 if verify_proc.returncode == 0 else 1
    finally:
        store.close()
        if not keep_workspace:
            shutil.rmtree(base_dir, ignore_errors=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SMCA multi-file stress test.")
    parser.add_argument("--provider", choices=["mock", "gemini", "openai"], default="mock")
    parser.add_argument("--base-url", type=str, default=None, help="Override OPENAI_BASE_URL (e.g. 9router endpoint)")
    parser.add_argument("--api-key", type=str, default=None, help="Override GEMINI_API_KEY or OPENAI_API_KEY")
    parser.add_argument("--model", type=str, default=None, help="Override model ID (or OPENAI_MODEL / GEMINI_MODEL)")
    parser.add_argument("--max-replans", type=int, default=6)
    parser.add_argument("--max-tool-calls", type=int, default=8)
    parser.add_argument("--keep-workspace", action="store_true")
    args = parser.parse_args()
    raise SystemExit(
        run_stress_demo(
            provider=args.provider,
            base_url=args.base_url,
            api_key=args.api_key,
            model=args.model,
            max_replans=args.max_replans,
            max_tool_calls=args.max_tool_calls,
            keep_workspace=args.keep_workspace,
        )
    )


if __name__ == "__main__":
    main()
