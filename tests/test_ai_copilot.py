"""Comprehensive unit, MCP installer, and PySide6 GUI tests for FilterBench AI Copilot."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtCore import QPoint
from PySide6.QtWidgets import QApplication

from filterbench.ai.client import (
    normalize_ask_user_payload,
    parse_inline_question_options,
    run_copilot_turn,
)
from filterbench.ai.commands import (
    expand_workflow_command,
    filter_slash_commands,
    parse_slash_command,
)
from filterbench.ai.config import (
    EXAMPLE_MODELS_CONFIG_JSON,
    ModelEndpoint,
    ThreadStore,
    import_models_json,
    is_example_models_config,
    parse_opencode_config,
    strip_example_models_from_config,
    thread_artifacts_dir,
    upsert_provider_models_in_config,
)
from filterbench.ai.context import (
    compact_thread_messages,
    compute_context_usage,
    extract_usage_tokens,
    format_context_limit,
)
from filterbench.ai.mcp_install import (
    MCP_HARNESS_IDS,
    MCP_SERVER_KEY,
    build_harness_mcp_snippet,
    inspect_mcp_harness,
    install_mcp_harness,
    remove_mcp_harness,
)
from filterbench.ai.permissions import (
    classify_endpoint_scope,
    classify_tool_permissions,
    default_ai_permissions,
    evaluate_permission,
)
from filterbench.ai.tools import (
    ALL_TOOL_NAMES,
    EXTENDED_TOOL_NAMES,
    MUTATING_TOOL_NAMES,
    OPENAI_TOOL_SCHEMAS,
    REQUIRED_TOOL_NAMES,
    dispatch_tool,
)
from filterbench.ai.web_tools import dispatch_interactive_tool
from filterbench.cli import main as cli_main
from filterbench.settings import AppSettings, load_settings, save_settings


@pytest.fixture(scope="module")
def qt_app():
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


# ---------------------------------------------------------------------------
# 1. Headless Boundary & Settings Schema
# ---------------------------------------------------------------------------


def test_ai_kernel_and_mcp_server_import_without_qt_or_matplotlib():
    code = (
        "import sys; "
        "import filterbench.ai, filterbench.mcp_server; "
        "assert 'PySide6' not in sys.modules, 'PySide6 leaked'; "
        "assert 'matplotlib' not in sys.modules, 'matplotlib leaked'; "
        "print('CLEAN')"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "CLEAN" in proc.stdout


def test_settings_ai_fields_round_trip_and_clamping(tmp_path: Path):
    cfg = tmp_path / "settings.json"
    s = AppSettings(
        right_panel_mode="copilot",
        ai_opencode_config='{"provider":{"p":{"options":{"baseURL":"http://localhost:11434/v1"},"models":{"m":{"name":"M"}}}}}',
        ai_active_model="p/m",
        ai_reasoning_effort="high",
        ai_max_steps=18,
        ai_workspace_dir=str(tmp_path / "ai_ws"),
        ai_permissions={
            "workspace_write": "auto",
            "external_files": "deny",
            "local_network": "auto",
            "internet": "ask",
        },
    )
    save_settings(s, cfg)
    loaded = load_settings(cfg)
    assert loaded.right_panel_mode == "copilot"
    assert loaded.ai_active_model == "p/m"
    assert loaded.ai_reasoning_effort == "high"
    assert loaded.ai_max_steps == 18
    assert loaded.ai_workspace_dir == str(tmp_path / "ai_ws")
    assert loaded.ai_permissions["external_files"] == "deny"

    clamped = AppSettings(
        right_panel_mode="bogus",
        ai_reasoning_effort="ultra",
        ai_max_steps=999,
        ai_permissions={"workspace_write": "invalid", "internet": "deny"},
    ).normalized()
    assert clamped.right_panel_mode == "copilot"
    assert clamped.ai_reasoning_effort == "auto"
    assert clamped.ai_max_steps == 99
    assert AppSettings().normalized().ai_max_steps == 32
    assert clamped.ai_permissions["workspace_write"] == "auto"
    assert clamped.ai_permissions["internet"] == "deny"


# ---------------------------------------------------------------------------
# 2. Config, Empty-by-Default Models, Universal Importer & ThreadStore
# ---------------------------------------------------------------------------


def test_empty_default_config_and_example_stripping():
    assert AppSettings().ai_opencode_config == ""
    assert is_example_models_config(EXAMPLE_MODELS_CONFIG_JSON) is True
    assert strip_example_models_from_config(EXAMPLE_MODELS_CONFIG_JSON) == ""

    # Adding a real provider strips example placeholder automatically
    merged, primary_key = upsert_provider_models_in_config(
        EXAMPLE_MODELS_CONFIG_JSON,
        provider_id="local-ollama",
        provider_name="Ollama",
        base_url="http://127.0.0.1:11434/v1",
        api_key="",
        models=[
            {"id": "qwen3:32b", "name": "Qwen3 32B", "context_limit": 131072},
            {"id": "deepseek-r1:14b", "name": "DeepSeek R1 14B", "context_limit": 65536},
        ],
        set_default=True,
    )
    assert primary_key == "local-ollama/qwen3:32b"
    parsed = parse_opencode_config(merged)
    assert not parsed.error
    assert len(parsed.models) == 2
    assert all(m.provider_id == "local-ollama" for m in parsed.models)


def test_universal_import_models_json_formats():
    # Flat simple JSON (URL + API key + single model)
    flat = json.dumps(
        {
            "baseURL": "https://api.deepseek.com/v1",
            "apiKey": "sk-test-123",
            "model": "deepseek-reasoner",
        }
    )
    merged, count = import_models_json(flat, "")
    assert count == 1
    parsed = parse_opencode_config(merged)
    assert not parsed.error
    assert len(parsed.models) == 1
    assert parsed.models[0].model_id == "deepseek-reasoner"

    # Array of endpoints merged into existing config
    arr = json.dumps(
        [
            {
                "name": "Local LM Studio",
                "base_url": "http://127.0.0.1:1234/v1",
                "models": ["qwen2.5-coder-32b"],
            }
        ]
    )
    merged2, count2 = import_models_json(arr, merged, merge=True)
    assert count2 == 1
    parsed2 = parse_opencode_config(merged2)
    assert not parsed2.error
    assert len(parsed2.models) == 2


def test_model_endpoint_effort_resolution():
    ep = ModelEndpoint(
        key="openai/o3-mini",
        provider_id="openai",
        provider_name="OpenAI",
        model_id="o3-mini",
        model_name="o3-mini",
        base_url="https://api.openai.com/v1",
        api_key="sk-test",
    )
    levels = ep.available_effort_levels()
    assert "auto" in levels and "high" in levels
    assert ep.resolve_effort_payload("auto") == {}
    assert ep.resolve_effort_payload("high") == {"reasoning_effort": "high"}
    assert ep.resolve_effort_payload("xhigh") == {"reasoning_effort": "xhigh"}

    ep_or = ModelEndpoint(
        key="openrouter/anthropic/claude-sonnet-4",
        provider_id="openrouter",
        provider_name="OpenRouter",
        model_id="anthropic/claude-sonnet-4",
        model_name="Claude Sonnet 4",
        base_url="https://openrouter.ai/api/v1",
        api_key="sk-or",
    )
    assert ep_or.resolve_effort_payload("medium") == {"reasoning_effort": "medium"}


def test_thread_store_crud_and_artifacts_dir(tmp_path: Path):
    store = ThreadStore(tmp_path / "threads")
    t1 = store.create_thread("Alpha Filter", model_key="p/m1")
    t2 = store.create_thread("Beta Filter", model_key="p/m2")
    t1.pinned = True
    store.save_thread(t1)
    listed = store.list_threads()
    assert [t.id for t in listed] == [t1.id, t2.id]

    art = thread_artifacts_dir(t1, workspace_root=tmp_path / "ws", create=True)
    assert art.exists() and art.is_dir()
    assert str(tmp_path / "ws") in str(art)

    store.delete_thread(t1.id)
    assert [t.id for t in store.list_threads()] == [t2.id]


# ---------------------------------------------------------------------------
# 3. Context Formatting, Auto-Compaction, Permissions & Slash Commands
# ---------------------------------------------------------------------------


def test_binary_context_limit_formatting_and_compaction():
    assert format_context_limit(8192) == "8K"
    assert format_context_limit(16384) == "16K"
    assert format_context_limit(32768) == "32K"
    assert format_context_limit(65536) == "64K"
    assert format_context_limit(131072) == "128K"
    assert format_context_limit(262144) == "256K"
    assert format_context_limit(524288) == "512K"
    assert format_context_limit(1048576) == "1M"
    assert format_context_limit(2097152) == "2M"

    usage = extract_usage_tokens({"usage": {"prompt_tokens": 1200, "completion_tokens": 300, "total_tokens": 1500}})
    assert usage["total_tokens"] == 1500

    msgs: list[dict[str, Any]] = []
    for i in range(8):
        msgs.append({"role": "user", "content": f"Design filter iteration {i} at {10 + i} MHz with Q_L=120."})
        msgs.append(
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": f"call_{i}",
                        "type": "function",
                        "function": {"name": "fb_design_analog", "arguments": "{}"},
                    }
                ],
            }
        )
        msgs.append({"role": "tool", "tool_call_id": f"call_{i}", "name": "fb_design_analog", "content": '{"ok": true}'})
        msgs.append({"role": "assistant", "content": f"Completed iteration {i} with IL 0.4 dB and S11 -22 dB."})

    cu = compute_context_usage(msgs, system_prompt="sys", tool_schemas=OPENAI_TOOL_SCHEMAS, context_limit=8192)
    assert cu.used_tokens > 0 and cu.context_limit == 8192

    res = compact_thread_messages(msgs, request_fn=None)
    assert res.compacted is True
    assert len(res.messages) < len(msgs)
    assert res.messages[0].get("_compacted") is True
    assert all(m.get("role") != "tool" for m in res.messages[:2])


def test_permissions_classification_and_evaluation(tmp_path: Path):
    assert classify_endpoint_scope("http://127.0.0.1:11434/v1") == "local_network"
    assert classify_endpoint_scope("http://localhost:1234/v1") == "local_network"
    assert classify_endpoint_scope("http://192.168.1.42:8000/v1") == "local_network"
    assert classify_endpoint_scope("https://api.openai.com/v1") == "internet"

    ws = tmp_path / "ws"
    ws.mkdir()
    inside = ws / "lpf.fbench.json"
    outside = tmp_path / "outside.fbench.json"

    req_in = classify_tool_permissions("fb_design_analog", {"project_path": str(inside)}, artifacts_dir=str(ws))
    assert any(r["scope"] == "workspace_write" for r in req_in)
    req_out = classify_tool_permissions("fb_design_analog", {"project_path": str(outside)}, artifacts_dir=str(ws))
    assert any(r["scope"] == "external_files" for r in req_out)
    req_web = classify_tool_permissions("fb_web_search", {"query": "Murata Q factor"}, artifacts_dir=str(ws))
    assert any(r["scope"] == "internet" for r in req_web)

    perms = default_ai_permissions()
    assert evaluate_permission(perms, "workspace_write", str(inside)) == "allow"
    assert evaluate_permission(perms, "external_files", str(outside)) == "ask"
    assert (
        evaluate_permission(
            perms,
            "external_files",
            str(outside),
            session_grants={("external_files", "*")},
        )
        == "allow"
    )
    assert evaluate_permission({**perms, "internet": "deny"}, "internet", "https://example.com") == "deny"


def test_slash_commands_parsing_and_workflow_expansion():
    spec, cmd, rest = parse_slash_command("/design 58 MHz elliptic N=7")
    assert spec is not None and cmd == "design" and "58 MHz" in rest
    expanded = expand_workflow_command(
        spec,
        rest,
        active_project_path="/tmp/f.fbench.json",
        active_freq_hz=58e6,
    )
    assert "58 MHz" in expanded and "/tmp/f.fbench.json" in expanded

    assert len(filter_slash_commands("/m")) >= 2  # /model, /match, /montecarlo


# ---------------------------------------------------------------------------
# 4. All 13 FilterBench Engineering Tools + Interactive File Tools
# ---------------------------------------------------------------------------


def test_all_13_filterbench_tools_end_to_end(tmp_path: Path):
    assert len(REQUIRED_TOOL_NAMES) == 8
    assert len(EXTENDED_TOOL_NAMES) == 5
    assert len(ALL_TOOL_NAMES) == 13
    assert len(OPENAI_TOOL_SCHEMAS) == 13
    assert "fb_design_analog" in MUTATING_TOOL_NAMES

    # 1. fb_list_presets
    r_pre = dispatch_tool("fb_list_presets", {})
    assert r_pre["ok"] is True and len(r_pre["presets"]) >= 30

    # 2. fb_load_preset
    pre_path = tmp_path / "preset_loaded.fbench.json"
    first_key = r_pre["presets"][0]["key"]
    r_lp = dispatch_tool("fb_load_preset", {"preset_key": first_key, "project_path": str(pre_path)})
    assert r_lp["ok"] is True and pre_path.exists()

    # 3. fb_design_analog (Passive Elliptic N=7 58 MHz with Q_L=130)
    ellip_path = tmp_path / "ellip58.fbench.json"
    r_an = dispatch_tool(
        "fb_design_analog",
        {
            "project_path": str(ellip_path),
            "approx": "elliptic",
            "ftype": "lowpass",
            "order": 7,
            "cutoff_hz": 58e6,
            "rp_db": 0.08,
            "rs_db": 50.0,
            "analog_mode": "lc_pi",
            "r0": 50.0,
            "ql": 130.0,
            "qc": 300.0,
        },
    )
    assert r_an["ok"] is True and ellip_path.exists()
    assert len(r_an["bom"]) >= 7

    # Also test Active Op-Amp cascade synthesis
    act_path = tmp_path / "active_lp.fbench.json"
    r_act = dispatch_tool(
        "fb_design_analog",
        {
            "project_path": str(act_path),
            "approx": "butterworth",
            "ftype": "lowpass",
            "order": 4,
            "cutoff_hz": 1000.0,
            "analog_mode": "active",
        },
    )
    assert r_act["ok"] is True and act_path.exists()

    # 4. fb_design_digital (IIR + FIR)
    iir_path = tmp_path / "iir.fbench.json"
    r_iir = dispatch_tool(
        "fb_design_digital",
        {
            "project_path": str(iir_path),
            "domain": "iir",
            "approx": "butterworth",
            "ftype": "lowpass",
            "order": 4,
            "cutoff_hz": 4000.0,
            "fs_hz": 48000.0,
        },
    )
    assert r_iir["ok"] is True and iir_path.exists()

    fir_path = tmp_path / "fir.fbench.json"
    r_fir = dispatch_tool(
        "fb_design_digital",
        {
            "project_path": str(fir_path),
            "domain": "fir",
            "ftype": "lowpass",
            "cutoff_hz": 6000.0,
            "fs_hz": 48000.0,
            "fir_taps": 51,
            "fir_window": "kaiser",
            "kaiser_beta": 6.0,
        },
    )
    assert r_fir["ok"] is True and fir_path.exists()

    # 5. fb_inspect_project
    r_insp = dispatch_tool("fb_inspect_project", {"project_path": str(ellip_path)})
    assert r_insp["ok"] is True and r_insp["params"]["approx"] == "elliptic"

    # 6. fb_analyze_sweep
    r_sw = dispatch_tool("fb_analyze_sweep", {"project_path": str(ellip_path), "n_points": 201})
    assert r_sw["ok"] is True
    assert r_sw["edge_loss_db"] > 0
    assert r_sw["stopband_min_attenuation_db"] > 35.0

    # 7. fb_time_and_ringing
    r_tr = dispatch_tool("fb_time_and_ringing", {"project_path": str(ellip_path)})
    assert r_tr["ok"] is True
    assert r_tr["step_overshoot_pct"] > 0
    assert r_tr["ringing_severity"].lower() in ("none", "minimal", "low", "moderate", "high", "severe")

    # 8. fb_monte_carlo
    r_mc = dispatch_tool(
        "fb_monte_carlo",
        {"project_path": str(ellip_path), "tol_pct": 2.0, "n_samples": 30, "seed": 7},
    )
    assert r_mc["ok"] is True and r_mc["n_samples"] == 30

    # 9. fb_discrete_fit
    fit_path = tmp_path / "ellip58_fit.fbench.json"
    r_fit = dispatch_tool(
        "fb_discrete_fit",
        {
            "project_path": str(ellip_path),
            "series_l": "E12",
            "series_c": "E24",
            "apply_out_path": str(fit_path),
        },
    )
    assert r_fit["ok"] is True and fit_path.exists()

    # 10. fb_sequence_zeros
    r_sz = dispatch_tool("fb_sequence_zeros", {"project_path": str(ellip_path)})
    assert r_sz["ok"] is True and isinstance(r_sz["best_zero_order"], list)

    # 11. fb_impedance_match
    r_im = dispatch_tool(
        "fb_impedance_match",
        {"rs_ohm": 50.0, "rl_ohm": 200.0, "f0_hz": 100e6, "topology": "pi", "q": 5.0},
    )
    assert r_im["ok"] is True and r_im["verified_s11_db"] < -40.0

    # 12. fb_delay_equalizer
    r_eq = dispatch_tool(
        "fb_delay_equalizer",
        {"project_path": str(ellip_path), "f_low_hz": 5e6, "f_high_hz": 45e6, "n_sections": 2},
    )
    assert r_eq["ok"] is True and r_eq["n_sections"] == 2

    # 13. fb_export_artifact (.s2p, .cir, .csv)
    s2p_out = tmp_path / "ellip58.s2p"
    cir_out = tmp_path / "ellip58.cir"
    csv_out = tmp_path / "ellip58.csv"
    assert dispatch_tool("fb_export_artifact", {"project_path": str(ellip_path), "kind": "s2p", "out_path": str(s2p_out)})["ok"]
    assert dispatch_tool("fb_export_artifact", {"project_path": str(ellip_path), "kind": "spice", "out_path": str(cir_out)})["ok"]
    assert dispatch_tool("fb_export_artifact", {"project_path": str(ellip_path), "kind": "csv", "out_path": str(csv_out)})["ok"]
    assert s2p_out.exists() and cir_out.exists() and csv_out.exists()

    # Interactive folder/file/project tools
    r_ls = dispatch_interactive_tool("fb_list_folder", {"path": str(tmp_path)})
    assert r_ls["ok"] is True and any(e["name"] == "ellip58.s2p" for e in r_ls["entries"])
    r_rd = dispatch_interactive_tool("fb_read_text_file", {"path": str(s2p_out)})
    assert r_rd["ok"] is True and "#" in r_rd["content"]
    opened_path = tmp_path / "opened_copy.fbench.json"
    r_op = dispatch_interactive_tool(
        "fb_open_project", {"source_path": str(ellip_path), "target_path": str(opened_path)}
    )
    assert r_op["ok"] is True and r_op["path"] == str(opened_path) and opened_path.exists()


def test_auto_order_bandpass_and_lowpass_parity_and_trace_summary(tmp_path: Path):
    """Regression: auto_order works identically to GUI for BP & LP, and dense BP grid agrees with sweep."""
    from filterbench.ui.copilot_panel import _trace_summary

    # Bandpass Elliptic 55.1-60.9 MHz, Rs=60 dB @ 87 MHz, Rp=0.5 dB -> true min order is N=3 (NOT 5!)
    bp_path = tmp_path / "ellip_bp_auto.fbench.json"
    r_bp = dispatch_tool(
        "fb_design_analog",
        {
            "project_path": str(bp_path),
            "approx": "elliptic",
            "ftype": "bandpass",
            "order": 5,
            "auto_order_mode": True,
            "cutoff_hz": 55.1e6,
            "cutoff2_hz": 60.9e6,
            "fstop_hz": 87.0e6,
            "rp_db": 0.5,
            "rs_db": 60.0,
            "analog_mode": "lc_t",
            "r0": 50.0,
            "ql": 120.0,
            "qc": 300.0,
            "dcr_ohm": 0.15,
            "srf_hz": 500e6,
            "esl_h": 3e-10,
            "eseries_l": "E96",
            "eseries_c": "E96",
        },
    )
    assert r_bp["ok"] is True
    assert r_bp["order"] == 3
    assert len(r_bp["bom"]) == 6
    assert r_bp["metrics"]["center_s21_db"] > -3.0
    assert r_bp["metrics"]["stopband_min_attenuation_db"] > 59.5

    # fb_analyze_sweep agrees closely with fb_design_analog metrics
    r_sw = dispatch_tool("fb_analyze_sweep", {"project_path": str(bp_path)})
    assert r_sw["ok"] is True
    assert abs(r_sw["edge_loss_db"] - r_bp["metrics"]["edge_loss_db"]) < 0.25
    assert abs(r_sw["stopband_min_attenuation_db"] - r_bp["metrics"]["stopband_min_attenuation_db"]) < 0.5

    # Lowpass auto_order also works cleanly without TypeError
    lp_path = tmp_path / "ellip_lp_auto.fbench.json"
    r_lp = dispatch_tool(
        "fb_design_analog",
        {
            "project_path": str(lp_path),
            "approx": "elliptic",
            "ftype": "lowpass",
            "order": 3,
            "auto_order_mode": True,
            "cutoff_hz": 58e6,
            "fstop_hz": 87e6,
            "rp_db": 0.5,
            "rs_db": 60.0,
            "analog_mode": "lc_pi",
        },
    )
    assert r_lp["ok"] is True
    assert r_lp["order"] in (5, 7) and r_lp["order"] % 2 == 1

    # fb_time_and_ringing on bandpass must NOT explode step_overshoot_pct (DC gain = 0 -> None)
    r_bp_tr = dispatch_tool("fb_time_and_ringing", {"project_path": str(bp_path)})
    assert r_bp_tr["ok"] is True
    assert r_bp_tr["step_overshoot_pct"] is None
    assert r_bp_tr["step_peak_abs"] > 0.0

    # _trace_summary formats fb_inspect_project concisely (no raw JSON dump)
    r_insp = dispatch_tool("fb_inspect_project", {"project_path": str(bp_path)})
    summ = _trace_summary(r_insp)
    assert "elliptic bandpass N=3" in summ
    assert "6 elems" in summ
    assert "{" not in summ


# ---------------------------------------------------------------------------
# 5. Agentic Turn Runner (Tool Calls, Ask-User, Permissions, Reasoning Effort)
# ---------------------------------------------------------------------------


def test_run_copilot_turn_tool_execution_and_effort_forwarding(tmp_path: Path):
    ep = ModelEndpoint(
        key="local/test",
        provider_id="local",
        provider_name="Local",
        model_id="test-model",
        model_name="Test Model",
        base_url="http://127.0.0.1:11434/v1",
    )
    out_file = tmp_path / "ai_lpf.fbench.json"
    calls: list[dict[str, Any]] = []

    def fake_request(_ep, messages, **kwargs):
        calls.append({"messages": list(messages), "kwargs": dict(kwargs)})
        if len(calls) == 1:
            return {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "Synthesizing Butterworth LPF.",
                            "tool_calls": [
                                {
                                    "id": "tc_1",
                                    "type": "function",
                                    "function": {
                                        "name": "fb_design_analog",
                                        "arguments": json.dumps(
                                            {
                                                "project_path": str(out_file),
                                                "approx": "butterworth",
                                                "ftype": "lowpass",
                                                "order": 5,
                                                "cutoff_hz": 10e6,
                                            }
                                        ),
                                    },
                                }
                            ],
                        }
                    }
                ],
                "usage": {"prompt_tokens": 500, "completion_tokens": 80, "total_tokens": 580},
            }
        return {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": "Designed 10 MHz Butterworth N=5 LP filter.",
                    }
                }
            ],
            "usage": {"prompt_tokens": 700, "completion_tokens": 40, "total_tokens": 740},
        }

    res = run_copilot_turn(
        ep,
        [],
        "Design 10 MHz Butterworth N=5 LP",
        tool_schemas=OPENAI_TOOL_SCHEMAS,
        tool_executor=dispatch_tool,
        artifacts_dir=str(tmp_path),
        request_fn=fake_request,
        reasoning_effort="high",
    )
    assert not res.error
    assert "Butterworth" in res.final_text
    assert str(out_file) in res.mutated_paths
    assert out_file.exists()
    assert calls[0]["kwargs"].get("reasoning_effort") == "high"


def test_run_copilot_turn_ask_user_pause_and_permission_deny(tmp_path: Path):
    ep = ModelEndpoint(
        key="local/test",
        provider_id="local",
        provider_name="Local",
        model_id="test-model",
        model_name="Test",
        base_url="http://127.0.0.1:11434/v1",
    )

    def ask_request(_ep, messages, **kwargs):
        return {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "ask_1",
                                "type": "function",
                                "function": {
                                    "name": "fb_ask_user",
                                    "arguments": json.dumps(
                                        {
                                            "question": "Which approximation family?",
                                            "options": ["Elliptic", "Chebyshev I", "Butterworth"],
                                        }
                                    ),
                                },
                            }
                        ],
                    }
                }
            ]
        }

    res = run_copilot_turn(
        ep,
        [],
        "Design a filter",
        tool_schemas=OPENAI_TOOL_SCHEMAS,
        tool_executor=dispatch_tool,
        interactive_ask=True,
        request_fn=ask_request,
    )
    assert res.pending_questions is not None
    assert res.pending_questions["questions"][0]["question"] == "Which approximation family?"
    assert len(res.pending_questions["questions"][0]["options"]) == 3

    # Inline numbered options helper
    inline = parse_inline_question_options(
        "Before synthesizing:\n"
        "1. **Approximation**: Elliptic, Chebyshev I, or Butterworth?\n"
        "2. **Topology**: LC Pi or LC T?"
    )
    assert inline is not None and len(inline["questions"]) == 2
    assert len(inline["questions"][0]["options"]) >= 2
    norm = normalize_ask_user_payload({"question": "Choose?", "options": ["A", "B"]})
    assert norm is not None and norm["questions"][0]["options"][0] == "A"

    # Permission denial blocks tool execution cleanly
    ws = tmp_path / "ws"
    ws.mkdir()
    outside = tmp_path / "forbidden.fbench.json"
    step = {"n": 0}

    def blocked_request(_ep, messages, **kwargs):
        step["n"] += 1
        if step["n"] == 1:
            return {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "tc_deny",
                                    "type": "function",
                                    "function": {
                                        "name": "fb_design_analog",
                                        "arguments": json.dumps({"project_path": str(outside)}),
                                    },
                                }
                            ],
                        }
                    }
                ]
            }
        return {"choices": [{"message": {"role": "assistant", "content": "Understood, blocked."}}]}

    res_deny = run_copilot_turn(
        ep,
        [],
        "Save outside",
        tool_schemas=OPENAI_TOOL_SCHEMAS,
        tool_executor=dispatch_tool,
        artifacts_dir=str(ws),
        request_fn=blocked_request,
        permission_policy={"workspace_write": "auto", "external_files": "deny", "local_network": "auto", "internet": "ask"},
    )
    assert not outside.exists()
    assert not res_deny.error


# ---------------------------------------------------------------------------
# 6. External MCP Harness Installer & CLI Dispatch
# ---------------------------------------------------------------------------


def test_mcp_harness_install_update_remove_all_8_harnesses(tmp_path: Path):
    fake_home = tmp_path / "home"
    fake_home.mkdir()
    env = {
        "XDG_CONFIG_HOME": str(fake_home / ".config"),
        "CODEX_HOME": str(fake_home / ".codex"),
        "DSH_HOME": str(fake_home / ".dsh"),
        "ZCODE_HOME": str(fake_home / ".zcode"),
    }
    # Pre-create Codex config.toml with user comments and other tables
    codex_dir = fake_home / ".codex"
    codex_dir.mkdir(parents=True)
    codex_cfg = codex_dir / "config.toml"
    codex_cfg.write_text('# User Codex config\nmodel = "o3"\n\n[mcp_servers.other]\ncommand = "echo"\n', encoding="utf-8")

    # Pre-create Antigravity symlinked config to verify symlink preservation
    agy_dir = fake_home / ".gemini" / "antigravity"
    agy_dir.mkdir(parents=True)
    agy_real = tmp_path / "real_mcp_config.json"
    agy_real.write_text('{"mcpServers": {"keep": {"command": "true"}}}\n', encoding="utf-8")
    agy_link = agy_dir / "mcp_config.json"
    agy_link.symlink_to(agy_real)

    # Pre-create DeepSeek Harness cordis.patch.yml with comments, !!js & sibling insert
    dsh_cfg = fake_home / ".dsh" / "profiles" / "desktop" / "cordis.patch.yml"
    dsh_cfg.parent.mkdir(parents=True)
    dsh_cfg.write_text(
        "# Keep DSH comment\n"
        "- id: agent-default-model\n"
        '  name: "@deepseek-ai/dsh-agent-default-model"\n'
        "  config:\n"
        "    token: !!js process.env.DSH_TOKEN\n"
        "- insert:\n"
        "    - id: mcp-server-emfieldbench\n"
        '      name: "@deepseek-ai/dsh-mcp-manager/server"\n'
        "      config:\n"
        "        serverName: emfieldbench\n"
        "        transport: stdio\n"
        '        command: "emfieldbench"\n'
        '        args: ["mcp"]\n',
        encoding="utf-8",
    )

    # Pre-create ZCode (Z.ai) config.json with hooks + sibling server
    zcode_cfg = fake_home / ".zcode" / "cli" / "config.json"
    zcode_cfg.parent.mkdir(parents=True)
    zcode_cfg.write_text(
        json.dumps(
            {
                "hooks": {"enabled": True},
                "mcp": {
                    "servers": {
                        "emfieldbench": {"type": "stdio", "command": "emfieldbench", "args": ["mcp"]}
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    assert {"deepseek_harness", "zcode"} <= set(MCP_HARNESS_IDS)
    for hid in MCP_HARNESS_IDS:
        res = install_mcp_harness(hid, home=fake_home, env=env)
        assert res.action == "installed", (hid, res)
        st = inspect_mcp_harness(hid, home=fake_home, env=env)
        assert st.installed is True and st.up_to_date is True and not st.error, (hid, st)

        snippet = build_harness_mcp_snippet(hid, resolve_command=True)
        assert MCP_SERVER_KEY in snippet

    # Verify Codex comment & sibling table preserved
    codex_txt = codex_cfg.read_text(encoding="utf-8")
    assert "# User Codex config" in codex_txt
    assert "[mcp_servers.other]" in codex_txt
    assert f"[mcp_servers.{MCP_SERVER_KEY}]" in codex_txt

    # Verify Antigravity symlink remained a symlink and sibling preserved
    assert agy_link.is_symlink()
    agy_data = json.loads(agy_real.read_text(encoding="utf-8"))
    assert "keep" in agy_data["mcpServers"] and MCP_SERVER_KEY in agy_data["mcpServers"]

    # Verify DeepSeek Harness preserved comments, !!js, and sibling EMFieldBench entry
    dsh_txt = dsh_cfg.read_text(encoding="utf-8")
    assert "# Keep DSH comment" in dsh_txt
    assert "!!js process.env.DSH_TOKEN" in dsh_txt
    assert "mcp-server-emfieldbench" in dsh_txt
    assert "mcp-server-filterbench" in dsh_txt
    assert "@deepseek-ai/dsh-mcp-manager/server" in dsh_txt
    assert "enabled:" not in dsh_txt.split("mcp-server-filterbench", 1)[1]

    # Verify ZCode preserved hooks + sibling EMFieldBench entry under mcp.servers
    zcode_data = json.loads(zcode_cfg.read_text(encoding="utf-8"))
    assert zcode_data["hooks"]["enabled"] is True
    assert "emfieldbench" in zcode_data["mcp"]["servers"]
    assert zcode_data["mcp"]["servers"]["filterbench"]["type"] == "stdio"

    # Claude Desktop refuses HTTP transport; OpenCode, DeepSeek Harness & ZCode accept HTTP update
    with pytest.raises(ValueError):
        install_mcp_harness("claude_desktop", http_url="http://127.0.0.1:8766/mcp", home=fake_home, env=env)
    for hid in ("opencode", "deepseek_harness", "zcode"):
        res_http = install_mcp_harness(hid, http_url="http://127.0.0.1:8766/mcp", home=fake_home, env=env)
        assert res_http.action == "updated", hid
        assert inspect_mcp_harness(hid, http_url="http://127.0.0.1:8766/mcp", home=fake_home, env=env).up_to_date is True, hid

    # Aliases resolve cleanly
    assert inspect_mcp_harness("deepseek", http_url="http://127.0.0.1:8766/mcp", home=fake_home, env=env).id == "deepseek_harness"
    assert inspect_mcp_harness("zai", http_url="http://127.0.0.1:8766/mcp", home=fake_home, env=env).id == "zcode"

    # Malformed YAML refused cleanly without clobbering
    bad_yaml = tmp_path / "bad.yml"
    bad_yaml.write_text("not_a_list: true\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Malformed YAML"):
        install_mcp_harness("deepseek_harness", config_path=bad_yaml)
    assert bad_yaml.read_text(encoding="utf-8") == "not_a_list: true\n"

    # Remove all 8 harnesses cleanly
    for hid in MCP_HARNESS_IDS:
        rem = remove_mcp_harness(hid, home=fake_home, env=env)
        assert rem.action == "removed", hid
        assert inspect_mcp_harness(hid, home=fake_home, env=env).installed is False, hid

    # Codex, DeepSeek Harness & ZCode siblings/comments still intact after removal
    codex_after = codex_cfg.read_text(encoding="utf-8")
    assert "# User Codex config" in codex_after
    assert "[mcp_servers.other]" in codex_after
    assert f"[mcp_servers.{MCP_SERVER_KEY}]" not in codex_after

    dsh_after = dsh_cfg.read_text(encoding="utf-8")
    assert "# Keep DSH comment" in dsh_after
    assert "!!js process.env.DSH_TOKEN" in dsh_after
    assert "mcp-server-emfieldbench" in dsh_after
    assert "mcp-server-filterbench" not in dsh_after

    zcode_after = json.loads(zcode_cfg.read_text(encoding="utf-8"))
    assert zcode_after["hooks"]["enabled"] is True
    assert "emfieldbench" in zcode_after["mcp"]["servers"]
    assert "filterbench" not in zcode_after["mcp"]["servers"]


def test_cli_mcp_status_subcommand(capsys):
    rc = cli_main(["mcp", "--status"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "OpenCode" in out and "Antigravity" in out and "Codex CLI" in out
    assert "DeepSeek Harness" in out and "ZCode (Z.ai)" in out


# ---------------------------------------------------------------------------
# 7. PySide6 Copilot UI, Popovers, Provider Dialog, SettingsDialog & MainWindow
# ---------------------------------------------------------------------------


def test_gui_copilot_panel_switcher_compact_composer_and_live_reload(qt_app, tmp_path: Path):
    from filterbench.ui.copilot_popovers import ModelPickerPopup, ThreadPickerPopup
    from filterbench.ui.i18n import set_language
    from filterbench.ui.main_window import FilterBenchWindow
    from filterbench.ui.model_import_dialog import AddModelProviderDialog
    from filterbench.ui.settings_dialog import SettingsDialog

    cfg = tmp_path / "settings.json"
    win = FilterBenchWindow(
        user_presets_path=tmp_path / "presets.json",
        settings_path=cfg,
        prompt_on_close=False,
    )
    try:
        # Startup defaults to AI Copilot tab with clean title (no toolbar/header switcher pills; mode lives in Settings)
        assert win._right_panel_mode == "copilot"
        assert win.right_stack.currentIndex() == 1
        assert win.lbl_rp_title.text() == "AI COPILOT"
        assert not hasattr(win, "btn_rp_help")
        assert not hasattr(win, "btn_rp_copilot")
        assert not hasattr(win, "btn_copilot")
        assert not win.context_help_card.isHidden()
        assert win.copilot_panel._parsed.models == []

        # Switch to Context Help and back to AI Copilot via mode API
        win.set_right_panel_mode("help", show_pane=True, persist=False)
        assert win._right_panel_mode == "help"
        assert win.right_stack.currentIndex() == 0
        assert win.lbl_rp_title.text() == "CONTEXT HELP"

        win.set_right_panel_mode("copilot", show_pane=True, persist=False)
        assert win._right_panel_mode == "copilot"
        assert win.right_stack.currentIndex() == 1
        assert win.lbl_rp_title.text() == "AI COPILOT"

        # Adaptive compact composer (<360px hides '/' & context gauge; >=460px shows them)
        win.copilot_panel.resize(290, 620)
        win.copilot_panel._update_composer_responsive_layout()
        assert not win.copilot_panel.btn_add_context.isHidden()
        assert not win.copilot_panel.btn_model_picker.isHidden()
        assert win.copilot_panel.btn_slash_cmds.isHidden()
        assert win.copilot_panel.btn_context_usage.isHidden()

        win.copilot_panel.resize(480, 620)
        win.copilot_panel._update_composer_responsive_layout()
        assert not win.copilot_panel.btn_slash_cmds.isHidden()
        assert not win.copilot_panel.btn_context_usage.isHidden()

        # AddModelProviderDialog builds clean OpenCode JSON from URL + API key + manual model ID
        dlg = AddModelProviderDialog("", palette=win._pal, lang="en", parent=win)
        dlg.ed_name.setText("My Local LLM")
        dlg.ed_url.setText("http://127.0.0.1:11434/v1")
        dlg.ed_model_id.setText("qwen3:32b")
        assert dlg.apply_current_inputs() is True
        assert dlg.result_config_json
        assert dlg.result_imported_count == 1
        dlg.close()

        # Add a second model to verify cascading ModelPickerPopup + plural count
        two_models_json, _ = upsert_provider_models_in_config(
            dlg.result_config_json,
            provider_id="my-local-llm",
            provider_name="My Local LLM",
            base_url="http://127.0.0.1:11434/v1",
            models=[{"id": "deepseek-r1:14b", "name": "DeepSeek R1", "context_limit": 262144}],
        )
        parsed_two = parse_opencode_config(two_models_json)
        mpop = ModelPickerPopup(
            parsed_two.models,
            active_key=parsed_two.models[0].key,
            active_effort="auto",
            pal=win._pal,
            lang="en",
            parent=win,
        )
        mpop.show_anchored(win.copilot_panel.btn_model_picker, above=True)
        qt_app.processEvents()
        # Thinking effort stays hidden on open and hover; opens on model click
        assert mpop._effort_col.isVisible() is False
        assert mpop.effort_placement == "none"
        act_row, act_ind = mpop._row_widgets[parsed_two.models[0].key]
        assert "background: transparent;" in act_row.styleSheet()
        assert act_ind.text() == "✓"
        mpop._row_widgets[parsed_two.models[1].key][0].hovered.emit(parsed_two.models[1].key)
        assert mpop._effort_col.isVisible() is False
        mpop._on_model_row_clicked(parsed_two.models[1].key)
        qt_app.processEvents()
        assert mpop._effort_col.isVisible() is True
        assert "background: transparent;" in act_row.styleSheet()
        mpop.close()

        # ThreadPickerPopup opens cleanly with thread list
        tpop = ThreadPickerPopup(
            win.copilot_panel.thread_store.list_threads(),
            active_id=win.copilot_panel._current_thread.id,
            pal=win._pal,
            lang="en",
            parent=win,
        )
        tpop.show_anchored(win.copilot_panel.btn_thread_picker, above=False)
        qt_app.processEvents()
        tpop.close()

        # SettingsDialog AI section reflects added models & MCP transport toggle
        sdlg = SettingsDialog(win._settings, win._pal, win)
        assert sdlg.cb_layout._align_right is True
        assert sdlg.cb_right_panel_mode._align_right is True
        assert sdlg.cb_color_scheme._align_right is True
        assert sdlg.sp_ai_max_steps.maximum() == 99
        assert sdlg.sp_ai_max_steps.keyboardTracking() is False
        assert sdlg.cb_right_panel_mode.currentData() == "copilot"
        assert sdlg.lbl_ai_json_status.text() == "No models added"
        sdlg.ed_opencode_json.setPlainText(two_models_json)
        assert sdlg.lbl_ai_json_status.text() == "✓ 2 models added"
        assert sdlg._mcp_http_row.isHidden()
        idx_http = sdlg.cb_mcp_transport.findData("streamable-http")
        sdlg.cb_mcp_transport.setCurrentIndex(idx_http)
        assert not sdlg._mcp_http_row.isHidden()
        assert "8766" in sdlg.ed_mcp_http_url.text()
        assert len(sdlg._mcp_harness_rows) == 8
        assert "deepseek_harness" in sdlg._mcp_harness_rows
        assert "zcode" in sdlg._mcp_harness_rows

        # Live RU switch translates SettingsDialog AI section + right sidebar title + Copilot panel
        # while keeping reasoning effort levels in canonical English
        from filterbench.ui.copilot_popovers import format_effort_label

        win.set_language("ru", persist=False)
        sdlg.retranslate_ui("ru")
        assert win.lbl_rp_title.text() == "AI-КОПИЛОТ"
        rp_combo_ru = [sdlg.cb_right_panel_mode.itemText(i) for i in range(sdlg.cb_right_panel_mode.count())]
        assert rp_combo_ru == ["Контекстная справка", "AI-копилот"]
        eff_combo_ru = [sdlg.cb_ai_effort.itemText(i) for i in range(sdlg.cb_ai_effort.count())]
        assert eff_combo_ru == ["Auto", "Off", "Low", "Medium", "High", "XHigh", "Max"]
        assert format_effort_label("auto", "ru") == "Auto"
        assert format_effort_label("none", "ru") == "Off"
        assert format_effort_label("high", "ru") == "High"
        assert format_effort_label("xhigh", "ru") == "XHigh"
        assert sdlg.btn_ai_add_provider.text() == "+ Добавить URL / API-ключ…"
        assert sdlg.lbl_ai_json_status.text() == "✓ Добавлено 2 модели"
        assert win.copilot_panel._lang == "ru"
        sdlg.close()

        # Live workbench reload when AI Copilot emits document_mutated
        ai_proj = tmp_path / "ai_elliptic_58m.fbench.json"
        r = dispatch_tool(
            "fb_design_analog",
            {
                "project_path": str(ai_proj),
                "approx": "elliptic",
                "ftype": "lowpass",
                "order": 7,
                "cutoff_hz": 58e6,
                "rp_db": 0.08,
                "rs_db": 50.0,
                "analog_mode": "lc_pi",
                "r0": 50.0,
            },
        )
        assert r["ok"] is True
        win.copilot_panel.document_mutated.emit(str(ai_proj), "fb_design_analog")
        assert win._project_path == ai_proj
        assert win.sp_order.value() == 7
        assert abs(win.sp_cutoff.value() - 58e6) < 1e3

        # Switch back to Help tab and toggle off preserves context_help_card contract
        win.set_right_panel_mode("help", show_pane=True, persist=False)
        assert not win.context_help_card.isHidden()
        win.btn_context_help.setChecked(False)
        assert win.context_help_card.isHidden()
        win.btn_context_help.setChecked(True)
        assert not win.context_help_card.isHidden()
    finally:
        set_language("en")
        win.close()


# ---------------------------------------------------------------------------
# 7. Regression Tests from Full 34-Preset & Live External MCP Agent Audits
# ---------------------------------------------------------------------------


def test_active_symmetric_cheb2_bp_gain_stage_and_spice(tmp_path: Path):
    from filterbench.active_cascade import gain_stage

    # Exact ULP-sensitive gain ratios across all three resistor-ratio modes
    for g in (-0.00135475, -1e-5, -1e5, 1e-5, 1e5 + 1.0):
        st = gain_stage(g)
        assert abs(st.g - g) <= 1e-12 * max(1.0, abs(g))

    p = tmp_path / "sym_cheb2_bp.fbench.json"
    res = dispatch_tool(
        "fb_design_analog",
        {
            "project_path": str(p),
            "approx": "chebyshev2",
            "ftype": "bandpass",
            "order": 5,
            "cutoff_hz": 1000.0,
            "cutoff2_hz": 3000.0,
            "rs_db": 40.0,
            "analog_mode": "active",
            "cap_nf": 10.0,
        },
    )
    assert res["ok"] is True
    assert res["verified"]["identity"] < 1e-12

    cir = tmp_path / "sym_cheb2_bp.cir"
    exp = dispatch_tool("fb_export_artifact", {"project_path": str(p), "kind": "spice", "out_path": str(cir)})
    assert exp["ok"] is True
    assert exp["kind"] == "spice_active"
    assert exp["verified_deviation"] < 1e-10
    assert cir.exists()


def test_active_user_notches_sweep_and_spice(tmp_path: Path):
    p = tmp_path / "mains_notch.fbench.json"
    r_ld = dispatch_tool("fb_load_preset", {"preset_key": "active_bw4_1k_mains_notch", "project_path": str(p)})
    assert r_ld["ok"] is True

    sw = dispatch_tool("fb_analyze_sweep", {"project_path": str(p)})
    assert sw["ok"] is True
    assert sw["passband_ripple_db"] < 4.0
    assert 0.0 < sw["passband_gd_mean_s"] < 0.01
    assert sw["user_notches_db"]["50"] < -60.0
    assert sw["user_notches_db"]["150"] < -60.0

    cir = tmp_path / "mains_notch.cir"
    exp = dispatch_tool("fb_export_artifact", {"project_path": str(p), "kind": "spice", "out_path": str(cir)})
    assert exp["ok"] is True
    assert exp["verified_deviation"] < 1e-10


def test_singly_terminated_spice_export(tmp_path: Path):
    for key in ("st_bessel5_1m", "st_bw4_10k_src"):
        p = tmp_path / f"{key}.fbench.json"
        assert dispatch_tool("fb_load_preset", {"preset_key": key, "project_path": str(p)})["ok"] is True
        cir = tmp_path / f"{key}.cir"
        exp = dispatch_tool("fb_export_artifact", {"project_path": str(p), "kind": "spice", "out_path": str(cir)})
        assert exp["ok"] is True
        assert exp["kind"] == "spice_st"
        assert cir.exists()

    p_cur = tmp_path / "st_cur.fbench.json"
    assert dispatch_tool("fb_load_preset", {"preset_key": "st_cheb1_5_1m_cur", "project_path": str(p_cur)})["ok"] is True
    exp_cur = dispatch_tool(
        "fb_export_artifact",
        {"project_path": str(p_cur), "kind": "spice", "out_path": str(tmp_path / "st_cur.cir")},
    )
    assert exp_cur["ok"] is False
    assert "st_load" in exp_cur["error"]


def test_digital_fir_probe_group_delay_exact(tmp_path: Path):
    for key, expected_gd in (
        ("fir_hamming101_bs", 50.0 / 48000.0),
        ("fir_kaiser_bp", 49.0 / 48000.0),
    ):
        p = tmp_path / f"{key}.fbench.json"
        assert dispatch_tool("fb_load_preset", {"preset_key": key, "project_path": str(p)})["ok"] is True
        sw = dispatch_tool(
            "fb_analyze_sweep",
            {"project_path": str(p), "probe_freqs_hz": [1000.0, 4000.0, 12000.0, 20000.0]},
        )
        assert sw["ok"] is True
        assert len(sw["probes"]) == 4
        for pr in sw["probes"]:
            assert abs(pr["group_delay_s"] - expected_gd) < 1e-9


def test_passive_lc_realized_group_delay_differs_across_topologies(tmp_path: Path):
    p_t = tmp_path / "air_t.fbench.json"
    p_c = tmp_path / "air_coupled.fbench.json"
    common = {
        "approx": "chebyshev1",
        "ftype": "bandpass",
        "order": 3,
        "cutoff_hz": 118e6,
        "cutoff2_hz": 137e6,
        "rp_db": 0.1,
        "r0": 50.0,
        "ql": 140.0,
        "qc": 300.0,
        "eseries_l": "E24",
        "eseries_c": "E24",
    }
    assert dispatch_tool("fb_design_analog", {"project_path": str(p_t), "analog_mode": "lc_t", **common})["ok"]
    assert dispatch_tool("fb_design_analog", {"project_path": str(p_c), "analog_mode": "lc_coupled_shunt_c", **common})["ok"]

    sw_t = dispatch_tool("fb_analyze_sweep", {"project_path": str(p_t), "probe_freqs_hz": [127.145e6]})
    sw_c = dispatch_tool("fb_analyze_sweep", {"project_path": str(p_c), "probe_freqs_hz": [127.145e6]})
    assert sw_t["ok"] and sw_c["ok"]
    assert sw_t["passband_gd_mean_s"] > 0 and sw_c["passband_gd_mean_s"] > 0
    assert abs(sw_t["passband_gd_mean_s"] - sw_c["passband_gd_mean_s"]) > 1e-10
    assert sw_t["probes"][0]["group_delay_s"] > 0
    assert abs(sw_t["probes"][0]["group_delay_s"] - sw_c["probes"][0]["group_delay_s"]) > 1e-10


def test_discrete_fit_persists_fitted_elements_end_to_end(tmp_path: Path):
    base_p = tmp_path / "ellip3_10m7.fbench.json"
    fit_p = tmp_path / "ellip3_10m7_fit.fbench.json"
    r_des = dispatch_tool(
        "fb_design_analog",
        {
            "project_path": str(base_p),
            "approx": "elliptic",
            "ftype": "bandpass",
            "order": 3,
            "cutoff_hz": 9.7e6,
            "cutoff2_hz": 11.8e6,
            "rp_db": 0.1,
            "rs_db": 40.0,
            "analog_mode": "lc_pi",
            "r0": 50.0,
            "ql": 180.0,
        },
    )
    assert r_des["ok"] is True

    r_fit = dispatch_tool(
        "fb_discrete_fit",
        {
            "project_path": str(base_p),
            "series_l": "E12",
            "series_c": "E24",
            "apply_out_path": str(fit_p),
        },
    )
    assert r_fit["ok"] is True
    assert fit_p.exists()
    assert r_fit["after_pb_delta_db"] < r_fit["before_pb_delta_db"]

    # Reloaded sweep, inspect, and export must match fitted_ladder exactly (not blind E-series rounding)
    sw_fit = dispatch_tool("fb_analyze_sweep", {"project_path": str(fit_p), "n_points": 301})
    assert sw_fit["ok"] is True
    assert abs(sw_fit["center_s21_db"] - r_fit["fitted_metrics"]["center_s21_db"]) < 1e-3
    assert abs(sw_fit["edge_loss_db"] - r_fit["fitted_metrics"]["edge_loss_db"]) < 1e-3
    assert abs(sw_fit["worst_pb_s11_db"] - r_fit["fitted_metrics"]["worst_pb_s11_db"]) < 1e-2

    insp = dispatch_tool("fb_inspect_project", {"project_path": str(fit_p)})
    assert insp["ok"] is True
    assert any("Discrete Fit overrides applied" in n for n in insp["synthesis_notes"])
    for b_insp, b_fit in zip(insp["bom"], r_fit["fitted_bom"]):
        assert b_insp["kind"] == b_fit["kind"]
        assert abs(b_insp["value"] - b_fit["value"]) <= 1e-12 * max(1.0, abs(b_fit["value"]))


def test_cheb2_sweep_alignment_and_bandpass_time_ringing(tmp_path: Path):
    p_c2 = tmp_path / "cheb2_145m.fbench.json"
    assert dispatch_tool("fb_load_preset", {"preset_key": "cheb2_7_145m", "project_path": str(p_c2)})["ok"]
    sw = dispatch_tool("fb_analyze_sweep", {"project_path": str(p_c2)})
    sz = dispatch_tool("fb_sequence_zeros", {"project_path": str(p_c2)})
    assert sw["ok"] and sz["ok"]
    assert 83e6 < sw["cheb2_3db_edge_hz"] < 90e6
    assert sw["worst_pb_s11_db"] < -9.0
    assert abs(sw["worst_pb_s11_db"] - sz["candidates"][0]["worst_pb_s11_db"]) < 2.0
    assert sw["stopband_min_attenuation_db"] > 50.0

    p_bp = tmp_path / "airband_bp.fbench.json"
    assert dispatch_tool("fb_load_preset", {"preset_key": "cheb3_vhf_airband_bp", "project_path": str(p_bp)})["ok"]
    tr = dispatch_tool("fb_time_and_ringing", {"project_path": str(p_bp)})
    assert tr["ok"] is True
    assert tr["step_overshoot_pct"] is None
    assert tr["step_peak_abs"] > 0.0


def test_english_only_ai_folders_and_mcp_output_paths(tmp_path: Path):
    import re
    from filterbench.ai.config import (
        sanitize_english_folder_segment,
        thread_artifacts_dir,
    )
    from filterbench.ai.guides import FILTER_METHODOLOGY_INSTRUCTIONS

    # 1. Russian prompt -> strictly ASCII English slug with RF keywords
    slug = sanitize_english_folder_segment("нужен фильтр элиптический минимального порядка на 58 mhz")
    assert slug.isascii()
    assert re.fullmatch(r"[a-z0-9-]+", slug)
    assert "elliptic" in slug
    assert "58" in slug

    # 2. Thread project directory stays strictly ASCII English
    from filterbench.ai.config import ChatThread

    th = ChatThread(
        id="4b21335d9999",
        title="нужен фильтр элиптический минимального порядка на 58 mhz",
    )
    proj_dir = thread_artifacts_dir(th, tmp_path, create=True)
    assert proj_dir.exists()
    assert proj_dir.name.isascii()
    assert re.fullmatch(r"[a-z0-9_-]+", proj_dir.name)
    assert proj_dir.name.endswith("_4b21335d")

    # 3. MCP tool normalizes newly created Cyrillic directories & filenames to English ASCII
    cyr_out = tmp_path / "нужен-фильтр-элиптический_4b21335d" / "эллиптический_58мгц.fbench.json"
    res = dispatch_tool(
        "fb_design_analog",
        {
            "project_path": str(cyr_out),
            "approx": "elliptic",
            "ftype": "bandpass",
            "order": 3,
            "cutoff_hz": 55.1e6,
            "cutoff2_hz": 60.9e6,
            "rp_db": 0.5,
            "rs_db": 60.0,
            "analog_mode": "lc_t",
            "r0": 50.0,
        },
    )
    assert res["ok"] is True
    saved = Path(res["path"])
    assert saved.exists()
    rel = saved.relative_to(tmp_path)
    assert all(part.isascii() for part in rel.parts), f"Non-ASCII path leaked: {rel}"
    assert saved.name.endswith(".fbench.json")
    assert not cyr_out.exists()

    # 4. Shared MCP/Copilot methodology explicitly mandates English ASCII folder/file names
    assert "English ASCII" in FILTER_METHODOLOGY_INSTRUCTIONS


def test_copilot_write_downloadable_markdown_and_export(qt_app, tmp_path: Path):
    from PySide6.QtWidgets import QFrame, QPushButton
    from filterbench.ai.config import ChatThread, ThreadStore, format_thread_markdown
    from filterbench.ai.permissions import classify_tool_permissions
    from filterbench.ai.web_tools import dispatch_interactive_tool, fb_write_text_file
    from filterbench.ui.copilot_panel import CopilotPanelWidget
    from filterbench.ui.copilot_popovers import ThreadPickerPopup
    from filterbench.ui.theme import DARK_PALETTE

    # 1. Direct headless write_text_file: creates .md, normalizes Cyrillic stem, rejects .sh
    ws = tmp_path / "thread_ws"
    ws.mkdir()
    r_ok = fb_write_text_file(str(ws / "summary"), "# 58 MHz Filter\n\n- Elliptic N=3")
    assert r_ok["ok"] is True
    assert r_ok["downloadable"] is True
    assert r_ok["filename"] == "summary.md"
    assert Path(r_ok["path"]).read_text(encoding="utf-8").startswith("# 58 MHz Filter")

    r_cyr = dispatch_interactive_tool(
        "fb_write_text_file",
        {"out_path": str(ws / "отчёт_58мгц.md"), "content": "# Отчёт\nГотово."},
    )
    assert r_cyr["ok"] is True
    assert Path(r_cyr["path"]).name.isascii() and Path(r_cyr["path"]).suffix == ".md"

    r_no_ow = fb_write_text_file(str(ws / "summary.md"), "new", overwrite=False)
    assert r_no_ow["ok"] is False and r_no_ow["error_type"] == "FileExistsError"

    r_bad = fb_write_text_file(str(ws / "evil.sh"), "rm -rf /")
    assert r_bad["ok"] is False and r_bad["error_type"] == "ValueError"

    # 2. Permission classification enforces workspace_write inside ws, external_files outside
    chk_in = classify_tool_permissions(
        "fb_write_text_file", {"out_path": str(ws / "dialog.md")}, artifacts_dir=str(ws)
    )
    assert chk_in and chk_in[0]["scope"] == "workspace_write" and chk_in[0]["action"] == "write"
    chk_out = classify_tool_permissions(
        "fb_write_text_file", {"out_path": str(tmp_path / "outside.md")}, artifacts_dir=str(ws)
    )
    assert chk_out and chk_out[0]["scope"] == "external_files" and chk_out[0]["action"] == "write"

    # 3. End-to-end run_copilot_turn with interactive_tools=True writes relative .md into ws
    ep = ModelEndpoint(
        key="local/test",
        provider_id="local",
        provider_name="Local",
        model_id="test",
        model_name="Test",
        base_url="http://127.0.0.1:11434/v1",
    )
    step = {"n": 0}

    def fake_req(_ep, _msgs, **_kw):
        step["n"] += 1
        if step["n"] == 1:
            return {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "call_md_1",
                                    "type": "function",
                                    "function": {
                                        "name": "fb_write_text_file",
                                        "arguments": json.dumps(
                                            {"path": "dialog.md", "content": "# Dialog Summary\n\nAll specs met."}
                                        ),
                                    },
                                }
                            ],
                        }
                    }
                ]
            }
        return {"choices": [{"message": {"role": "assistant", "content": "Saved `dialog.md`."}}]}

    res = run_copilot_turn(
        ep,
        [],
        "Create dialog.md",
        tool_schemas=OPENAI_TOOL_SCHEMAS,
        tool_executor=dispatch_tool,
        artifacts_dir=str(ws),
        interactive_tools=True,
        permission_policy={"workspace_write": "auto", "external_files": "deny", "local_network": "auto", "internet": "ask"},
        request_fn=fake_req,
    )
    assert not res.error
    dialog_md = ws / "dialog.md"
    assert dialog_md.is_file()
    assert "# Dialog Summary" in dialog_md.read_text(encoding="utf-8")

    # 4. CopilotPanel renders downloadable file card + per-reply Save .md button + /export .md
    store = ThreadStore(tmp_path / "threads")
    panel = CopilotPanelWidget(
        palette=DARK_PALETTE,
        lang="ru",
        thread_store=store,
        workspace_dir=str(tmp_path / "ai_ws"),
    )
    try:
        th = panel._current_thread
        assert th is not None
        th.title = "Elliptic 58 MHz"
        th.messages = [
            {"role": "user", "content": "Create dialog.md"},
            *res.new_messages,
        ]
        store.save_thread(th)
        panel._render_thread()
        dl_cards = panel._chat_inner.findChildren(QFrame, "CopilotDownloadCard")
        assert len(dl_cards) >= 1
        save_btns = panel._chat_inner.findChildren(QPushButton, "CopilotReplySaveMdBtn")
        assert len(save_btns) >= 1

        md_out = panel.export_thread_markdown(dest_path=tmp_path / "full_chat.md")
        assert md_out is not None and md_out.is_file()
        md_txt = md_out.read_text(encoding="utf-8")
        assert "# Elliptic 58 MHz" in md_txt and "## User" in md_txt and "## Assistant" in md_txt
        assert "# Elliptic 58 MHz" in format_thread_markdown(th)

        # /export default writes .md; explicit .json writes JSON
        def_out = panel.export_current_thread()
        assert def_out is not None and def_out.suffix == ".md" and def_out.is_file()
        json_out = panel.export_current_thread(str(tmp_path / "chat.json"))
        assert json_out is not None and json_out.suffix == ".json" and json_out.is_file()

        # ThreadPickerPopup exposes Markdown export action in 3-dot menu
        pop = ThreadPickerPopup([th], th.id, pal=DARK_PALETTE, lang="ru", parent=panel)
        try:
            got: list[str] = []
            pop.export_md_requested.connect(got.append)
            pop.open_thread_menu(th.id)
            pop._on_export_md(th.id)
            assert got == [th.id]
        finally:
            pop.close()
    finally:
        panel.close()


def test_thread_audit_fixes_sweep_inspect_sequence_zeros_and_truncation(tmp_path: Path):
    """Regression suite for real-world thread audit fixes."""
    from filterbench.ai.guides import FILTER_METHODOLOGY_INSTRUCTIONS
    from filterbench.project import load_project, save_project
    from filterbench.ui.copilot_panel import _trace_summary

    # 1. Custom wide log sweep agrees with default sweep & exact probes at band edges
    ellip_p = tmp_path / "ellip_bp_58m.fbench.json"
    r_des = dispatch_tool(
        "fb_design_analog",
        {
            "project_path": str(ellip_p),
            "approx": "elliptic",
            "ftype": "bandpass",
            "cutoff_hz": 55.1e6,
            "cutoff2_hz": 60.9e6,
            "rp_db": 0.5,
            "rs_db": 60.0,
            "fstop_hz": 87.0e6,
            "auto_order_mode": True,
            "analog_mode": "lc_t",
            "r0": 50.0,
            "ql": 120.0,
            "qc": 300.0,
            "dcr_ohm": 0.15,
            "srf_hz": 500e6,
            "esl_h": 3e-10,
            "eseries_l": "E96",
            "eseries_c": "E96",
        },
    )
    assert r_des["ok"] is True and r_des["order"] == 3

    r_wide = dispatch_tool(
        "fb_analyze_sweep",
        {
            "project_path": str(ellip_p),
            "f_start_hz": 10e6,
            "f_stop_hz": 120e6,
            "n_points": 401,
            "probe_freqs_hz": [55.1e6, 58.0e6, 60.9e6],
        },
    )
    assert r_wide["ok"] is True
    # Exact band-edge consistency: edge_f1/f2 match probes and edge_loss matches design metrics
    probe_by_f = {p["freq_hz"]: p["s21_db"] for p in r_wide["probes"]}
    assert r_wide["edge_f1_s21_db"] == pytest.approx(probe_by_f[55.1e6], abs=1e-3)
    assert r_wide["edge_f2_s21_db"] == pytest.approx(probe_by_f[60.9e6], abs=1e-3)
    assert r_wide["edge_loss_db"] == pytest.approx(r_des["metrics"]["edge_loss_db"], abs=0.02)
    assert -r_wide["edge_f2_s21_db"] <= r_wide["edge_loss_db"] + 1e-3

    # 2. Manual-order bandpass without fstop_hz must NOT inject stale 2500 Hz / 1.34 THz mirror
    bes_p = tmp_path / "bessel_bp_58m.fbench.json"
    r_bes = dispatch_tool(
        "fb_design_analog",
        {
            "project_path": str(bes_p),
            "approx": "bessel",
            "ftype": "bandpass",
            "order": 5,
            "cutoff_hz": 55.1e6,
            "cutoff2_hz": 60.9e6,
            "analog_mode": "lc_coupled_shunt_c",
            "r0": 50.0,
            "ql": 120.0,
            "qc": 300.0,
        },
    )
    assert r_bes["ok"] is True
    assert r_bes["metrics"]["f_start_hz"] > 1e6
    assert r_bes["metrics"]["f_stop_hz"] < 1e9

    # 3. Stale params.order=5 with auto_order=True (resolves to N=3): inspect & sequence_zeros resolve N=3
    proj = load_project(ellip_p)
    proj.params["order"] = 5
    proj.params["auto_order"] = True
    save_project(proj, ellip_p)

    r_insp = dispatch_tool("fb_inspect_project", {"project_path": str(ellip_p)})
    assert r_insp["ok"] is True
    assert r_insp["effective_order"] == 3
    assert r_insp["params"]["order"] == 3

    r_sz = dispatch_tool("fb_sequence_zeros", {"project_path": str(ellip_p), "score_by": "loss"})
    assert r_sz["ok"] is True
    assert r_sz["order"] == 3
    assert r_sz["n_total_perms"] == 1

    # 4. Methodology & schema explicitly warn about auto_order_mode & Chebyshev II stopband edges
    assert "chebyshev2" in FILTER_METHODOLOGY_INSTRUCTIONS.lower()
    assert "bessel" in FILTER_METHODOLOGY_INSTRUCTIONS.lower()
    des_schema = next(t["function"] for t in OPENAI_TOOL_SCHEMAS if t["function"]["name"] == "fb_design_analog")
    assert "chebyshev2" in des_schema["parameters"]["properties"]["auto_order_mode"]["description"].lower()
    assert "stopband" in des_schema["parameters"]["properties"]["cutoff_hz"]["description"].lower()

    # 5. _trace_summary truncates long error banners at word boundary with ellipsis
    long_err = (
        "auto-order is not defined for Bessel: its order comes from delay/transient "
        "requirements (settling time, delay error), which FilterSpec does not model."
    )
    s = _trace_summary({"ok": False, "error": long_err})
    assert len(s) <= 120
    assert s.endswith("…")
    assert not s.endswith("wh…")


def test_context_menu_popup_opaque_and_selection_highlight_themed(qt_app):
    """Right-click QMenu on transparent selectable QLabels stays opaque with theme-tinted icons & selection."""
    from PySide6.QtCore import QSize, Qt
    from PySide6.QtGui import QAction, QColor, QIcon, QPainter, QPixmap
    from PySide6.QtWidgets import QLabel, QMenu
    from filterbench.ui.controls import (
        install_global_popup_polish,
        polish_menu_popup,
        set_global_menu_qss,
        sync_app_theme_palette,
    )
    from filterbench.ui.theme import DARK_PALETTE, LIGHT_PALETTE, build_menu_qss, build_qss

    install_global_popup_polish(qt_app)
    for pal in (LIGHT_PALETTE, DARK_PALETTE):
        sync_app_theme_palette(pal, qt_app)
        qss = build_qss(pal)
        assert "selection-background-color:" in qss
        set_global_menu_qss(
            build_menu_qss(pal),
            fg=pal["text"],
            sel_fg=pal["accent_fg"],
            dis_fg="#6B7080" if pal["is_dark"] else "#9EA4B0",
            app=qt_app,
        )
        # Even with an unscoped transparent style on parent QLabel, QMenu must stay opaque
        lbl = QLabel("Selectable bubble text")
        lbl.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        lbl.setStyleSheet("background: transparent; border: none;")
        menu = QMenu(lbl)
        pm = QPixmap(16, 16)
        pm.fill(Qt.GlobalColor.transparent)
        p = QPainter(pm)
        p.fillRect(3, 3, 10, 10, QColor("#FFFFFF"))
        p.end()
        ic = QIcon(pm)
        ic.setIsMask(True)
        act = QAction(ic, "Select All", menu)
        menu.addAction(act)
        polish_menu_popup(menu)
        assert f"background-color: {pal['popup_bg']}" in menu.styleSheet()
        norm_c = act.icon().pixmap(QSize(16, 16), QIcon.Mode.Normal).toImage().pixelColor(8, 8).name().lower()
        act_c = act.icon().pixmap(QSize(16, 16), QIcon.Mode.Active).toImage().pixelColor(8, 8).name().lower()
        assert norm_c == pal["text"].lower()
        assert act_c == pal["accent_fg"].lower()
        menu.close()
        lbl.close()


def test_apply_project_with_fitted_elements_and_parasitics_no_nameerror(qt_app, tmp_path: Path):
    """Loading a Discrete-Fit project with Q & parasitics via Copilot reload works without NameError."""
    from filterbench.ui.main_window import FilterBenchWindow

    base_p = tmp_path / "base_ellip.fbench.json"
    fit_p = tmp_path / "active_filter.fbench.json"
    r_des = dispatch_tool(
        "fb_design_analog",
        {
            "project_path": str(base_p),
            "approx": "elliptic",
            "ftype": "bandpass",
            "order": 3,
            "cutoff_hz": 55.0e6,
            "cutoff2_hz": 61.0e6,
            "rp_db": 0.1,
            "rs_db": 45.0,
            "analog_mode": "lc_t",
            "r0": 50.0,
            "ql": 300.0,
            "qc": 500.0,
            "dcr_ohm": 0.05,
            "srf_hz": 500e6,
            "esl_h": 3e-10,
            "eseries_l": "E96",
            "eseries_c": "E96",
        },
    )
    assert r_des["ok"] is True
    r_fit = dispatch_tool(
        "fb_discrete_fit",
        {
            "project_path": str(base_p),
            "series_l": "E96",
            "series_c": "E96",
            "apply_out_path": str(fit_p),
        },
    )
    assert r_fit["ok"] is True and fit_p.is_file()

    w = FilterBenchWindow(
        user_presets_path=tmp_path / "presets.json",
        settings_path=tmp_path / "settings.json",
        prompt_on_close=False,
    )
    try:
        w._on_copilot_document_mutated(str(fit_p), "AI Copilot: fb_open_project")
        assert w._active_lc_variant == "fit"
        assert w._last_lc_real is not None
    finally:
        w.close()


def test_copilot_permission_compaction_ordering_and_delete_usage_reset(qt_app, tmp_path: Path):
    """Mid-turn permission & compaction cards stay inside live trace chronologically,
    and deleting an active thread resets the context-usage meter."""
    from filterbench.ai.config import ThreadStore
    from filterbench.ui.copilot_panel import CopilotPanelWidget
    from filterbench.ui.theme import get_palette

    panel = CopilotPanelWidget(
        opencode_json="",
        active_model="",
        palette=get_palette("dark"),
        lang="en",
        thread_store=ThreadStore(tmp_path / "threads"),
        workspace_dir=str(tmp_path / "ws"),
    )
    try:
        th = panel._current_thread
        assert th is not None
        th.messages = [{"role": "user", "content": "design a bandpass filter"}]
        th.last_prompt_tokens = 120_000
        panel.thread_store.save_thread(th)
        panel._sync_context_usage_ui()
        assert "120k" in panel.btn_context_usage.text()
        panel._on_delete_thread_by_id(th.id)
        assert "120k" not in panel.btn_context_usage.text()

        # Mid-turn compaction + permission cards stay chronologically inside _live_trace_group
        panel._on_event({"type": "tool_call", "name": "fb_inspect_project", "arguments": {}})
        panel._on_event(
            {
                "type": "tool_result",
                "name": "fb_inspect_project",
                "ok": True,
                "result": {"ok": True},
            }
        )
        assert panel._live_trace_group is not None
        steps_before = panel._live_trace_group._body_lay.count()
        chat_cards_before = panel._chat_layout.count()
        panel._on_event(
            {
                "type": "compacted",
                "before_tokens": 180000,
                "after_tokens": 22000,
                "summarized_count": 90,
            }
        )
        assert panel._live_trace_group._body_lay.count() == steps_before + 1
        assert panel._chat_layout.count() == chat_cards_before

        panel._live_trace_group.set_expanded(False)
        panel._on_permission_requested(
            {
                "scope": "external_files",
                "target": "/tmp/outside_folder",
                "detail": "Read external file (fb_list_folder)",
            }
        )
        assert panel._live_trace_group._expanded is True
        perm_card = panel._active_perm_card
        assert perm_card is not None
        assert panel._live_trace_group._body_lay.count() == steps_before + 2
        assert panel._live_trace_group._body_lay.itemAt(steps_before + 1).widget() is perm_card
        panel._on_event(
            {
                "type": "tool_result",
                "name": "fb_list_folder",
                "ok": True,
                "result": {"ok": True},
            }
        )
        assert panel._live_trace_group._body_lay.count() == steps_before + 3
        assert panel._live_trace_group._body_lay.itemAt(steps_before + 1).widget() is perm_card
        assert panel._chat_layout.count() == chat_cards_before
    finally:
        panel.close()






