import json
import os
from pathlib import Path

from conftest import FakeClient, parse_result
from test_flow import m, verdicts_for  # noqa: F401  (m is a fixture)

from bookrec import db, flow, profiler

FIX = Path(__file__).resolve().parents[2] / "workflow-ui" / "src" / "fixtures"


def shape(evs):
    return [(e["type"], e["payload"].get("step"), e["payload"].get("status"), e["payload"].get("from"),
             e["payload"].get("to")) for e in evs]


def test_s1_with_fake_client_emits_valid_sequence(cluster_con, m):
    c = FakeClient(parse_result(profiler.code_profile(cluster_con, 1)), parse_result(verdicts_for(cluster_con, m, 1)))
    evs = db.events(cluster_con, flow.run_s1(cluster_con, m, 1, client=c))
    assert db.check_events(evs) == [] and flow.check_flow_events(evs, "s1") == []
    started = {e["payload"]["step"]: e["payload"]["component"] for e in evs if e["type"] == "step_started"}
    assert list(started) == ["S0", "S1", "S2", "S3", "S4", "S5", "S8", "S9"]
    assert started == {s: flow.COMPONENT[s] for s in started}
    assert {e["payload"]["status"] for e in evs if e["type"] == "step_finished"} == {"ok"}
    assert (evs[-1]["payload"]["status"], evs[-1]["payload"]["llm_calls"]) == ("ok", 2)


def test_s1_without_client_emits_fallback_sequence_matching_ui_fixture(cluster_con, m):
    evs = db.events(cluster_con, flow.run_s1(cluster_con, m, 1, client=None))
    assert db.check_events(evs) == [] and flow.check_flow_events(evs, "s1") == []
    done = {e["payload"]["step"]: e["payload"]["status"] for e in evs if e["type"] == "step_finished"}
    assert done["S1"] == done["S4"] == "fallback" and done["S3"] == "ok"
    assert evs[-1]["payload"]["status"] == "fallback" and "hồ sơ đơn giản" in evs[-1]["payload"]["label"]
    path = FIX / "s1-fallback.json"
    if os.environ.get("WRITE_FIXTURES"):
        path.write_text(json.dumps(evs, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    assert shape(evs) == shape(json.loads(path.read_text(encoding="utf-8")))


def test_ui_fixtures_obey_the_event_contract():
    files = sorted(FIX.glob("*.json"))
    assert [f.name for f in files] == ["s1-fallback.json", "s1-revision.json"]
    for f in files:
        assert db.check_events(json.loads(f.read_text(encoding="utf-8"))) == [], f.name
