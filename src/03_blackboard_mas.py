"""
Stage 3: Fault-Tolerant SQLite Blackboard & Four-Agent MAS Core
===============================================================
Implements the shared-state Blackboard with explicit provenance and
staleness tracking, plus the four specialist agents and deterministic
agronomic safety shield.

Run a quick standalone self-test:
    python src/03_blackboard_mas.py
"""

import json
import sqlite3
import threading
import time
from pathlib import Path


class Blackboard:
    """Thread-safe, SQLite-backed shared memory for decoupled MAS coordination."""

    def __init__(self, db_path: str | Path = "data/processed/blackboard.db"):
        self.db_path = str(db_path)
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_db()

    def _init_db(self):
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS blackboard (
                    namespace TEXT NOT NULL,
                    key TEXT NOT NULL,
                    value_json TEXT NOT NULL,
                    source TEXT NOT NULL,
                    sim_day INTEGER NOT NULL,
                    is_stale INTEGER NOT NULL,
                    written_at_ns INTEGER NOT NULL,
                    PRIMARY KEY (namespace, key)
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS audit_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    sim_day INTEGER NOT NULL,
                    agent TEXT NOT NULL,
                    event TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    logged_at_ns INTEGER NOT NULL
                )
                """
            )
            conn.commit()

    def write(self, namespace: str, key: str, value, source: str, sim_day: int, is_stale: bool = False):
        now_ns = time.perf_counter_ns()
        with self._lock:
            with sqlite3.connect(self.db_path) as conn:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO blackboard
                    (namespace, key, value_json, source, sim_day, is_stale, written_at_ns)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (namespace, key, json.dumps(value), source, int(sim_day), int(is_stale), now_ns),
                )
                conn.commit()

    def read(self, namespace: str, key: str):
        with sqlite3.connect(self.db_path) as conn:
            row = conn.execute(
                "SELECT value_json, source, sim_day, is_stale, written_at_ns "
                "FROM blackboard WHERE namespace=? AND key=?",
                (namespace, key),
            ).fetchone()
        if row is None:
            return None
        return {
            "value": json.loads(row[0]),
            "source": row[1],
            "sim_day": row[2],
            "is_stale": bool(row[3]),
            "written_at_ns": row[4],
        }

    def log_event(self, sim_day: int, agent: str, event: str, payload: dict):
        with self._lock:
            with sqlite3.connect(self.db_path) as conn:
                conn.execute(
                    "INSERT INTO audit_log (sim_day, agent, event, payload_json, logged_at_ns) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (int(sim_day), agent, event, json.dumps(payload), time.perf_counter_ns()),
                )
                conn.commit()

    def reset(self):
        with self._lock:
            with sqlite3.connect(self.db_path) as conn:
                conn.execute("DELETE FROM blackboard")
                conn.execute("DELETE FROM audit_log")
                conn.commit()


class SoilMonitoringAgent:
    """Publishes soil moisture state to Blackboard; flags outages as stale."""

    def __init__(self, bb: Blackboard):
        self.bb = bb

    def perceive_and_publish(self, sim_day: int, soil_moisture_frac: float, is_dropped: bool):
        if is_dropped:
            prev = self.bb.read("SOIL_STATE", "latest")
            if prev is not None:
                self.bb.write("SOIL_STATE", "latest", prev["value"], "cached_prev_day", prev["sim_day"], is_stale=True)
            else:
                self.bb.write("SOIL_STATE", "latest", {"moisture_frac": None}, "unavailable", sim_day, is_stale=True)
            self.bb.log_event(sim_day, "SoilAgent", "DROPOUT_STALE", {"soil_moisture_frac": None})
        else:
            self.bb.write(
                "SOIL_STATE",
                "latest",
                {"moisture_frac": round(float(soil_moisture_frac), 4)},
                "live_sensor",
                sim_day,
                is_stale=False,
            )


class WeatherPredictionAgent:
    """Publishes daily rainfall forecast to Blackboard; flags outages as stale."""

    def __init__(self, bb: Blackboard):
        self.bb = bb

    def perceive_and_publish(self, sim_day: int, forecast_rain_mm: float, is_dropped: bool):
        if is_dropped:
            prev = self.bb.read("WEATHER_STATE", "latest")
            if prev is not None:
                self.bb.write("WEATHER_STATE", "latest", prev["value"], "cached_prev_day", prev["sim_day"], is_stale=True)
            else:
                self.bb.write("WEATHER_STATE", "latest", {"forecast_rain_mm": None}, "unavailable", sim_day, is_stale=True)
            self.bb.log_event(sim_day, "WeatherAgent", "DROPOUT_STALE", {"forecast_rain_mm": None})
        else:
            self.bb.write(
                "WEATHER_STATE",
                "latest",
                {"forecast_rain_mm": round(float(forecast_rain_mm), 2)},
                "live_forecast",
                sim_day,
                is_stale=False,
            )


class DeterministicSafetyShield:
    """
    Inviolable agronomic safety layer wrapping any irrigation policy.
    Prevents:
      1. Waterlogging (soil moisture >= sat_threshold)
      2. Wasted irrigation ahead of heavy rain (forecast >= rain_block_mm)
      3. Aggressive actions when telemetry is stale (caps to conservative safe limit)
    """

    def __init__(
        self,
        rain_block_mm: float = 10.0,
        sat_threshold: float = 0.85,
        stale_max_mm: float = 5.0,
        stale_trigger_frac: float = 0.45,
    ):
        self.rain_block_mm = rain_block_mm
        self.sat_threshold = sat_threshold
        self.stale_max_mm = stale_max_mm
        self.stale_trigger_frac = stale_trigger_frac

    def filter_action(
        self,
        proposed_mm: float,
        soil_rec: dict | None,
        weather_rec: dict | None,
    ) -> tuple[float, bool, str]:
        """Returns (safe_mm, was_overridden, reason)."""
        soil_stale = soil_rec is None or soil_rec["is_stale"]
        weather_stale = weather_rec is None or weather_rec["is_stale"]

        moisture = None if soil_rec is None else soil_rec["value"].get("moisture_frac")
        rain_fc = None if weather_rec is None else weather_rec["value"].get("forecast_rain_mm")

        # Rule 1: Block irrigation ahead of heavy rain (if forecast is live)
        if not weather_stale and rain_fc is not None and rain_fc >= self.rain_block_mm and proposed_mm > 0:
            return 0.0, True, "BLOCKED_HEAVY_RAIN"

        # Rule 2: Prevent waterlogging (if soil reading is live)
        if not soil_stale and moisture is not None and moisture >= self.sat_threshold and proposed_mm > 0:
            return 0.0, True, "BLOCKED_WATERLOGGING"

        # Rule 3: Conservative fallback under stale sensor telemetry
        if soil_stale and proposed_mm > self.stale_max_mm:
            if moisture is not None and moisture < self.stale_trigger_frac:
                return self.stale_max_mm, True, "CAPPED_STALE_TELEMETRY"
            return 0.0, True, "BLOCKED_STALE_TELEMETRY"

        return float(proposed_mm), False, "ALLOWED"


class DecisionOrchestrationAgent:
    """Reads Blackboard state, applies policy + optional safety shield, writes DECISIONS."""

    def __init__(self, bb: Blackboard, shield: DeterministicSafetyShield | None = None):
        self.bb = bb
        self.shield = shield

    def decide(self, sim_day: int, proposed_mm: float) -> dict:
        t0 = time.perf_counter_ns()
        soil_rec = self.bb.read("SOIL_STATE", "latest")
        weather_rec = self.bb.read("WEATHER_STATE", "latest")

        if self.shield is not None:
            final_mm, overridden, reason = self.shield.filter_action(proposed_mm, soil_rec, weather_rec)
        else:
            final_mm, overridden, reason = float(proposed_mm), False, "UNCONSTRAINED"

        latency_ms = (time.perf_counter_ns() - t0) / 1e6
        decision = {
            "proposed_mm": float(proposed_mm),
            "executed_mm": final_mm,
            "overridden": overridden,
            "reason": reason,
            "latency_ms": round(latency_ms, 4),
        }
        self.bb.write("DECISIONS", "latest", decision, "DecisionAgent", sim_day, is_stale=False)
        return decision


class ActuatorControlAgent:
    """Reads DECISIONS and logs execution feedback on Blackboard."""

    def __init__(self, bb: Blackboard):
        self.bb = bb

    def execute(self, sim_day: int) -> float:
        dec = self.bb.read("DECISIONS", "latest")
        applied_mm = 0.0 if dec is None else float(dec["value"]["executed_mm"])
        self.bb.write(
            "FEEDBACK",
            "latest",
            {"applied_mm": applied_mm, "status": "EXECUTED"},
            "ActuatorAgent",
            sim_day,
            is_stale=False,
        )
        return applied_mm


if __name__ == "__main__":
    bb = Blackboard("data/processed/blackboard_selftest.db")
    bb.reset()

    soil_agent = SoilMonitoringAgent(bb)
    weather_agent = WeatherPredictionAgent(bb)
    dec_agent = DecisionOrchestrationAgent(bb, shield=DeterministicSafetyShield())
    act_agent = ActuatorControlAgent(bb)

    print("=== MAS Blackboard Self-Test ===")
    # Day 1: Normal dry day
    soil_agent.perceive_and_publish(1, 0.35, is_dropped=False)
    weather_agent.perceive_and_publish(1, 0.0, is_dropped=False)
    print("Day 1 (dry, normal):      ", dec_agent.decide(1, 15.0), "applied=", act_agent.execute(1))

    # Day 2: Heavy rain forecast -> shield must block
    soil_agent.perceive_and_publish(2, 0.50, is_dropped=False)
    weather_agent.perceive_and_publish(2, 18.5, is_dropped=False)
    print("Day 2 (heavy rain):       ", dec_agent.decide(2, 15.0), "applied=", act_agent.execute(2))

    # Day 3: Sensor dropout -> stale flag + conservative cap
    soil_agent.perceive_and_publish(3, 0.30, is_dropped=True)
    weather_agent.perceive_and_publish(3, 0.0, is_dropped=True)
    print("Day 3 (network outage):   ", dec_agent.decide(3, 20.0), "applied=", act_agent.execute(3))

    # Day 4: Waterlogging risk -> shield must block
    soil_agent.perceive_and_publish(4, 0.90, is_dropped=False)
    weather_agent.perceive_and_publish(4, 2.0, is_dropped=False)
    print("Day 4 (waterlogged):      ", dec_agent.decide(4, 10.0), "applied=", act_agent.execute(4))