"""
Historical Synchronization Process for ASTRO SENTINEL
-----------------------------------------------------
Scans all historical database entries in `processed_targets`:
1. Targets that had status == 'ERROR'.
2. Targets processed prior to the multi-modal upgrade (evaluated_exo == 0 or evaluated_transient == 0).
Re-runs the full pipeline (BH + Exoplanet TLS + Transients) and updates the records to 100% evaluated.
"""

import json
import sqlite3
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Optional, List, Dict, Any

from pipeline.application.composition import build_default_pipeline
from pipeline.infrastructure.outputs.proposal_generator import ProposalGenerator
from pipeline.infrastructure.outputs.report_generator import ReportGenerator, write_black_hole_reports
from pipeline.application.general_pipeline import GeneralPipeline
from pipeline.infrastructure.outputs.notifier_exoplanet import ExoplanetAlertNotifier
from pipeline.infrastructure.outputs.notifier import AlertNotifier


class HistoricalSyncManager:
    def __init__(self, db_path: Path, max_workers: int = 4, pipeline: Optional[GeneralPipeline] = None):
        self.db_path = db_path
        self.report_generator = ReportGenerator(db_path.parent)
        self.proposal_generator = ProposalGenerator(db_path.parent)
        self.max_workers = max_workers
        self.pipeline = pipeline if pipeline is not None else build_default_pipeline(max_workers=2 * max_workers)
        self.exo_notifier = ExoplanetAlertNotifier(db_path.parent / "alerts_exoplanets.jsonl")
        self.bh_notifier = AlertNotifier(db_path.parent / "alerts.jsonl")
        self.is_running = True
        self.processed_in_sync = 0
        self.total_to_sync = 0

    def get_pending_sync_targets(self, limit: Optional[int] = None) -> List[str]:
        """Returns target_ids that either errored or lack exoplanet/transient screening."""
        with sqlite3.connect(self.db_path, timeout=30.0) as conn:
            query = """
                SELECT target_id FROM processed_targets 
                WHERE status = 'ERROR' 
                   OR (status = 'SUCCESS' AND (
                       COALESCE(evaluated_bh, 0) = 0 OR COALESCE(evaluated_exo, 0) = 0
                       OR COALESCE(evaluated_transient, 0) = 0
                   ))
                ORDER BY processed_at ASC
            """
            if limit:
                query += f" LIMIT {limit}"
            rows = conn.execute(query).fetchall()
            return [r[0] for r in rows]

    def process_target_sync(self, target_id: str) -> Dict[str, Any]:
        """Evaluates target across all 3 modalities and updates DB."""
        try:
            result = self.pipeline.analyze_target(target_id, detrend_exoplanet=True)
            bh = result["branches"].get("black_hole") or {}
            exo = result["branches"].get("exoplanet") or {}
            trans = result["branches"].get("transient") or {}

            catalog_candidate = bool(bh.get("assessment", {}).get("undocumented_candidate") or exo.get("is_candidate"))
            # Update DB record with completed flags
            with sqlite3.connect(self.db_path, timeout=30.0) as conn:
                conn.execute("""
                    UPDATE processed_targets
                    SET status = ?, is_candidate = ?, verdict = ?, ra = COALESCE(?, ra), dec = COALESCE(?, dec),
                        evaluated_bh = ?, evaluated_exo = ?, evaluated_transient = ?, processed_at = CURRENT_TIMESTAMP
                    WHERE target_id = ?
                """, (
                    result["status"], int(catalog_candidate), result["verdict"],
                    result["ra"], result["dec"], int(result["branches"].get("black_hole") is not None),
                    int(result["branches"].get("exoplanet") is not None), int(result["branches"].get("transient") is not None), target_id,
                ))
                conn.execute("""
                    INSERT INTO system_metrics (metric_key, metric_val) VALUES ('total_evaluations', 1)
                    ON CONFLICT(metric_key) DO UPDATE SET metric_val = metric_val + 1;
                """)
                conn.commit()

            if bh:
                write_black_hole_reports(bh, self.report_generator, self.proposal_generator)
                if bh["assessment"].get("undocumented_candidate"):
                    self.bh_notifier.notify(bh)
            if exo.get("is_candidate") and exo.get("exo_obj"):
                self.exo_notifier.notify(exo["exo_obj"])
            if trans.get("is_transient"):
                with (self.db_path.parent / "alerts_transients.jsonl").open("a", encoding="utf-8") as alerts:
                    alerts.write(json.dumps(trans) + "\n")

            return {"target_id": target_id, "success": result["status"] != "ERROR", "status": result["status"]}
        except Exception as e:
            with sqlite3.connect(self.db_path, timeout=30.0) as conn:
                conn.execute("""
                    UPDATE processed_targets 
                    SET status = 'ERROR', verdict = ?, processed_at = CURRENT_TIMESTAMP
                    WHERE target_id = ?
                """, (f"Sync error: {str(e)}", target_id))
                conn.commit()
            return {"target_id": target_id, "success": False, "error": str(e)}

    def run_sync(self, batch_size: int = 50):
        pending = self.get_pending_sync_targets()
        self.total_to_sync = len(pending)
        print(f"\n[SyncManager] Sync started: {self.total_to_sync} pending historical targets.")

        with ThreadPoolExecutor(max_workers=self.max_workers, thread_name_prefix="SyncWorker") as executor:
            for i in range(0, len(pending), batch_size):
                if not self.is_running:
                    break
                batch = pending[i:i + batch_size]
                futures = {executor.submit(self.process_target_sync, tid): tid for tid in batch}
                for f in as_completed(futures):
                    self.processed_in_sync += 1
                    res = f.result()
                    if self.processed_in_sync % 10 == 0 or self.processed_in_sync == self.total_to_sync:
                        pct = (self.processed_in_sync / max(1, self.total_to_sync)) * 100
                        print(f"[SyncManager] Sync progress: {self.processed_in_sync}/{self.total_to_sync} ({pct:.1f}%)")

        print("[SyncManager] Historical sync completed successfully.")
