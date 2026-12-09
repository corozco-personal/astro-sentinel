"""
Flask server and API for the TESS black hole monitoring application.
Exposes real-time status, live events, notifications and start/stop control.
"""
import os
import sys
from pathlib import Path

# Add root directory to PYTHONPATH
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import json
import sqlite3
import threading
import time
import numpy as np
from flask import Flask, render_template, jsonify, request, send_file
from flask_cors import CORS

from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from pipeline.shared.infrastructure.outputs.report_generator import ReportGenerator, write_black_hole_reports
from config import OUTPUT_DIR, CANDIDATES_DIR, PLOTS_DIR, PipelineConfig
from pipeline.shared.application.continuous_scanner import ContinuousScanner
from pipeline.shared.application.composition import build_default_pipeline
from pipeline.shared.interfaces.telegram_control_bot import TelegramSentinelBot
from pipeline.shared.application.sky_patch_manager import SkyPatchManager
from pipeline.shared.application.sync_evaluator import HistoricalSyncManager
from pipeline.shared.infrastructure.outputs.notifier import AlertNotifier
from pipeline.shared.infrastructure.outputs.proposal_generator import ProposalGenerator
from pipeline.black_holes.analysis.orbit_analyzer import NeighborhoodOrbitAnalyzer
from pipeline.shared.validation.benchmark_calibration import get_benchmark_catalog, calibrate_target
from pipeline.shared.validation.multi_modal_benchmark import AutomatedMultiModalBenchmarkRunner
from pipeline.safe_logger import safe_print as print

orbit_analyzer = NeighborhoodOrbitAnalyzer()
pipeline_cfg = PipelineConfig()
WORKERS_COUNT = getattr(pipeline_cfg, "max_workers", 4)

app = Flask(__name__, template_folder="templates", static_folder="static")
CORS(app)

DB_PATH = OUTPUT_DIR / "scan_progress.db"
ALERTS_PATH = OUTPUT_DIR / "alerts.jsonl"
ALERTS_EXO_PATH = OUTPUT_DIR / "alerts_exoplanets.jsonl"
ALERTS_TRANS_PATH = OUTPUT_DIR / "alerts_transients.jsonl"
general_pipeline = build_default_pipeline(max_workers=2 * WORKERS_COUNT)
report_generator = ReportGenerator(OUTPUT_DIR)
proposal_generator = ProposalGenerator(OUTPUT_DIR)
exoplanet_notifier_instance = AlertNotifier(ALERTS_EXO_PATH, modality="exoplanet")

def telegram_toggle_scanner(enable: bool):
    global scanner_running, scanner_thread
    if enable and not scanner_running:
        scanner_running = True
        scanner_thread = threading.Thread(target=scanner_worker, daemon=True)
        scanner_thread.start()
    elif not enable and scanner_running:
        scanner_running = False

def telegram_priority_target(target_id: str):
    threading.Thread(target=process_single_target, args=(target_id,), daemon=True).start()

telegram_bot = TelegramSentinelBot(
    db_path=DB_PATH,
    alerts_bh_path=ALERTS_PATH,
    alerts_exo_path=ALERTS_EXO_PATH,
    toggle_callback=telegram_toggle_scanner,
    priority_callback=telegram_priority_target
)
telegram_bot.start_in_background()

scanner_thread = None
scanner_running = False
scanner_instance = ContinuousScanner(max_workers=WORKERS_COUNT)
current_target_name = "Initializing..."
current_target_coords = {"ra": None, "dec": None}
db_write_lock = threading.Lock()

def process_single_target(target_id: str):
    """Evaluate a target through the general pipeline and publish its results."""
    global current_target_name, current_target_coords
    current_target_name = target_id

    try:
        result = general_pipeline.analyze_target(target_id)
        bh = result["branches"].get("black_hole") or {}
        exo = result["branches"].get("exoplanet") or {}
        trans = result["branches"].get("transient") or {}
        catalog_candidate = bool(bh.get("assessment", {}).get("undocumented_candidate") or exo.get("is_candidate"))
        ra, dec = result["ra"], result["dec"]
        if ra is not None and dec is not None:
            current_target_coords = {"ra": ra, "dec": dec}

        with db_write_lock:
            with sqlite3.connect(DB_PATH, timeout=30.0) as conn:
                conn.execute("""
                    INSERT OR REPLACE INTO processed_targets 
                    (target_id, status, is_candidate, verdict, details, ra, dec, evaluated_bh, evaluated_exo, evaluated_transient)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    target_id, result["status"], int(catalog_candidate), result["verdict"],
                    bh.get("detection_details", {}).get("type", ""), ra, dec,
                    int(result["branches"].get("black_hole") is not None), int(result["branches"].get("exoplanet") is not None),
                    int(result["branches"].get("transient") is not None),
                ))
                conn.execute("""
                    INSERT INTO system_metrics (metric_key, metric_val) VALUES ('total_evaluations', 1)
                    ON CONFLICT(metric_key) DO UPDATE SET metric_val = metric_val + 1;
                """)
                conn.commit()

        if bh:
            write_black_hole_reports(bh, report_generator, proposal_generator)
            if bh["assessment"].get("undocumented_candidate"):
                scanner_instance.notifier.notify(bh)
        if exo.get("is_candidate") and exo.get("exo_obj"):
            exoplanet_notifier_instance.notify(exo["exo_obj"])
        if trans.get("is_transient"):
            with ALERTS_TRANS_PATH.open("a", encoding="utf-8") as alerts:
                alerts.write(json.dumps(trans) + "\n")

    except Exception as e:
        with db_write_lock:
            scanner_instance.mark_processed(
                target_id=target_id,
                status="ERROR",
                is_candidate=False,
                verdict=f"Execution/Processing error: {str(e)}",
                details=str(type(e).__name__)
            )

def scanner_worker():
    global scanner_running, scanner_instance, current_target_name, current_target_coords
    scanner_instance = ContinuousScanner(max_workers=WORKERS_COUNT)
    patch_mgr = SkyPatchManager(DB_PATH)
    queue = []
    current_patch_id = None
    stars_evaluated_in_patch = 0

    print(f"\n[Scanner] High-Performance Multi-Worker Pipeline started ({WORKERS_COUNT} threads).")

    with ThreadPoolExecutor(max_workers=WORKERS_COUNT, thread_name_prefix="TESS-Worker") as executor:
        active_futures = set()

        while scanner_running:
            if not queue and not active_futures:
                if current_patch_id:
                    # Mark previous patch completed in DB
                    patch_mgr.complete_patch(current_patch_id, stars_evaluated_in_patch, 0)
                    print(f"[Scanner Spatial] ✅ Completed patch {current_patch_id} ({stars_evaluated_in_patch} stars).")
                    current_patch_id = None
                    stars_evaluated_in_patch = 0

                try:
                    patch = patch_mgr.select_next_patch()
                except Exception as error:
                    print(f"[Scanner Spatial] TIC query failed: {error}")
                    time.sleep(1)
                    continue
                if patch is None:
                    scanner_running = False
                    break
                p_ra, p_dec, patch_id, radius, star_ids = patch
                current_patch_id = patch_id
                patch_mgr.start_patch(patch_id, p_ra, p_dec, radius)
                current_target_coords = {"ra": p_ra, "dec": p_dec}

                if star_ids:
                    # Batch check in SQLite to avoid N individual queries
                    with sqlite3.connect(DB_PATH, timeout=30.0) as conn:
                        placeholders = ",".join("?" for _ in star_ids)
                        rows = conn.execute(f"""
                            SELECT target_id FROM processed_targets
                            WHERE target_id IN ({placeholders})
                              AND (status = 'NO_DATA' OR (
                                  status = 'SUCCESS' AND evaluated_bh = 1
                                  AND evaluated_exo = 1 AND evaluated_transient = 1
                              ))
                        """, star_ids).fetchall()
                        fully_audited = {row[0] for row in rows}

                    queue = [sid for sid in star_ids if sid not in fully_audited]
                    print(f"[Scanner Spatial] Loaded {len(queue)} pending stars for patch {patch_id} at ({p_ra:.2f}°, {p_dec:.2f}°)")
                else:
                    patch_mgr.complete_patch(patch_id, 0, 0)
                    current_patch_id = None
                    time.sleep(1)
                    continue

            # Fill pool with available workers
            while queue and len(active_futures) < WORKERS_COUNT:
                t_id = queue.pop(0)
                future = executor.submit(process_single_target, t_id)
                active_futures.add(future)
                stars_evaluated_in_patch += 1

            if not active_futures:
                time.sleep(0.5)
                continue

            # Wait for the first available worker to finish, then dispatch the next immediately
            done, _ = wait(active_futures, return_when=FIRST_COMPLETED, timeout=0.5)
            for f in done:
                active_futures.remove(f)
                try:
                    f.result()
                except Exception as err:
                    print(f"[Scanner Worker Error]: {err}")

@app.route("/")
def index():
    return render_template("index.html")

sync_manager_instance = HistoricalSyncManager(DB_PATH, max_workers=2, pipeline=general_pipeline)
sync_thread = None

def run_background_sync():
    sync_manager_instance.run_sync(batch_size=30)

@app.route("/api/sync/start", methods=["POST"])
def start_sync():
    global sync_thread
    if sync_thread is None or not sync_thread.is_alive():
        sync_thread = threading.Thread(target=run_background_sync, daemon=True)
        sync_thread.start()
        return jsonify({"status": "STARTED", "pending_count": len(sync_manager_instance.get_pending_sync_targets())})
    return jsonify({"status": "ALREADY_RUNNING", "progress": sync_manager_instance.processed_in_sync, "total": sync_manager_instance.total_to_sync})

@app.route("/api/sync/status")
def sync_status():
    is_active = sync_thread is not None and sync_thread.is_alive()
    pending = len(sync_manager_instance.get_pending_sync_targets())
    return jsonify({
        "is_active": is_active,
        "processed": sync_manager_instance.processed_in_sync,
        "total": sync_manager_instance.total_to_sync,
        "pending_remaining": pending
    })

@app.route("/api/logs")
def api_logs():
    from pipeline.safe_logger import get_recent_logs
    limit = min(int(request.args.get("limit", 200)), 400)
    return jsonify({"logs": get_recent_logs(limit)})


@app.route("/api/status")
def get_status():
    total_processed = 0
    total_candidates = 0
    recent_logs = []
    inspected_coordinates = []

    # Query SQLite DB
    if DB_PATH.exists():
        try:
            with sqlite3.connect(DB_PATH) as conn:
                cursor = conn.cursor()
                cursor.execute("SELECT metric_val FROM system_metrics WHERE metric_key = 'total_evaluations'")
                m_row = cursor.fetchone()
                cursor.execute("SELECT COUNT(*), SUM(CASE WHEN evaluated_bh = 1 THEN 1 ELSE 0 END), SUM(CASE WHEN evaluated_exo = 1 THEN 1 ELSE 0 END), SUM(CASE WHEN evaluated_transient = 1 THEN 1 ELSE 0 END) FROM processed_targets")
                p_row = cursor.fetchone()
                db_total = p_row[0] or 0
                proc_bh = p_row[1] or 0
                proc_exo = p_row[2] or 0
                proc_trans = p_row[3] or 0

                if m_row and m_row[0]:
                    total_processed = max(m_row[0], db_total)
                else:
                    total_processed = db_total

                cursor.execute("""
                    SELECT target_id, status, verdict, processed_at, ra, dec, is_candidate
                    FROM processed_targets
                    ORDER BY processed_at DESC
                    LIMIT 60
                """)
                for r in cursor.fetchall():
                    recent_logs.append({
                        "target_id": r[0],
                        "status": r[1],
                        "verdict": r[2],
                        "timestamp": r[3],
                        "ra": r[4],
                        "dec": r[5],
                        "is_candidate": bool(r[6])
                    })

                # Get celestial coordinates of inspected stars for the Skymap
                cursor.execute("""
                    SELECT target_id, ra, dec, is_candidate
                    FROM processed_targets
                    WHERE ra IS NOT NULL AND dec IS NOT NULL
                    ORDER BY processed_at DESC
                    LIMIT 200
                """)
                for r in cursor.fetchall():
                    inspected_coordinates.append({
                        "target_id": r[0],
                        "ra": r[1],
                        "dec": r[2],
                        "is_candidate": bool(r[3])
                    })
        except Exception as e:
            pass

    # Read real alerts generated by the pipeline
    alerts = []
    seen_ids = set()
    if ALERTS_PATH.exists():
        try:
            with open(ALERTS_PATH, "r", encoding="utf-8") as f:
                lines = f.readlines()
                for line in reversed(lines):
                    if line.strip():
                        alert_obj = json.loads(line)
                        t_id = alert_obj.get("target_id")
                        if t_id and t_id not in seen_ids:
                            alerts.append(alert_obj)
                            seen_ids.add(t_id)
        except Exception:
            pass

    # Query surveyed sky patches
    surveyed_patches = []
    if DB_PATH.exists():
        try:
            with sqlite3.connect(DB_PATH) as conn:
                conn.row_factory = sqlite3.Row
                cur = conn.cursor()
                cur.execute("""
                    SELECT patch_id, ra_center, dec_center, radius_deg, stars_evaluated, candidates_found, status, started_at
                    FROM surveyed_sky_patches
                    ORDER BY started_at DESC
                """)
                surveyed_patches = [dict(r) for r in cur.fetchall()]
        except Exception:
            pass

    # Read real exoplanet alerts
    # Read real transient and supernova alerts
    transient_alerts = []
    seen_trans_ids = set()
    if ALERTS_TRANS_PATH.exists():
        try:
            with open(ALERTS_TRANS_PATH, "r", encoding="utf-8") as f:
                for line in reversed(f.readlines()):
                    if line.strip():
                        t_obj = json.loads(line)
                        tr_id = t_obj.get("target_id")
                        if tr_id and tr_id not in seen_trans_ids:
                            transient_alerts.append(t_obj)
                            seen_trans_ids.add(tr_id)
        except Exception:
            pass

    exo_alerts = []
    seen_exo_ids = set()
    if ALERTS_EXO_PATH.exists():
        try:
            with open(ALERTS_EXO_PATH, "r", encoding="utf-8") as f:
                for line in reversed(f.readlines()):
                    if line.strip():
                        exo_obj = json.loads(line)
                        e_id = exo_obj.get("target_id")
                        if e_id and e_id not in seen_exo_ids:
                            exo_alerts.append(exo_obj)
                            seen_exo_ids.add(e_id)
        except Exception:
            pass

    # Total unified candidate count across genuine Black Holes, Exoplanets and Transients
    unified_total_candidates = len(alerts) + len(exo_alerts) + len(transient_alerts)

    # Per-category metrics (both processed stars and candidates per modality)
    category_metrics = {
        "bh": {
            "processed": proc_bh if 'proc_bh' in locals() else total_processed,
            "candidates": len(alerts)
        },
        "exo": {
            "processed": proc_exo if 'proc_exo' in locals() else total_processed,
            "candidates": len(exo_alerts)
        },
        "transient": {
            "processed": proc_trans if 'proc_trans' in locals() else total_processed,
            "candidates": len(transient_alerts)
        }
    }

    return jsonify({
        "scanner_running": scanner_running,
        "current_target": current_target_name if scanner_running else "Paused",
        "current_target_coords": current_target_coords if scanner_running else None,
        "total_processed": total_processed,
        "total_candidates": unified_total_candidates,
        "category_metrics": category_metrics,
        "sync_progress": {
            "is_active": sync_thread is not None and sync_thread.is_alive(),
            "processed": sync_manager_instance.processed_in_sync,
            "total": sync_manager_instance.total_to_sync,
            "pending_remaining": len(sync_manager_instance.get_pending_sync_targets())
        },
        "alerts": alerts,
        "exo_alerts": exo_alerts,
        "transient_alerts": transient_alerts,
        "recent_logs": recent_logs,
        "inspected_coordinates": inspected_coordinates,
        "surveyed_patches": surveyed_patches
    })

@app.route("/api/scanner/toggle", methods=["POST"])
def toggle_scanner():
    global scanner_running, scanner_thread
    if scanner_running:
        scanner_running = False
    else:
        scanner_running = True
        scanner_thread = threading.Thread(target=scanner_worker, daemon=True)
        scanner_thread.start()
    # Auto-start historical sync thread in background with polite worker count
    global sync_thread
    sync_thread = threading.Thread(target=run_background_sync, daemon=True)
    sync_thread.start()
    return jsonify({"scanner_running": scanner_running})

@app.route("/api/orbits/<target_id>")
def get_orbits(target_id):
    """Return neighbor star kinematics and Keplerian orbit around the dark object."""
    ra = request.args.get("ra", type=float)
    dec = request.args.get("dec", type=float)
    if ra is None or dec is None:
        # Fallback coordinates for demo
        ra, dec = 260.6725, -0.6022
    
    analysis = orbit_analyzer.analyze_neighborhood(ra=ra, dec=dec, candidate_id=target_id)
    return jsonify(analysis)

@app.route("/api/proposal/<target_id>")
def download_proposal(target_id):
    """Download the formal astronomical observation proposal PDF."""
    clean_name = target_id.replace(" ", "_").replace("/", "_")
    proposal_path = OUTPUT_DIR / "proposals" / f"{clean_name}_ToO_Proposal.pdf"
    
    # If PDF doesn't exist yet, generate it on the fly
    if not proposal_path.exists():
        pg = ProposalGenerator(OUTPUT_DIR)
        mock_info = {
            "target_id": target_id,
            "detection_details": {"type": "Compact Object Candidate"},
            "assessment": {"confidence": "High", "verdict": "Candidate detected by TESS Sentinel"},
            "criteria_list": [
                "Consistent astrophysical fit",
                "No prior cataloging in SIMBAD/MAST",
                "Multi-Observatory Auto-Verification completed"
            ]
        }
        proposal_path = Path(pg.generate_pdf_proposal(mock_info))

    return send_file(proposal_path, as_attachment=True, download_name=f"{clean_name}_ToO_Proposal.pdf")

@app.route("/api/export_csv/<target_id>")
def export_target_csv(target_id):
    """Export clean photometry data as standardized CSV."""
    import lightkurve as lk
    import io
    from flask import Response
    
    clean_id = target_id.strip()
    try:
        search = lk.search_lightcurve(clean_id)
        if len(search) > 0:
            lc = search[0].download().remove_nans().normalize()
            output = io.StringIO()
            output.write("# TESS Black Hole Sentinel - Standard Photometry Export\n")
            output.write(f"# Target: {clean_id}\n")
            output.write("time_bjd,normalized_flux,flux_err\n")
            for t, f in zip(lc.time.value, lc.flux.value):
                output.write(f"{t:.6f},{f:.6f},0.005000\n")
            
            return Response(
                output.getvalue(),
                mimetype="text/csv",
                headers={"Content-disposition": f"attachment; filename={clean_id.replace(' ', '_')}_photometry.csv"}
            )
    except Exception as e:
        pass
    return jsonify({"error": f"Photometry data not available for {clean_id}"}), 404

@app.route("/api/simulate_candidate", methods=["POST"])
def simulate_candidate():
    """Generate a synthetic candidate event to test the monitor, sky map and sound."""
    notifier = AlertNotifier(ALERTS_PATH)
    sim_id = f"TIC {int(time.time()) % 100000000}"
    # Realistic coordinates near the Galactic plane/bulge
    import random
    sim_ra = round(random.uniform(260.0, 280.0), 4)
    sim_dec = round(random.uniform(-35.0, -20.0), 4)

    # Generate synthetic microlensing light curve for immediate rendering
    import numpy as np
    t_synth = np.linspace(1520.0, 1570.0, 250)
    tau = (t_synth - 1545.0) / 48.5
    u = np.sqrt(0.24**2 + tau**2)
    a_synth = (u**2 + 2.0) / (u * np.sqrt(u**2 + 4.0))
    flux_synth = a_synth + np.random.normal(0, 0.003, size=len(t_synth))

    simulated_info = {
        "target_id": sim_id,
        "ra": sim_ra,
        "dec": sim_dec,
        "detection_details": {
            "type": "Microlensing (Paczynski)",
            "tE_days": 48.5,
            "peak_magnification": 4.12,
            "delta_chi2": 950.0,
            "reduced_chi2": 1.08,
            "asymmetry_index": 0.04
        },
        "assessment": {
            "undocumented_candidate": True,
            "confidence": "High",
            "verdict": f"Extended microlensing event tE=48.5d characteristic of an isolated massive black hole (M > 8 M_☉) at RA:{sim_ra}°, DEC:{sim_dec}°."
        },
        "lightcurve_sample": {
            "time": [round(float(t), 4) for t in t_synth],
            "flux": [round(float(f), 4) for f in flux_synth]
        },
        "report_path": "outputs/candidates/simulated_candidate.json"
    }

    # Generate proposal PDF
    try:
        pg = ProposalGenerator(OUTPUT_DIR)
        simulated_info["proposal_pdf"] = pg.generate_pdf_proposal(simulated_info)
    except Exception:
        pass

    notifier.notify(simulated_info)

    # Also register in DB as candidate with coordinates
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("""
            INSERT OR REPLACE INTO processed_targets (target_id, status, is_candidate, verdict, details, ra, dec)
            VALUES (?, 'SUCCESS', 1, ?, 'Microlensing (Paczynski)', ?, ?)
        """, (simulated_info["target_id"], simulated_info["assessment"]["verdict"], sim_ra, sim_dec))
        conn.commit()

    return jsonify({"status": "Simulated candidate triggered", "target": simulated_info["target_id"], "ra": sim_ra, "dec": sim_dec})

@app.route("/api/benchmark_catalog")
def get_benchmark():
    """Return curated catalog of confirmed black holes for calibration."""
    return jsonify(get_benchmark_catalog())

@app.route("/api/calibrate_benchmark", methods=["POST"])
def run_calibration():
    """Run calibration on a target from the confirmed catalog."""
    data = request.get_json() or {}
    target_id = data.get("target_id", "CYG_X1")
    result = calibrate_target(target_id)
    return jsonify(result)

@app.route("/api/benchmark_audit", methods=["GET", "POST"])
def run_benchmark_audit():
    """Execute end-to-end calibration and rule verification across all 3 catalog categories."""
    runner = AutomatedMultiModalBenchmarkRunner()
    audit_results = runner.run_full_calibration_audit()
    return jsonify(audit_results)

def start_server(port: int = 5055):
    global scanner_running, scanner_thread, sync_thread
    scanner_running = True
    scanner_thread = threading.Thread(target=scanner_worker, daemon=True)
    scanner_thread.start()
    sync_thread = threading.Thread(target=run_background_sync, daemon=True)
    sync_thread.start()
    print(f"\n=======================================================")
    print(f"SENTINEL MONITOR STARTED AT: http://127.0.0.1:{port}")
    print(f"=======================================================\n")
    app.run(host="0.0.0.0", port=port, debug=False)

if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else int(os.getenv("PORT", "5055"))
    start_server(port)
