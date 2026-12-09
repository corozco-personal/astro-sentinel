"""Run the general pipeline and print per-target validation results."""

import argparse
import json
from itertools import islice
from tempfile import TemporaryDirectory
from pathlib import Path

import numpy as np

from pipeline.shared.application.composition import build_default_pipeline
from pipeline.safe_logger import safe_print as print
from pipeline.shared.application.sky_patch_manager import SkyPatchManager


def encode_value(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return str(value)


def print_result(result):
    target = result["target_id"]
    if "catalog" in result:
        acquisition = {"observations": result["observations"], "catalog": result["catalog"]}
        print(f"[{target}] INPUT {json.dumps(acquisition, default=encode_value)}")

    errors = result.get("branch_errors", {})
    for name, branch in result["branches"].items():
        if branch is None:
            message = f"ERROR {errors[name]}" if name in errors else "NOT RUN"
            print(f"[{target}] {name} {message}")
            continue

        for check, evidence in branch.get("validation_results", {}).items():
            label = f"[{target}] {name}.{check}"
            if evidence is None:
                print(f"{label} NOT RUN")
                continue
            metrics = {key: value for key, value in evidence.items() if key not in ("model_flux", "tests")}
            print(f"{label} {json.dumps(metrics, default=encode_value)}")
            for subcheck, measurement in evidence.get("tests", {}).items():
                print(f"{label}.{subcheck} {json.dumps(measurement, default=encode_value)}")

        finding = result["findings"][name]
        status = "CANDIDATE" if finding.is_candidate else "NO CANDIDATE"
        print(f"[{target}] {name} {status} {finding.verdict}")

    print(f"[{target}] END {result['status']} {result['verdict']}")


def automatic_targets(manager):
    """Use the observatory's sky-patch selection for this console session."""
    seen = set()
    while (patch := manager.select_next_patch()) is not None:
        ra, dec, patch_id, radius, targets = patch
        manager.start_patch(patch_id, ra, dec, radius)
        print(f"[{patch_id}] TIC targets: {len(targets)}")
        evaluated = 0
        for target in targets:
            if target not in seen:
                seen.add(target)
                evaluated += 1
                yield target
        manager.complete_patch(patch_id, evaluated, 0)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Analyze TESS targets and print every branch's validation results.")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--target", action="append", help="Target identifier. Repeat for multiple stars.")
    source.add_argument("--targets-file", type=Path, help="One target identifier per line.")
    parser.add_argument("--sector", type=int, help="Restrict photometry to a TESS observing sector.")
    parser.add_argument("--max-targets", type=int, help="Stop after analyzing this many stars.")
    args = parser.parse_args(argv)
    if args.max_targets is not None and args.max_targets < 1:
        parser.error("--max-targets must be positive.")

    targets = args.target
    if args.targets_file is not None:
        try:
            targets = [line.partition("#")[0].strip() for line in args.targets_file.read_text(encoding="utf-8").splitlines()]
            targets = [target for target in targets if target]
        except (OSError, UnicodeError) as error:
            parser.error(str(error))
    if targets is not None and not targets:
        parser.error("The target file is empty.")

    pipeline = build_default_pipeline()
    try:
        with TemporaryDirectory(prefix="astro-sentinel-console-") as directory:
            if targets is None:
                manager = SkyPatchManager(Path(directory) / "sky-patches.db")
                targets = automatic_targets(manager)
            exit_code = analyze_targets(pipeline, islice(targets, args.max_targets), args.sector)
    except KeyboardInterrupt:
        print("\n[Console] Scan stopped.")
        exit_code = 130
    except Exception as error:
        print(f"[Console] Scan failed: {error}")
        exit_code = 1
    finally:
        pipeline.close()
    return exit_code


def analyze_targets(pipeline, targets, sector):
    exit_code = 0
    for target in targets:
        target = target.strip()
        if target.isdecimal():
            target = f"TIC {target}"
        print(f"\n[{target}] START")
        try:
            result = pipeline.analyze_target(target, sector=sector)
        except Exception as error:
            print(f"[{target}] END ERROR {error}")
            exit_code = 1
            continue
        print_result(result)
        if result["status"] == "ERROR":
            exit_code = 1
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
