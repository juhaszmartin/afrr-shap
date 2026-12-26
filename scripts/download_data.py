"""Downloads the raw data of the study that the published data package leaves out.

    PYTHONPATH=src python scripts/download_data.py                    # every series that is not in the package
    PYTHONPATH=src python scripts/download_data.py --countries AT,DE  # only for these countries
    PYTHONPATH=src python scripts/download_data.py --list             # only list the series and their parameters

Some publishers do not allow their data to be passed on. The package has the other series: unpack its raw_data.zip in the
repository folder. This script gets the rest from the publishers and stores it in the same folders. What it asks for is in
data/reference/data_series.csv, one row per country and series: publisher, document type, process type and area code of
the ENTSO-E request, years, and the dates on which the data of the paper were accessed. The period ends one day after the
test period (data.test_end in configs/default.yaml).

ENTSO-E and the operators revise values after they have published them, so a download can differ from the data of the paper.

Series that are complete on disk are not downloaded again, so an interrupted run can be repeated. Needs an ENTSO-E API key
(free, ENTSOE_API_KEY in .env) and for the Romanian prices pdftotext (package poppler-utils). The imbalance volume of SI has
to be saved by hand from Borzen's website, see scripts/borzen_import.py.
"""

import argparse
import os
import subprocess
import sys

import fill_entsoe_gaps as entsoe
import pandas as pd

from afrr_shap.config import TEST_END
from afrr_shap.data_series import COUNTRIES, missing_series, read_table, years
from afrr_shap.paths import PROJECT_ROOT

END = pd.Timestamp(TEST_END) + pd.Timedelta(days=1)
BY_HAND = {"borzen_import.py"}


def show(rows):
    for r in rows:
        request = ", ".join(
            part
            for part in (
                r["document_type"] and f"documentType={r['document_type']}",
                r["process_type"] and f"processType={r['process_type']}",
                r["other_parameters"],
                r["area"] and f"area {r['area']}",
                r["other_areas"] and f"from {r['other_areas']}",
            )
            if part
        )
        print(
            f"{r['country']}  {r['series']}: {r['content']}, {r['publisher']}, {r['years']}"
            + (f", {request}" if request else "")
        )


def download_entsoe(rows, workers):
    if not os.environ.get("ENTSOE_API_KEY"):
        sys.exit("missing ENTSOE_API_KEY: add it to .env (see README)")
    entsoe.run_series_job(
        entsoe.download_series,
        tasks=[(r["country"], r["series"], years(r)) for r in rows],
        workers=workers,
        log_path=entsoe.LOG.with_name("download_log.json"),
        end=END,
    )


def arguments(script, rows):
    """The operator scripts take no country, except the one that serves two."""
    if script == "official_prices_download.py":
        return [",".join(r["country"] for r in rows)]
    return []


def main(argv=None):
    parser = argparse.ArgumentParser(description="Download the raw data of the study.")
    parser.add_argument(
        "--countries",
        type=entsoe.csv_values,
        help="comma-separated country codes (default: all)",
    )
    parser.add_argument(
        "--list", action="store_true", help="only list the series and their parameters"
    )
    parser.add_argument(
        "--workers",
        type=entsoe.positive_int,
        default=4,
        help="number of parallel ENTSO-E downloads (default: 4)",
    )
    args = parser.parse_args(argv)
    unknown = set(args.countries or ()) - set(COUNTRIES)
    if unknown:
        parser.error(f"not in the study: {', '.join(sorted(unknown))}")

    if args.list:
        show(r for r in read_table(args.countries) if r["in_package"] == "no")
        return
    todo = [r for r, _ in missing_series(args.countries) if r["in_package"] == "no"]
    if entsoe_rows := [r for r in todo if r["document_type"]]:
        download_entsoe(entsoe_rows, args.workers)
    by_script = {}
    for r in todo:
        if not r["document_type"] and r["script"] not in BY_HAND:
            by_script.setdefault(r["script"], []).append(r)
    failed = []
    for script, rows in by_script.items():
        print(f"\n{script}: {', '.join(sorted({r['country'] for r in rows}))}")
        command = [sys.executable, str(PROJECT_ROOT / "scripts" / script)]
        run = subprocess.run(
            command + arguments(script, rows), cwd=PROJECT_ROOT, check=False
        )
        if run.returncode:
            failed.append(script)

    print()
    if failed:
        print(f"Stopped with an error: {', '.join(failed)}")
    missing = missing_series(args.countries)
    for r, absent in missing:
        if r["in_package"] == "no":
            by_hand = r["script"] in BY_HAND
            print(
                f"Still missing: {r['country']} {r['series']} {' '.join(map(str, absent))}"
                + (f" (by hand: scripts/{r['script']})" if by_hand else "")
            )
    if in_package := sum(r["in_package"] == "yes" for r, _ in missing):
        print(
            f"{in_package} series of the data package are not here: unpack its raw_data.zip in {PROJECT_ROOT}"
        )
    if failed or missing:
        sys.exit("Run this script again for what is missing; it keeps what is there.")
    print("All series are there. Next: scripts/preprocess_all.py")


if __name__ == "__main__":
    main()
