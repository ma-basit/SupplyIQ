
import logging
import time
import argparse

from src.config import BASE_DIR
from src.ingestion import ingest_all
from src.validation import create_connection, validate_all
from src.transformation import transform_all
from src.loading import load_all
from src.incremental import run_incremental


LOG_DIR = BASE_DIR / "logs"
LOG_DIR.mkdir(exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.FileHandler(
            LOG_DIR / "pipeline.log",
            encoding="utf-8"
        ),
        logging.StreamHandler()
    ]
)

logger = logging.getLogger("SupplyIQ")


def run_stage(name, function, *args):
    start = time.perf_counter()

    logger.info("Started: %s", name)

    function(*args)

    elapsed = time.perf_counter() - start

    logger.info(
        "Completed: %s | %.2f seconds",
        name,
        elapsed
    )


def run_pipeline(mode):
    start = time.perf_counter()

    logger.info("SupplyIQ pipeline started")
    logger.info("Execution mode: %s", mode)

    try:
        if mode == "full":
            run_stage("Data ingestion", ingest_all)

            with create_connection() as con:
                run_stage(
                    "Source validation",
                    validate_all,
                    con
                )

                run_stage(
                    "Data transformation",
                    transform_all,
                    con
                )

            run_stage("Warehouse loading", load_all)

        elif mode == "incremental":
            run_stage(
                "Incremental loading",
                run_incremental
            )

        elapsed = time.perf_counter() - start

        logger.info(
            "Pipeline completed successfully | %.2f seconds",
            elapsed
        )

    except Exception:
        logger.exception("Pipeline execution failed")
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--mode",
        choices=["full", "incremental"],
        default="full"
    )

    args = parser.parse_args()

    run_pipeline(args.mode)
