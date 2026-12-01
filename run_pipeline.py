"""End-to-end pipeline: prep -> analytics (metrics_summary.json) -> modeling (artifacts/)."""
import logging

from src import analytics, modeling

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s")
    analytics.run()
    modeling.run()
    logging.getLogger("pipeline").info("Pipeline complete: outputs/metrics_summary.json, artifacts/")
