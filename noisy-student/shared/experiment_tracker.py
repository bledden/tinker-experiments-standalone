"""
Experiment tracking with wandb support.

Provides optional wandb integration for experiment tracking.
Falls back gracefully if wandb is not available.
"""

import os
import json
import logging
from typing import Dict, Any, Optional
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path

logger = logging.getLogger(__name__)

# Try to import wandb
try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    wandb = None
    WANDB_AVAILABLE = False


@dataclass
class ExperimentConfig:
    """Configuration for experiment tracking."""
    project_name: str = "noisy-student"
    experiment_name: Optional[str] = None
    use_wandb: bool = True
    output_dir: str = "./results"
    tags: list = None

    def __post_init__(self):
        if self.tags is None:
            self.tags = []
        if self.experiment_name is None:
            self.experiment_name = f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"


class ExperimentTracker:
    """
    Unified experiment tracking interface.

    Supports:
    - wandb (if available and enabled)
    - Local JSON logging (always)
    """

    def __init__(self, config: ExperimentConfig):
        self.config = config
        self.run = None
        self.local_logs = []

        # Create output directory
        self.output_dir = Path(config.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Initialize wandb if available and enabled
        if config.use_wandb and WANDB_AVAILABLE:
            try:
                self.run = wandb.init(
                    project=config.project_name,
                    name=config.experiment_name,
                    tags=config.tags,
                    reinit=True,
                )
                logger.info(f"wandb run initialized: {self.run.url}")
            except Exception as e:
                logger.warning(f"Failed to initialize wandb: {e}")
                self.run = None
        elif config.use_wandb and not WANDB_AVAILABLE:
            logger.info("wandb not available, using local logging only")

    def log(self, metrics: Dict[str, Any], step: Optional[int] = None):
        """
        Log metrics.

        Args:
            metrics: Dictionary of metric name -> value
            step: Optional step number
        """
        # Add timestamp
        record = {
            "timestamp": datetime.now().isoformat(),
            "step": step,
            **metrics,
        }
        self.local_logs.append(record)

        # Log to wandb if available
        if self.run is not None:
            try:
                wandb.log(metrics, step=step)
            except Exception as e:
                logger.warning(f"wandb log failed: {e}")

    def log_config(self, config: Dict[str, Any]):
        """Log experiment configuration."""
        if self.run is not None:
            try:
                wandb.config.update(config)
            except Exception as e:
                logger.warning(f"wandb config update failed: {e}")

        # Always save locally
        config_path = self.output_dir / "config.json"
        with open(config_path, "w") as f:
            json.dump(config, f, indent=2, default=str)

    def log_summary(self, summary: Dict[str, Any]):
        """Log experiment summary."""
        if self.run is not None:
            try:
                for key, value in summary.items():
                    wandb.run.summary[key] = value
            except Exception as e:
                logger.warning(f"wandb summary update failed: {e}")

    def save_artifact(self, name: str, data: Any, artifact_type: str = "dataset"):
        """Save an artifact (model, dataset, etc.)."""
        # Save locally
        artifact_path = self.output_dir / f"{name}.json"
        with open(artifact_path, "w") as f:
            json.dump(data, f, indent=2, default=str)

        # Upload to wandb if available
        if self.run is not None:
            try:
                artifact = wandb.Artifact(name, type=artifact_type)
                artifact.add_file(str(artifact_path))
                self.run.log_artifact(artifact)
            except Exception as e:
                logger.warning(f"wandb artifact upload failed: {e}")

    def finish(self):
        """Finish the experiment run."""
        # Save local logs
        logs_path = self.output_dir / "logs.json"
        with open(logs_path, "w") as f:
            json.dump(self.local_logs, f, indent=2)

        # Finish wandb run
        if self.run is not None:
            try:
                wandb.finish()
            except Exception as e:
                logger.warning(f"wandb finish failed: {e}")

        logger.info(f"Experiment logs saved to {self.output_dir}")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.finish()
        return False
