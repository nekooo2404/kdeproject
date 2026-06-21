from __future__ import annotations

"""Evaluation facade for holdout, cross-validation, synthetic queries, and confusion reports."""

from utils import cross_validate_config, evaluate_documents, evaluate_synthetic_tweets, synthetic_confusion_report

__all__ = ["cross_validate_config", "evaluate_documents", "evaluate_synthetic_tweets", "synthetic_confusion_report"]
