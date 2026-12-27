"""The bot's alerts: a CRITICAL log line and a counter for Prometheus."""

import logging
from abc import ABC, abstractmethod

from trading_system.observability import metrics


class AlertManager(ABC):
    """Interface for sending critical alerts."""

    @abstractmethod
    def send_alert(self, title: str, message: str) -> None:
        """Sends an alert with the given title and message."""
        pass


class LoggingAlertManager(AlertManager):
    """
    Implements AlertManager by logging the alert, and counts it for Prometheus (whose Alertmanager
    is what sends anything out). No undocumented external services are used.
    """

    def __init__(self, logger: logging.Logger) -> None:
        self.logger = logger

    def send_alert(self, title: str, message: str) -> None:
        """Logs the alert and counts it."""
        metrics.alert_raised()
        self.logger.critical(f"ALERT: {title} - {message}", extra={"component": "AlertManager"})
