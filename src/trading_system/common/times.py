"""Moments and time zones: what every module that stores or compares times needs."""

from datetime import datetime, timezone


def aware(moment: datetime) -> datetime:
    """The same moment with a time zone. A naive one is UTC: that is how SQLite hands back the times
    it was given."""
    return moment.replace(tzinfo=timezone.utc) if moment.tzinfo is None else moment


def to_utc(moment: datetime) -> datetime:
    """The moment in UTC. Times go into SQLite as the fields they have, so they must be UTC first."""
    return aware(moment).astimezone(timezone.utc)
