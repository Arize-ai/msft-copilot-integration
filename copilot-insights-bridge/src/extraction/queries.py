"""KQL query definitions for Azure Application Insights."""

from __future__ import annotations

from datetime import datetime, timedelta


def build_custom_events_query(
    start_time: datetime,
    end_time: datetime,
    exclude_design_mode: bool = True,
    window_by: str = "event",
    event_time_margin: timedelta = timedelta(hours=1),
) -> str:
    """Build a KQL query that fetches Copilot Studio events from ``customEvents``.

    Parameters
    ----------
    start_time:
        Inclusive lower bound for the event timestamp.
    end_time:
        Exclusive upper bound for the event timestamp.
    exclude_design_mode:
        When ``True``, rows where ``customDimensions['designMode'] == "True"``
        are filtered out so that only production traffic is returned.
    window_by:
        ``"event"`` bounds ``timestamp``; ``"ingestion"`` bounds
        ``ingestion_time()`` instead, so late-arriving events are not missed.
    event_time_margin:
        With ``"ingestion"``: the oldest event ``timestamp`` accepted, as a
        margin before *start_time*.  It also bounds the table scan.

    Returns
    -------
    str
        A ready-to-execute KQL query string.
    """
    start_iso = start_time.isoformat()
    end_iso = end_time.isoformat()

    design_mode_filter = ""
    if exclude_design_mode:
        design_mode_filter = (
            '| extend _dm = coalesce(tostring(customDimensions["DesignMode"]), tostring(customDimensions["designMode"]), "False")\n'
            '| where _dm != "True"\n'
        )

    if window_by == "ingestion":
        floor_iso = (start_time - event_time_margin).isoformat()
        window = (
            f"| where timestamp >= datetime({floor_iso})\n"
            "| extend ingested_at = ingestion_time()\n"
            f"| where ingested_at >= datetime({start_iso})\n"
            f"| where ingested_at < datetime({end_iso})\n"
        )
        extra_col = "    ingested_at,\n"
    elif window_by == "event":
        window = (
            f"| where timestamp >= datetime({start_iso})\n"
            f"| where timestamp < datetime({end_iso})\n"
        )
        extra_col = ""
    else:
        raise ValueError(f"window_by must be 'event' or 'ingestion', got {window_by!r}")

    return (
        "customEvents\n"
        f"{window}"
        f"{design_mode_filter}"
        "| project\n"
        "    timestamp,\n"
        f"{extra_col}"
        "    name,\n"
        "    operation_Id,\n"
        "    operation_ParentId,\n"
        "    session_Id,\n"
        "    cloud_RoleName,\n"
        "    cloud_RoleInstance,\n"
        "    application_Version,\n"
        "    customDimensions\n"
        "| order by timestamp asc"
    )
