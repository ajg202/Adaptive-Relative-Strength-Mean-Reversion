"""One scheduler, ET-aware. (APScheduler; `pip install apscheduler`)

  16:20 ET  decision cycle   (after the close, data settled)
  09:35 ET  execution cycle  (a few minutes after the open, avoids the opening auction chaos)
  */10 min  health check during market hours

Holidays: the broker's market clock gates execution, so closed days are harmless no-ops.
"""
from __future__ import annotations

from arsmr.pipeline import TradingPipeline


def start(pipe: TradingPipeline) -> None:
    from apscheduler.schedulers.blocking import BlockingScheduler
    from apscheduler.triggers.cron import CronTrigger

    tz = "America/New_York"
    sch = BlockingScheduler(timezone=tz)
    sch.add_job(pipe.run_decision_cycle, CronTrigger(day_of_week="mon-fri", hour=16, minute=20, timezone=tz),
                id="decide", max_instances=1, coalesce=True)
    sch.add_job(pipe.run_execution_cycle, CronTrigger(day_of_week="mon-fri", hour=9, minute=35, timezone=tz),
                id="execute", max_instances=1, coalesce=True)
    sch.add_job(pipe.health_check, CronTrigger(day_of_week="mon-fri", hour="9-15", minute="*/10", timezone=tz),
                id="health", max_instances=1, coalesce=True)
    sch.start()
