from apscheduler.schedulers.blocking import BlockingScheduler
from datetime import datetime
from apscheduler.events import EVENT_SCHEDULER_STARTED, EVENT_SCHEDULER_SHUTDOWN


from liq_dataflow.scheduler.config import Config, Logger
from liq_dataflow.scheduler.tasks import task_trf, task_file_manager_trf

def scheduler_event_listener(event):
    if event.code == EVENT_SCHEDULER_STARTED:
        print("Scheduler has started.")
    elif event.code == EVENT_SCHEDULER_SHUTDOWN:
        print("Scheduler has stopped.")

def start_scheduler():
    scheduler = BlockingScheduler(timezone=Config["scheduler"]["timezone"])
    current_time = datetime.now()
    print("Current time:", current_time)
    print(f"Scheduler started. Strategies will run every hour at :{Config['tasks']['task_trf']['interval']}.")

    # Add tasks
    # scheduler.add_job(task_trf, 'cron', minute=Config["tasks"]["task_trf"]["interval"], args=[Logger])
    # test only
    scheduler.add_job(task_trf, 'interval', minutes=1, args=[Logger])
    #scheduler.add_job(task2, 'cron', minute=Config["tasks"]["task2"]["interval"], args=[Logger])

    try:
        scheduler.start()
        return scheduler
    except (KeyboardInterrupt, SystemExit):
        pass
    except Exception as e:
        Logger.error(f"Scheduler failed: {e}")
        raise
