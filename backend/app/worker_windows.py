# worker_windows.py
from redis import Redis
from rq import Queue, SimpleWorker
from app.tasks import analyze_file

redis_conn = Redis.from_url("redis://localhost:6379")
q = Queue(connection=redis_conn)

if __name__ == "__main__":
    print("Windows RQ Worker listening on 'default' queue...")
    worker = SimpleWorker([q], connection=redis_conn)  # SimpleWorker avoids signals
    worker.work()
