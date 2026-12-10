"""One durable SQLite consumer. Unsafe GPU state stops dispatch, never resubmits."""
from datetime import datetime, timezone
import logging

from .engine import ComfyEngine, EngineCancelled, EngineError, EngineUnsafe, classify_error

log = logging.getLogger(__name__)


def now():
    return datetime.now(timezone.utc).isoformat()


def claim_next(db):
    with db.transaction() as connection:
        if connection.execute("SELECT 1 FROM jobs WHERE status='running' LIMIT 1").fetchone():
            return None
        item = connection.execute("SELECT * FROM jobs WHERE status='queued' ORDER BY created_at,rowid LIMIT 1").fetchone()
        if item is None:
            return None
        started = now()
        connection.execute("UPDATE jobs SET status='running',started_at=?,error=NULL,error_code=NULL WHERE id=? AND status='queued'", (started, item['id']))
        result = dict(item)
        result.update(status='running', started_at=started, error=None, error_code=None)
        return result


def finish(db, job_id, result):
    finished = now()
    row = db.one('SELECT started_at FROM jobs WHERE id=?', (job_id,))
    elapsed = result['elapsed_seconds']
    if row and row['started_at']:
        elapsed = max(0, (datetime.fromisoformat(finished) - datetime.fromisoformat(row['started_at'])).total_seconds())
    db.execute("UPDATE jobs SET status='succeeded',finished_at=?,error=NULL,error_code=NULL,submission_state='completed',"
               "image_path=?,image_sha256=?,elapsed_seconds=? WHERE id=? AND status='running'",
               (finished, result['image_path'], result['image_sha256'], round(elapsed, 3), job_id))


def run_worker(db, settings, stop_event):
    engine = ComfyEngine(settings)
    _mark(db, 'running', None)
    try:
        recovered = False
        while not stop_event.is_set():
            try:
                if hasattr(engine, 'ensure_ready'):
                    ready = engine.ensure_ready(stop_event)
                else:
                    ready = engine.online()
                if not ready:
                    stop_event.wait(1)
                    continue
                if not recovered:
                    reconcile_running(db)
                    for item in db.all("SELECT * FROM jobs WHERE status='running' ORDER BY started_at,id"):
                        execute(db, engine, item, stop_event, resume=True)
                    recovered = True
                if stop_event.is_set():
                    break
                queue = engine.queue()
                if queue['queue_running'] or queue['queue_pending']:
                    stop_event.wait(1)
                    continue
                item = claim_next(db)
                if item is None:
                    stop_event.wait(1)
                    continue
                execute(db, engine, item, stop_event)
            except EngineUnsafe as exc:
                _mark(db, f'engine_error', str(exc))
                log.error('Worker halted safely: %s', exc)
                return
            except Exception as exc:
                _mark(db, f'fatal', str(exc))
                log.exception('Worker polling error')
                stop_event.wait(1)
    finally:
        _mark(db, 'stopped', None)
        engine.close()


def reconcile_running(db):
    """重启协调：没有引擎任务 ID 的 running 记录不可能已提交，直接收敛为失败。"""
    for item in db.all("SELECT id FROM jobs WHERE status='running' AND (prompt_id IS NULL OR prompt_id='')"):
        db.execute("UPDATE jobs SET status='failed',finished_at=?,error=?,error_code='not_submitted' "
                   "WHERE id=? AND status='running'", (now(), '服务重启前任务未完成提交，请重新生成。', item['id']))


def _mark(db, status, last_error):
    """Worker heartbeats/status land in meta so other endpoints can query safely."""
    try:
        db.execute('INSERT OR REPLACE INTO meta(key,value) VALUES(?,?)',
                   ('worker_status', status + (f' | {last_error}' if last_error else '')))
    except Exception:
        pass  # meta 表不存在或临时锁争用不影响主流程


def execute(db, engine, item, stop_event, resume=False):
    def persist(prompt_id):
        db.execute("UPDATE jobs SET prompt_id=?,submission_state='pending',submitted_at=? WHERE id=? AND status='running'",
                   (prompt_id, now(), item['id']))

    def submitted(prompt_id):
        db.execute("UPDATE jobs SET submission_state='submitted' WHERE id=? AND status='running'", (item['id'],))

    def cancel_requested():
        row = db.one('SELECT cancel_requested FROM jobs WHERE id=?', (item['id'],))
        return bool(row and row['cancel_requested'])

    # worker 是单任务串行执行，回调只在当前任务期间有效。
    engine.on_submitted = submitted
    engine.cancel_check = cancel_requested
    try:
        result = engine.resume(item, stop_event) if resume else engine.generate(item, persist, stop_event)
        finish(db, item['id'], result)
    except EngineCancelled as exc:
        db.execute("UPDATE jobs SET status='cancelled',finished_at=?,error=?,error_code='cancelled',"
                   "cancel_state='confirmed' WHERE id=? AND status='running'", (now(), str(exc), item['id']))
    except EngineUnsafe as exc:
        # Keep running/prompt_id for reconciliation after an operator restores connectivity.
        db.execute("UPDATE jobs SET error=?,error_code=?,"
                   "submission_state=CASE WHEN submission_state='pending' THEN 'unknown' ELSE submission_state END "
                   "WHERE id=?", (str(exc), exc.code, item['id']))
        raise
    except Exception as exc:
        log.exception('Job %s failed', item['id'])
        message = str(exc) if isinstance(exc, EngineError) else '生成失败，请稍后重试或联系管理员。'
        code = classify_error(exc)
        db.execute("UPDATE jobs SET status='failed',finished_at=?,error=?,error_code=? WHERE id=? AND status='running'",
                   (now(), message, code, item['id']))
    finally:
        engine.on_submitted = None
        engine.cancel_check = None
