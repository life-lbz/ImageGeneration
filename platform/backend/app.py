import asyncio
import hmac
import json
import logging
import os
import re
import secrets
import sqlite3
import threading
import time
import uuid
from collections import Counter, defaultdict, deque
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Annotated, Literal

from fastapi import Depends, FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field, StrictInt, field_validator
from starlette.responses import JSONResponse

from . import models as model_catalog
from . import templates as template_catalog
from . import workflow as workflow_contract
from .config import Settings
from .db import Database
from .engine import ComfyEngine, EngineError
from .formats import ASPECT_SIZES, SIZE_ASPECTS, job_dimensions
from .security import bootstrap_admin, check_password, create_user, hash_password, now, token_hash
from .worker import finish

COOKIE = 'moss_session'
log = logging.getLogger(__name__)


class Login(BaseModel):
    model_config = ConfigDict(extra='forbid')
    username: str = Field(min_length=1, max_length=32)
    password: str = Field(min_length=1, max_length=128)


class JobInput(BaseModel):
    model_config = ConfigDict(extra='forbid')
    # 选择模板时可省略提示词与默认参数，由服务端按模板版本补齐。
    prompt: str = Field(default='', max_length=4000)
    negative_prompt: str = Field(default='', max_length=4000)
    steps: StrictInt | None = None
    seed: StrictInt = Field(default=42, ge=0, le=4294967295)
    aspect_ratio: Literal['1:1', '16:9', '9:16'] | None = None
    template_id: str | None = Field(default=None, max_length=64)
    request_id: str | None = Field(default=None, max_length=64)

    @field_validator('prompt')
    @classmethod
    def nonblank(cls, value):
        if len(value) > 4000:
            raise ValueError('提示词过长')
        return value.strip()

    @field_validator('steps')
    @classmethod
    def allowed_steps(cls, value):
        allowed = model_catalog.current()['allowed_steps']
        if value is not None and value not in allowed:
            raise ValueError('步数须为' + '、'.join(str(step) for step in allowed))
        return value


class FeedbackInput(BaseModel):
    model_config = ConfigDict(extra='forbid')
    rating: StrictInt = Field(ge=1, le=5)
    category: Literal['off_topic', 'composition', 'artifact', 'other', 'none'] = 'none'
    note: str = Field(default='', max_length=500)


class UserInput(BaseModel):
    model_config = ConfigDict(extra='forbid')
    username: str = Field(min_length=3, max_length=32)
    password: str = Field(min_length=10, max_length=128)


class UserUpdate(BaseModel):
    model_config = ConfigDict(extra='forbid')
    is_active: bool | None = None
    password: str | None = Field(default=None, min_length=10, max_length=128)


class PasswordChange(BaseModel):
    model_config = ConfigDict(extra='forbid')
    current_password: str = Field(min_length=1, max_length=128)
    new_password: str = Field(min_length=10, max_length=128)


def create_app(settings=None):
    settings = settings or Settings()
    db = Database(settings.db_path)
    if settings.bootstrap_default_admin:
        bootstrap_admin(db)
    stop = threading.Event()
    limiter_lock = threading.Lock()
    attempts = defaultdict(deque)

    @asynccontextmanager
    async def lifespan(app):
        thread = None
        lock_file = None
        app.state.engine = ComfyEngine(settings)
        if settings.worker_enabled:
            # One process per SQLite worker. A second instance must fail closed.
            lock_file = open(settings.data_dir / 'worker.lock', 'a+b')
            try:
                if os.name == 'nt':
                    import msvcrt
                    lock_file.seek(0)
                    if not lock_file.read(1):
                        lock_file.write(b'0')
                        lock_file.flush()
                    lock_file.seek(0)
                    msvcrt.locking(lock_file.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                lock_file.close()
                raise RuntimeError('已有平台worker运行，请勿多开后端')
            from .worker import run_worker
            stop.clear()
            thread = threading.Thread(target=run_worker, args=(db, settings, stop), daemon=True, name='moss-worker')
            app.state.worker_thread = thread
            thread.start()
        try:
            yield
        finally:
            stop.set()
            if thread:
                # Keep the singleton lock until targeted GPU cancellation is confirmed.
                await asyncio.to_thread(thread.join)
            if lock_file:
                lock_file.close()
            app.state.engine.close()

    app = FastAPI(title='ImageGeneration', lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.state.db = db
    app.state.settings = settings
    app.state.worker_thread = None

    @app.middleware('http')
    async def request_logger(request: Request, call_next):
        rid = uuid.uuid4().hex[:12]
        request.state.request_id = rid
        start = time.perf_counter()
        try:
            response = await call_next(request)
        except HTTPException:
            raise
        except Exception:
            log.exception('Unhandled exception on %s %s rid=%s', request.method, request.url.path, rid)
            response = JSONResponse({'detail': '服务内部错误', 'request_id': rid}, status_code=500)
        elapsed_ms = (time.perf_counter() - start) * 1000
        log.info('%s %s %d rid=%s %.1fms', request.method, request.url.path, response.status_code, rid, elapsed_ms)
        response.headers['X-Request-Id'] = rid
        return response

    @app.middleware('http')
    async def trust_boundary(request: Request, call_next):
        origin = request.headers.get('origin')
        if request.method not in ('GET', 'HEAD', 'OPTIONS'):
            if (origin and origin not in settings.allowed_origins) or request.headers.get('sec-fetch-site') == 'cross-site':
                return JSONResponse({'detail': '请求来源不受信任'}, status_code=403)
        response = await call_next(request)
        response.headers['Cache-Control'] = 'no-store'
        response.headers['X-Content-Type-Options'] = 'nosniff'
        response.headers['X-Frame-Options'] = 'DENY'
        return response

    def current(request: Request):
        token = request.cookies.get(COOKIE, '')
        if not token or len(token) > 128:
            raise HTTPException(401, '请先登录')
        session = db.one('SELECT s.csrf_token,s.token_hash,u.id,u.username,u.role,u.is_active,u.must_change_password FROM sessions s JOIN users u ON u.id=s.user_id WHERE s.token_hash=? AND s.expires_at>?', (token_hash(token), time.time()))
        if not session or not session['is_active']:
            raise HTTPException(401, '登录已失效，请重新登录')
        if session['must_change_password'] and request.url.path not in ('/api/auth/session','/api/auth/logout','/api/auth/change-password'):
            raise HTTPException(403, '首次登录必须先修改密码')
        return session

    def write_user(request: Request, user=Depends(current)):
        csrf = request.headers.get('X-CSRF-Token', '')
        if not hmac.compare_digest(csrf, user['csrf_token']):
            raise HTTPException(403, '安全校验失败，请刷新页面后重试')
        return user

    def admin(user=Depends(current)):
        if user['role'] != 'admin':
            raise HTTPException(403, '需要管理员权限')
        return user

    def write_admin(user=Depends(write_user)):
        if user['role'] != 'admin':
            raise HTTPException(403, '需要管理员权限')
        return user

    def public_user(user):
        return {**{k: user[k] for k in ('id', 'username', 'role')},
                'must_change_password': bool(user.get('must_change_password', False))}

    def owned(jid, user):
        job = db.one('SELECT * FROM jobs WHERE id=? AND owner_id=?', (jid, user['id']))
        if not job:
            raise HTTPException(404, '记录不存在')
        return job

    def public_job(job):
        fields = ('id', 'prompt', 'negative_prompt', 'steps', 'seed', 'status', 'created_at', 'started_at', 'finished_at',
                  'error', 'error_code', 'elapsed_seconds', 'template_id', 'workflow_version', 'submission_state',
                  'attempt', 'source_job_id', 'rating', 'feedback_category', 'feedback_note')
        result = {k: job.get(k) for k in fields}
        queued = db.all("SELECT id FROM jobs WHERE status='queued' ORDER BY created_at,rowid") if job['status'] == 'queued' else []
        ids = [row['id'] for row in queued]
        width, height = job_dimensions(job)
        result.update(width=width, height=height, aspect_ratio=SIZE_ASPECTS[(width,height)], image_url=f'/api/jobs/{job["id"]}/image' if job['status'] == 'succeeded' else None,
                      queue_position=ids.index(job['id']) + 1 if job['id'] in ids else None,
                      cancel_requested=bool(job.get('cancel_requested', 0)))
        return result

    @app.get('/health')
    async def health(request: Request):
        db_ok = True
        try:
            db.one('SELECT 1')
        except sqlite3.Error as exc:
            db_ok = False
            log.warning('health: db probe failed: %s', exc)
        # ComfyEngine.online() 是同步 HTTP，丢到线程池避免阻塞 uvicorn worker 线程。
        engine_ok = await asyncio.to_thread(app.state.engine.online)
        worker_meta = db.one("SELECT value FROM meta WHERE key='worker_status'")
        worker_status = (worker_meta['value'] if worker_meta else None) if worker_meta else None
        worker_ok = True
        if settings.worker_enabled:
            if not app.state.worker_thread or not app.state.worker_thread.is_alive():
                worker_ok = False
            elif worker_status and worker_status.startswith(('engine_error', 'fatal')):
                worker_ok = False
        status = 200 if (db_ok and engine_ok and worker_ok) else 503
        return JSONResponse(
            {'status': 'ok' if status == 200 else 'degraded',
             'db': db_ok, 'engine': engine_ok, 'worker': worker_ok, 'worker_status': worker_status,
             'request_id': getattr(request.state, 'request_id', None)},
            status_code=status,
        )

    @app.get('/api/auth/bootstrap')
    def bootstrap_status():
        pending = db.one("SELECT id FROM users WHERE username='admin' AND role='admin' AND is_active=1 AND must_change_password=1")
        return {'initial_setup_required': bool(pending)}

    @app.post('/api/auth/login')
    def login(body: Login, request: Request, response: Response):
        key = request.client.host if request.client else 'local'
        with limiter_lock:
            bucket = attempts[key]
            window_expire = time.time() - settings.login_rate_window
            while bucket and bucket[0] < window_expire:
                bucket.popleft()
            if len(bucket) >= settings.login_rate_max:
                raise HTTPException(429, f'登录尝试过多，请{settings.login_rate_window // 60}分钟后再试')
            bucket.append(time.time())
        user = db.one('SELECT * FROM users WHERE username=?', (body.username,))
        # Do a comparable hash operation for nonexistent users to reduce enumeration.
        encoded = user['password_hash'] if user else hash_password('NonexistentUserDummyPassword')
        valid = check_password(body.password, encoded)
        if not user or not valid or not user['is_active']:
            raise HTTPException(401, '账号或密码错误')
        token, csrf = secrets.token_urlsafe(48), secrets.token_urlsafe(32)
        with db.transaction() as c:
            # Recheck active/password state inside the insert transaction (disable/login race).
            active = c.execute('SELECT is_active,password_hash FROM users WHERE id=?', (user['id'],)).fetchone()
            if not active['is_active'] or active['password_hash'] != user['password_hash']:
                raise HTTPException(401, '账号或密码错误')
            old_token = request.cookies.get(COOKIE)
            if old_token:
                c.execute('DELETE FROM sessions WHERE token_hash=?', (token_hash(old_token),))
            c.execute('DELETE FROM sessions WHERE expires_at<=?', (time.time(),))
            c.execute('INSERT INTO sessions VALUES(?,?,?,?)', (token_hash(token), user['id'], csrf, time.time() + settings.session_seconds))
        response.set_cookie(COOKIE, token, httponly=True, secure=settings.secure_cookie, samesite='strict', max_age=settings.session_seconds, path='/')
        return {'user': public_user(user), 'csrf_token': csrf}

    @app.get('/api/auth/session')
    def session(user=Depends(current)):
        return {'user': public_user(user), 'csrf_token': user['csrf_token']}

    @app.post('/api/auth/logout')
    def logout(response: Response, user=Depends(write_user)):
        db.execute('DELETE FROM sessions WHERE token_hash=?', (user['token_hash'],))
        response.delete_cookie(COOKIE, path='/')
        return {'ok': True}

    @app.post('/api/auth/change-password')
    def change_password(body: PasswordChange, response: Response, user=Depends(write_user)):
        if body.current_password == body.new_password:
            raise HTTPException(400,'新密码不能与当前密码相同')
        encoded = hash_password(body.new_password)
        token, csrf = secrets.token_urlsafe(48), secrets.token_urlsafe(32)
        with db.transaction() as c:
            row = c.execute('SELECT password_hash,is_active FROM users WHERE id=?',(user['id'],)).fetchone()
            valid_session = c.execute('SELECT 1 FROM sessions WHERE token_hash=? AND expires_at>?',(user['token_hash'],time.time())).fetchone()
            if not row or not row['is_active'] or not valid_session:
                raise HTTPException(401,'登录已失效，请重新登录')
            if not check_password(body.current_password,row['password_hash']):
                raise HTTPException(400,'当前密码不正确')
            c.execute('UPDATE users SET password_hash=?,must_change_password=0 WHERE id=?',(encoded,user['id']))
            c.execute('DELETE FROM sessions WHERE user_id=?',(user['id'],))
            c.execute('INSERT INTO sessions VALUES(?,?,?,?)',(token_hash(token),user['id'],csrf,time.time()+settings.session_seconds))
        response.set_cookie(COOKIE,token,httponly=True,secure=settings.secure_cookie,samesite='strict',max_age=settings.session_seconds,path='/')
        updated = db.one('SELECT * FROM users WHERE id=?',(user['id'],))
        return {'user':public_user(updated),'csrf_token':csrf}

    @app.get('/api/status')
    async def status(user=Depends(current)):
        engine_online = await asyncio.to_thread(app.state.engine.online)
        worker_meta = db.one("SELECT value FROM meta WHERE key='worker_status'")
        worker_status = worker_meta['value'] if worker_meta else None
        queue_length = db.one("SELECT count(*) AS n FROM jobs WHERE status='queued'")['n']
        durations = [row['elapsed_seconds'] for row in db.all(
            "SELECT elapsed_seconds FROM jobs WHERE status='succeeded' AND elapsed_seconds IS NOT NULL "
            "ORDER BY finished_at DESC LIMIT 20")]
        # 样本不足时只展示排队位置，不承诺完成时间。
        estimate = round(sum(durations) / len(durations) * queue_length) if len(durations) >= 5 else None
        return {'engine_online': engine_online,
                'queue_length': queue_length,
                'estimated_wait_seconds': estimate,
                'running': bool(db.one("SELECT id FROM jobs WHERE status='running'")),
                'model': model_catalog.current()['display_name'], 'max_concurrency': 1,
                'worker_online': bool(app.state.worker_thread and app.state.worker_thread.is_alive()
                                       and not (worker_status and worker_status.startswith(('engine_error', 'fatal')))),
                'worker_status': worker_status}

    @app.get('/api/jobs')
    def jobs(page: Annotated[int, Query(ge=1)] = 1, page_size: Annotated[int, Query(ge=1, le=50)] = 12,
             status: Literal['queued','running','succeeded','failed','cancelled'] | None = None, user=Depends(current)):
        where, params = 'owner_id=?', [user['id']]
        if status:
            where += ' AND status=?'
            params.append(status)
        total = db.one('SELECT count(*) AS n FROM jobs WHERE ' + where, params)['n']
        rows = db.all('SELECT * FROM jobs WHERE ' + where + ' ORDER BY created_at DESC,rowid DESC LIMIT ? OFFSET ?', params + [page_size, (page-1)*page_size])
        return {'items': [public_job(j) for j in rows], 'total': total, 'page': page, 'page_size': page_size}

    @app.get('/api/model')
    def model_info(user=Depends(current)):
        return model_catalog.public()

    @app.get('/api/templates')
    def templates(user=Depends(current)):
        items = template_catalog.public()
        for item in items:
            item['steps'] = model_catalog.normalize_steps(item['steps'])
        return {'items': items}

    def duplicate_job(owner_id, request_key, response):
        if not request_key:
            return None
        row = db.one('SELECT * FROM jobs WHERE owner_id=? AND request_id=?', (owner_id, request_key))
        if row:
            response.status_code = 200  # 重复提交返回已存在的业务任务，不重复创建
        return row

    @app.post('/api/jobs', status_code=201)
    def new_job(body: JobInput, request: Request, response: Response, user=Depends(write_user)):
        request_key = (request.headers.get('Idempotency-Key') or body.request_id or '').strip()
        if request_key and not re.fullmatch(r'[A-Za-z0-9._-]{8,64}', request_key):
            raise HTTPException(422, '请求标识格式无效')
        existing = duplicate_job(user['id'], request_key, response)
        if existing:
            return public_job(existing)
        template = template_catalog.get(body.template_id) if body.template_id else None
        if body.template_id and template is None:
            raise HTTPException(422, '配图模板不存在或已下线')
        prompt = body.prompt or (template['prompt'] if template else '')
        if not prompt.strip():
            raise HTTPException(422, '提示词不能为空')
        negative = body.negative_prompt or (template['negative_prompt'] if template else '')
        steps = body.steps if body.steps is not None else (template['steps'] if template else None)
        steps = model_catalog.normalize_steps(steps)
        aspect = body.aspect_ratio or (template['aspect_ratio'] if template else '1:1')
        width, height = ASPECT_SIZES[aspect]
        try:
            meta = workflow_contract.metadata(settings.root)
        except workflow_contract.WorkflowContractError as exc:
            log.error('Workflow contract unavailable: %s', exc)
            raise HTTPException(503, '工作流配置不可用，请联系管理员') from exc
        snapshot = json.dumps({'prompt': prompt, 'negative_prompt': negative, 'steps': steps,
                               'seed': body.seed, 'aspect_ratio': aspect, 'width': width, 'height': height,
                               'template_id': body.template_id,
                               'template_version': template['version'] if template else None, **meta},
                              ensure_ascii=False, sort_keys=True)
        jid = secrets.token_hex(16)
        try:
            with db.transaction() as c:
                if c.execute("SELECT 1 FROM jobs WHERE owner_id=? AND status IN ('queued','running')", (user['id'],)).fetchone():
                    raise HTTPException(409, '你已有排队或生成中的任务，请等待完成')
                if c.execute("SELECT count(*) FROM jobs WHERE status='queued'").fetchone()[0] >= 20:
                    raise HTTPException(429, '等待队列已满，请稍后再试')
                c.execute('INSERT INTO jobs(id,owner_id,prompt,negative_prompt,steps,seed,status,created_at,width,height,'
                          'request_id,template_id,template_version,workflow_version,workflow_fingerprint,model_id,'
                          'params_json,submission_state,attempt) '
                          'VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)',
                          (jid, user['id'], prompt, negative, steps, body.seed, 'queued', now(), width, height,
                           request_key or None, body.template_id, template['version'] if template else None,
                           meta['workflow_version'], meta['workflow_fingerprint'], meta['model_id'],
                           snapshot, 'pending', 1))
        except sqlite3.IntegrityError:
            # 并发重复请求由唯一索引兜底。
            replay = duplicate_job(user['id'], request_key, response)
            if replay:
                return public_job(replay)
            raise HTTPException(409, '任务创建冲突，请重试')
        return public_job(owned(jid,user))

    @app.get('/api/jobs/{jid}')
    def job(jid: str, user=Depends(current)):
        return public_job(owned(jid,user))

    @app.post('/api/jobs/{jid}/cancel')
    def cancel(jid: str, user=Depends(write_user)):
        current_job = owned(jid,user)
        if current_job['status'] == 'queued':
            db.execute("UPDATE jobs SET status='cancelled',finished_at=?,error_code='cancelled',cancel_state='confirmed' "
                       "WHERE id=? AND status='queued'", (now(),jid))
        elif current_job['status'] == 'running':
            # 运行中取消只能表达意图；worker 在引擎确认移除任务后才置为 cancelled。
            if not current_job['cancel_requested']:
                db.execute("UPDATE jobs SET cancel_requested=1,cancel_state='requested' WHERE id=? AND status='running'",
                           (jid,))
        else:
            raise HTTPException(409, '当前任务状态不支持取消')
        return public_job(owned(jid,user))

    @app.post('/api/jobs/{jid}/feedback')
    def feedback(jid: str, body: FeedbackInput, user=Depends(write_user)):
        current_job = owned(jid,user)
        if current_job['status'] != 'succeeded':
            raise HTTPException(409, '只有已完成的成功作品可以反馈')
        db.execute('UPDATE jobs SET rating=?,feedback_category=?,feedback_note=?,feedback_at=? WHERE id=? AND owner_id=?',
                   (body.rating, body.category, body.note.strip(), now(), jid, user['id']))
        return public_job(owned(jid,user))

    def image_path(job):
        if job['status'] != 'succeeded' or not job['image_path']:
            raise HTTPException(404, '图片不存在')
        path = Path(job['image_path'])
        if not path.is_absolute():
            path = settings.data_dir / path
        path = path.resolve()
        if not path.is_relative_to((settings.data_dir / 'images').resolve()) or not path.is_file():
            raise HTTPException(404, '图片不存在')
        return path

    @app.get('/api/jobs/{jid}/image')
    def image(jid: str, download: bool=False, user=Depends(current)):
        path = image_path(owned(jid,user))
        return FileResponse(path, media_type='image/png', filename=f'moss-{jid}.png' if download else None)

    @app.delete('/api/jobs/{jid}')
    def delete(jid: str, user=Depends(write_user)):
        j = owned(jid,user)
        if j['status'] in ('queued','running'):
            raise HTTPException(409, '请先取消排队任务；运行中任务无法删除')
        if j['image_path']:
            try:
                image_path(j).unlink()
            except HTTPException:
                pass
            except OSError:
                raise HTTPException(409, '图片暂时无法删除，请稍后重试')
        db.execute('DELETE FROM jobs WHERE id=? AND owner_id=?', (jid,user['id']))
        return {'ok':True}

    def public_admin_user(u):
        return {**public_user(u), 'is_active':bool(u['is_active']), 'created_at':u['created_at']}

    @app.get('/api/admin/users')
    def users(user=Depends(admin)):
        return {'items':[public_admin_user(u) for u in db.all('SELECT * FROM users ORDER BY created_at')]}

    @app.post('/api/admin/users',status_code=201)
    def new_user(body: UserInput, user=Depends(write_admin)):
        try:
            uid = create_user(db,body.username,body.password)
        except ValueError as exc:
            raise HTTPException(422,str(exc))
        except sqlite3.IntegrityError:
            raise HTTPException(409,'账号已存在')
        return public_admin_user(db.one('SELECT * FROM users WHERE id=?',(uid,)))

    @app.patch('/api/admin/users/{uid}')
    def update_user(uid: str, body: UserUpdate, user=Depends(write_admin)):
        if not db.one('SELECT id FROM users WHERE id=?',(uid,)):
            raise HTTPException(404,'用户不存在')
        if uid == user['id'] and body.is_active is False:
            raise HTTPException(409,'不能停用当前管理员账号')
        encoded = hash_password(body.password) if body.password else None
        with db.transaction() as c:
            if body.is_active is not None:
                c.execute('UPDATE users SET is_active=? WHERE id=?',(int(body.is_active),uid))
                if body.is_active is False:
                    c.execute("UPDATE jobs SET status='cancelled',finished_at=? WHERE owner_id=? AND status='queued'",(now(),uid))
            if encoded:
                c.execute('UPDATE users SET password_hash=? WHERE id=?',(encoded,uid))
            if encoded or body.is_active is False:
                c.execute('DELETE FROM sessions WHERE user_id=?',(uid,))
        return public_admin_user(db.one('SELECT * FROM users WHERE id=?',(uid,)))

    @app.post('/api/admin/jobs/{jid}/reconcile')
    def reconcile_job(jid: str, user=Depends(write_admin)):
        """提交结果不明或长期 running 的人工核对入口：以引擎队列/历史为准收敛。"""
        target = db.one('SELECT * FROM jobs WHERE id=?', (jid,))
        if not target:
            raise HTTPException(404, '任务不存在')
        if target['status'] != 'running':
            raise HTTPException(409, '只有运行中的任务需要核对')
        if not target['prompt_id']:
            db.execute("UPDATE jobs SET status='failed',finished_at=?,error=?,error_code='not_submitted' "
                       "WHERE id=? AND status='running'", (now(), '任务未提交到推理服务，已结束。', jid))
            return {'state': 'failed', 'detail': '任务未提交，已标记失败，可重新提交。'}
        try:
            state = app.state.engine.recover(target['prompt_id'])
        except Exception as exc:
            log.warning('Reconcile probe failed for %s: %s', jid, exc)
            raise HTTPException(503, '暂时无法连接推理服务核对，请稍后重试')
        if state['state'] == 'completed':
            try:
                result = app.state.engine.save_result(target, state['history'], 0)
            except EngineError as exc:
                db.execute("UPDATE jobs SET status='failed',finished_at=?,error=?,error_code=? WHERE id=? AND status='running'",
                           (now(), str(exc), exc.code, jid))
                return {'state': 'failed', 'detail': str(exc)}
            finish(db, jid, result)
            return {'state': 'succeeded'}
        if state['state'] == 'running':
            return {'state': 'running', 'detail': '推理服务仍在执行该任务；请恢复 worker 后自动收敛。'}
        db.execute("UPDATE jobs SET status='failed',finished_at=?,error=?,error_code='engine_lost' "
                   "WHERE id=? AND status='running'", (now(), '推理服务已无该任务记录，请重新提交。', jid))
        return {'state': 'failed', 'detail': '推理服务已无该任务记录。'}

    def _parse_time(value):
        try:
            return datetime.fromisoformat(value) if value else None
        except (TypeError, ValueError):
            return None

    @app.get('/api/admin/metrics')
    def metrics(user=Depends(admin)):
        rows = db.all('SELECT status,created_at,started_at,elapsed_seconds,error_code,rating,feedback_category '
                      'FROM jobs ORDER BY created_at DESC LIMIT 500')
        counts = Counter(row['status'] for row in rows)
        terminal = counts['succeeded'] + counts['failed'] + counts['cancelled']
        waits = [(_parse_time(row['started_at']) - _parse_time(row['created_at'])).total_seconds()
                 for row in rows if row['started_at'] and row['created_at']]
        durations = [row['elapsed_seconds'] for row in rows
                     if row['status'] == 'succeeded' and row['elapsed_seconds'] is not None]
        ratings = [row['rating'] for row in rows if row['rating']]
        return {'sample_size': len(rows), 'status_counts': dict(counts),
                'queue_length': counts['queued'], 'running': counts['running'],
                'success_rate': round(counts['succeeded'] / terminal, 4) if terminal else None,
                'avg_wait_seconds': round(sum(waits) / len(waits), 1) if waits else None,
                'avg_duration_seconds': round(sum(durations) / len(durations), 1) if durations else None,
                'error_codes': dict(Counter(row['error_code'] for row in rows
                                            if row['status'] == 'failed' and row['error_code'])),
                'feedback_count': len(ratings),
                'avg_rating': round(sum(ratings) / len(ratings), 2) if ratings else None,
                'feedback_categories': dict(Counter(row['feedback_category'] for row in rows
                                                    if row['feedback_category'] and row['feedback_category'] != 'none'))}

    def _artifact_file(job):
        if not job['image_path']:
            return None
        path = Path(job['image_path'])
        path = path if path.is_absolute() else settings.data_dir / path
        path = path.resolve()
        return path if path.is_file() else None

    @app.get('/api/admin/artifacts')
    def artifacts(user=Depends(admin)):
        images = (settings.data_dir / 'images')
        images.mkdir(parents=True, exist_ok=True)
        succeeded = db.all("SELECT id,image_path FROM jobs WHERE status='succeeded'")
        missing = [row['id'] for row in succeeded if not _artifact_file(row)]
        referenced = {Path(row['image_path']).name for row in
                      db.all("SELECT image_path FROM jobs WHERE image_path IS NOT NULL")}
        orphans = sorted(path.name for path in images.glob('*.png') if path.name not in referenced)
        return {'missing': missing[:100], 'missing_count': len(missing),
                'orphans': orphans[:100], 'orphan_count': len(orphans)}

    @app.post('/api/admin/artifacts/repair')
    def repair_artifacts(user=Depends(write_admin)):
        images = (settings.data_dir / 'images')
        images.mkdir(parents=True, exist_ok=True)
        succeeded = db.all("SELECT id,image_path FROM jobs WHERE status='succeeded'")
        missing = [row['id'] for row in succeeded if not _artifact_file(row)]
        for jid in missing:
            db.execute("UPDATE jobs SET status='failed',error=?,error_code='artifact_missing',finished_at=? "
                       "WHERE id=? AND status='succeeded'",
                       ('作品文件缺失，无法交付，请重新生成。', now(), jid))
        referenced = {Path(row['image_path']).name for row in
                      db.all("SELECT image_path FROM jobs WHERE image_path IS NOT NULL")}
        removed = 0
        for path in images.glob('*.png'):
            if path.name not in referenced and path.is_file():
                try:
                    path.unlink()
                    removed += 1
                except OSError:
                    log.warning('Could not remove orphan image %s', path.name)
        return {'missing_marked_failed': len(missing), 'orphans_removed': removed}

    return app
