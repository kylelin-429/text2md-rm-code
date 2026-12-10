#!/usr/bin/env python3
"""Loopback-only Arena server with per-name, revision-checked JSON persistence."""
import argparse
import hashlib
import json
import os
import tempfile
import threading
import unicodedata
from datetime import datetime, timezone
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit


class Conflict(Exception):
    pass


def normalize_name(value):
    if not isinstance(value, str):
        raise ValueError('名称必须是字符串')
    name = unicodedata.normalize('NFKC', value).strip()
    if not name or len(name) > 80 or any(ord(c) < 32 or ord(c) == 127 for c in name):
        raise ValueError('请使用 1–80 个字符的名称，不包含控制字符')
    return name


class Store:
    def __init__(self, root, data_dir=None):
        self.root = Path(root).resolve()
        self.directory = Path(data_dir).resolve() if data_dir else self.root / '.sessions'
        self.dataset = json.loads((self.root / 'cases.json').read_text())
        self.case_ids = {c['id'] for c in self.dataset['cases']}
        self.lock = threading.Lock()

    def path(self, name):
        # No user-provided path segments; names also remain in each JSON's state.
        token = hashlib.sha256((self.dataset['fingerprint'] + '\0' + name).encode()).hexdigest()
        return self.directory / (token + '.json')

    def validate(self, name, data):
        if not isinstance(data, dict) or data.get('task') != self.dataset['task'] or data.get('fingerprint') != self.dataset['fingerprint']:
            raise ValueError('数据集不匹配')
        if data.get('reviewer') != name or data.get('current') not in self.case_ids:
            raise ValueError('名称或当前 case 无效')
        if data.get('language') not in ('original', 'zh') or type(data.get('autoNext')) is not bool:
            raise ValueError('会话设置无效')
        votes = data.get('votes')
        if not isinstance(votes, dict) or len(votes) > len(self.case_ids):
            raise ValueError('标注记录无效')
        cleaned = {}
        for case_id, v in votes.items():
            if case_id not in self.case_ids or not isinstance(v, dict) or v.get('choice') not in (None, 'left', 'tie', 'right'):
                raise ValueError('未知 case 或无效选择')
            note = v.get('note', '')
            updated = v.get('updated_at', '')
            if not isinstance(note, str) or len(note) > 4000 or not isinstance(updated, str) or len(updated) > 80 or type(v.get('flag', False)) is not bool:
                raise ValueError('备注或标记无效')
            cleaned[case_id] = {'note': note, 'flag': v.get('flag', False), 'updated_at': updated}
            if v.get('choice'):
                cleaned[case_id]['choice'] = v['choice']
        return {k: data[k] for k in ('task', 'fingerprint', 'reviewer', 'current', 'autoNext', 'language')} | {'version': 2, 'votes': cleaned}

    def read_unlocked(self, name):
        path = self.path(name)
        if not path.exists():
            return {'revision': 0, 'state': None, 'storage_file': str(path)}
        record = json.loads(path.read_text())
        # Corrupt data must produce an error, never silently become an empty session.
        self.validate(name, record['state'])
        return record | {'storage_file': str(path)}

    def read(self, name):
        with self.lock:
            return self.read_unlocked(name)

    def write(self, name, revision, state):
        if type(revision) is not int or revision < 0:
            raise ValueError('保存版本无效')
        state = self.validate(name, state)
        with self.lock:
            previous = self.read_unlocked(name)
            if previous['revision'] != revision:
                raise Conflict('同名会话已有更新，请先备份当前记录再重新加载')
            record = {'revision': revision + 1, 'updated_at': datetime.now(timezone.utc).isoformat(), 'state': state}
            self.directory.mkdir(parents=True, exist_ok=True, mode=0o700)
            path = self.path(name)
            fd, temporary = tempfile.mkstemp(prefix='.writing-', dir=self.directory)
            try:
                with os.fdopen(fd, 'w', encoding='utf-8') as f:
                    json.dump(record, f, ensure_ascii=False, indent=2)
                    f.flush()
                    os.fsync(f.fileno())
                os.replace(temporary, path)
                dir_fd = os.open(self.directory, os.O_RDONLY)
                try:
                    os.fsync(dir_fd)
                finally:
                    os.close(dir_fd)
            finally:
                if os.path.exists(temporary):
                    os.unlink(temporary)
            return {'revision': record['revision'], 'updated_at': record['updated_at'], 'storage_file': str(path)}


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, request, client_address, server):
        super().__init__(request, client_address, server, directory=str(server.store.root))

    def end_headers(self):
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Content-Type-Options', 'nosniff')
        super().end_headers()

    def trusted(self):
        allowed = {f'127.0.0.1:{self.server.server_port}', f'localhost:{self.server.server_port}'}
        host = self.headers.get('Host', '')
        origin = self.headers.get('Origin')
        return host in allowed and (not origin or origin == 'http://' + host)

    def respond(self, status, value):
        raw = json.dumps(value, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Content-Length', str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def session_name(self):
        names = parse_qs(urlsplit(self.path).query).get('name', [])
        if len(names) != 1:
            raise ValueError('请指定一个名称')
        return normalize_name(names[0])

    def do_GET(self):
        if not self.trusted():
            return self.respond(403, {'error': '仅允许本机同源访问'})
        path = unquote(urlsplit(self.path).path)
        try:
            if path == '/api/session':
                return self.respond(200, self.server.store.read(self.session_name()))
            if path == '/api/health':
                return self.respond(200, {'ok': True, 'persistence': 'named-json-v1'})
            if path == '/favicon.ico':
                self.send_response(204)
                self.end_headers()
                return
            # Never serve session files, source code, or directory listings.
            allowed = path in ('/', '/index.html', '/cases.json', '/README.txt', '/verification.json')
            allowed = allowed or (path.startswith('/images/') and path.endswith('.webp') and len(path.split('/')) == 3)
            if not allowed:
                return self.respond(404, {'error': '文件不存在'})
            return super().do_GET()
        except ValueError as e:
            return self.respond(400, {'error': str(e)})
        except (OSError, KeyError, TypeError):
            return self.respond(500, {'error': '读取本地记录失败，原文件未改动'})

    def do_HEAD(self):
        # Avoid SimpleHTTPRequestHandler bypassing the GET allowlist.
        return self.respond(405, {'error': '请使用 GET'})

    def do_PUT(self):
        if not self.trusted():
            return self.respond(403, {'error': '仅允许本机同源访问'})
        if urlsplit(self.path).path != '/api/session':
            return self.respond(404, {'error': '接口不存在'})
        if self.headers.get('Content-Type', '').split(';')[0] != 'application/json':
            return self.respond(415, {'error': '需要 JSON'})
        try:
            length = int(self.headers.get('Content-Length', '0'))
            if not 0 < length <= 8_000_000:
                return self.respond(413, {'error': '请求大小无效'})
            data = json.loads(self.rfile.read(length))
            result = self.server.store.write(self.session_name(), data['revision'], data['state'])
            return self.respond(200, result)
        except Conflict as e:
            return self.respond(409, {'error': str(e)})
        except (ValueError, KeyError, TypeError) as e:
            return self.respond(400, {'error': '保存数据无效：' + str(e)})
        except OSError:
            return self.respond(500, {'error': '磁盘写入失败，请导出备份后重试'})

    def log_message(self, fmt, *args):
        # Do not log prompts, notes or names embedded in URLs.
        pass


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', type=int, default=51842)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument('--data-dir', type=Path)
    args = parser.parse_args()
    server = ThreadingHTTPServer(('127.0.0.1', args.port), Handler)
    server.store = Store(args.root, args.data_dir)
    print(f'Arena: http://127.0.0.1:{server.server_port}/', flush=True)
    print(f'Sessions: {server.store.directory}', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == '__main__':
    main()
