# -*- coding: utf-8 -*-
"""公共路径、IO 与日志工具。"""
import os
import json
import gzip
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, 'data')
RAW_DIR = os.path.join(DATA_DIR, 'raw')
SEARCH_DIR = os.path.join(RAW_DIR, 'search')
PROC_DIR = os.path.join(DATA_DIR, 'processed')
ART_JSON_DIR = os.path.join(PROC_DIR, 'articles_json')
OUT_DIR = os.path.join(ROOT, 'outputs')

for _d in (DATA_DIR, RAW_DIR, SEARCH_DIR, PROC_DIR, ART_JSON_DIR, OUT_DIR):
    os.makedirs(_d, exist_ok=True)


def write_json(path, obj):
    tmp = path + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(obj, f, ensure_ascii=False)
    os.replace(tmp, path)


def read_json(path, default=None):
    if not os.path.exists(path):
        return default
    with open(path, encoding='utf-8') as f:
        return json.load(f)


def write_jsonl(path, rows):
    with open(path, 'w', encoding='utf-8') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')


def read_jsonl(path):
    rows = []
    if not os.path.exists(path):
        return rows
    with open(path, encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def save_gz(path, data: bytes):
    tmp = path + '.tmp'
    with gzip.open(tmp, 'wb') as f:
        f.write(data)
    os.replace(tmp, path)


def load_gz(path):
    if not os.path.exists(path):
        return None
    with gzip.open(path, 'rb') as f:
        return f.read()


def log(msg):
    print('[%s] %s' % (time.strftime('%H:%M:%S'), msg), flush=True)
