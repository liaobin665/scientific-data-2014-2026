# -*- coding: utf-8 -*-
"""基于 curl.exe 的稳健 HTTP 抓取（本机 Anaconda 的 requests/urllib 代理异常，用 curl 最稳）。"""
import subprocess
import time
import random

UA = ('Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 '
      '(KHTML, like Gecko) Chrome/120.0 Safari/537.36')


def curl_get(url, timeout=60, retries=2, headers=None, retry_sleep=2.0):
    """返回 (http_code, body_bytes)。失败时 http_code 为 '000' 或非 200。"""
    cmd = ['curl.exe', '-s', '-L', '--compressed', '-A', UA,
           '--max-time', str(timeout),
           '-w', '\n__HTTP__%{http_code}']
    if headers:
        for k, v in headers.items():
            cmd += ['-H', '%s: %s' % (k, v)]
    cmd.append(url)
    last = ('000', b'')
    for attempt in range(retries + 1):
        try:
            p = subprocess.run(cmd, capture_output=True)
            raw = p.stdout
            marker = raw.rfind(b'\n__HTTP__')
            if marker > 0:
                code = raw[marker + 9:marker + 12].decode('ascii', 'ignore')
                body = raw[:marker]
            else:
                code, body = '000', b''
            last = (code, body)
            if code == '200' and len(body) > 500:
                return code, body
        except Exception:
            pass
        if attempt < retries:
            time.sleep(retry_sleep * (attempt + 1) + random.random())
    return last


def curl_get_text(url, timeout=60, retries=2, headers=None):
    code, body = curl_get(url, timeout=timeout, retries=retries, headers=headers)
    return code, body.decode('utf-8', errors='ignore')
