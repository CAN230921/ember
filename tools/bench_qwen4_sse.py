"""Qwen4 stream latency and simultaneous-request benchmark for an existing private server.

Use on an idle, authorized endpoint. No service management, checkpoints,
personal prompts or generated text are included in the measurements.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import http.client
import json
from pathlib import Path
import threading
import time
from urllib.parse import urlsplit


PROMPTS = [
 '请用中文详细介绍海洋环流及其形成原因、对不同大陆气候的影响，写一篇两千字的科普文章。',
 '请用 Python 编写一个完整的图书借阅管理系统，使用 SQLite，包含建表、借阅、归还、搜索和单元测试。',
 '详细解释城市公共交通的规划与运营，写一篇两千字的文章，比较地铁、公交、轻轨的适用条件和运营成本。',
 '请严格按顺序从1数到500，只输出阿拉伯数字，每个数字之间仅用英文逗号分隔，不要空格。',
 'Write a Python function that parses an application log, aggregates counts by day and status, and reports the five most common errors. Include tests and explain complexity.',
 '帮我规划一场城市科普活动，列出时间安排、材料清单、预算和下雨时的备选方案。请写一千字。',
 '以下是旅行笔记：'+'沿着小河走过石桥，旁边是古镇和茶园。'*220+'用中文写一篇三百字的游记，描述自然与建筑的关系。']
PROMPTS.extend([
    '写一个可运行的 Rust 程序，用标准库读取 CSV 风格的整数表格，逐列求平均并报告错误行号。展示完整代码、输入输出示例和测试。',
    'Explain the tradeoffs between a B-tree and an LSM tree to a database engineer. Include examples of read and write workloads and discuss compaction.',
    '把一个科学展览拆成十个展区。仅输出 JSON 数组，每项包含 id、中文标题、展品、适合年龄、志愿者人数，不要代码块。',
    '写一段推理小说，主角在雨夜的火车站发现两张印着相同座号的车票，要求有对话和一次反转，至少800字。',
    '请解决下面的数学题，并用两种思路详细推导。四个不同的正整数之和是42，它们的乘积最大可以是多少？',
    '用 TypeScript 实现一个支持并发限制、重试和取消的任务队列。必须提供类型、详细注释和可运行的测试。',
    '以下是项目日报，请按日期和阶段梳理交付风险与计划。\n'+''.join(f'第{i:03}天，{("界面","电源","数据","装配")[i%4]}小组完成了{1+i%7}项自测，发现{i%5}个问题，本周待处理数量为{i%18}。\n' for i in range(500))+'请根据日报写一份不少于800字的中文评估。'
])


def stream_stats(response, start, *, clock=time.perf_counter):
    first = last = usage = None
    done = False
    digest = hashlib.sha256()
    frames = chars = 0
    for line in response:
        if not line.startswith(b'data:'):
            continue
        data = line[5:].strip()
        if data == b'[DONE]':
            done = True
            break
        chunk = json.loads(data)
        if chunk.get('usage'):
            usage = chunk['usage']
        if not chunk.get('choices'):
            continue
        text = chunk['choices'][0].get('delta', {}).get('content')
        if text:
            last = clock()
            if first is None:
                first = last
            digest.update(text.encode())
            frames += 1
            chars += len(text)
    end = clock()
    if not done or first is None or not usage or usage.get('completion_tokens', 0) < 1:
        raise RuntimeError('Expected a completed stream, visible content and token usage')
    count = usage['completion_tokens']
    decode = last - first
    details = usage.get('prompt_tokens_details') or {}
    return dict(prompt=usage['prompt_tokens'], n=count, cache=details.get('cached_tokens'),
                frames=frames, chars=chars, hash=digest.hexdigest(),
                ttft=first-start, total=end-start, decode=decode,
                tok_s=(count-1)/decode if frames > 1 and decode > 0 else None,
                end_to_end=count/(end-start))


def schedule():
    for rep in range(3):
        ids = list(range(6))
        if rep < 2:
            ids.extend(range(7,13))
        if rep % 2:
            ids.reverse()
        for index in ids:
            yield index, rep
    for index in (6,13):
        for rep in (0,1):
            yield index, rep


def burst(sample, indices, rep):
    gate = threading.Barrier(len(indices)+1, timeout=30)

    def worker(index):
        gate.wait()
        return sample(index, rep, 96)

    with ThreadPoolExecutor(len(indices)) as pool:
        jobs = [pool.submit(worker, i) for i in indices]
        start = time.perf_counter()
        gate.wait()
        results = [job.result() for job in jobs]
        elapsed = time.perf_counter()-start
    return dict(slots=len(indices), rep=rep, seconds=elapsed,
                throughput=sum(r['n'] for r in results)/elapsed, rows=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-url', required=True, help='Existing server root or /v1 URL')
    parser.add_argument('--model', default='qwen4-35b-a3b-heretic')
    parser.add_argument('--key-file', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--mode', choices=['all','single','batch'], default='all')
    args = parser.parse_args()
    url = urlsplit(args.base_url)
    if (url.scheme not in ('http','https') or not url.hostname or url.username is not None
            or url.query or url.fragment or url.path.rstrip('/') not in ('','/v1')):
        parser.error('Expected a server root or /v1 URL without credentials or query')
    connection = http.client.HTTPSConnection if url.scheme == 'https' else http.client.HTTPConnection
    key = args.key_file.read_text().strip()
    if not key or '\n' in key or '\r' in key:
        parser.error('Expected a single-line API key file')

    def sample(index, rep, n):
        body = dict(model=args.model, messages=[dict(role='user', content=PROMPTS[index])],
                    temperature=0, max_tokens=n, stream=True,
                    stream_options=dict(include_usage=True), chat_template_kwargs=dict(enable_thinking=False))
        conn = connection(url.hostname, url.port, timeout=240)
        try:
            start = time.perf_counter()
            conn.request('POST','/v1/chat/completions',json.dumps(body).encode(),
                         {'Authorization':'Bearer '+key, 'Content-Type':'application/json'})
            with conn.getresponse() as response:
                if response.status != 200:
                    raise RuntimeError(f'Case {index} HTTP {response.status}')
                return dict(case=index, rep=rep, **stream_stats(response, start))
        finally:
            conn.close()

    with args.output.open('x', encoding='utf-8') as log:
        def record(kind, row):
            print(json.dumps(dict(kind=kind, **row)), file=log, flush=True)

        if args.mode != 'batch':
            for index, rep in schedule():
                record('single', sample(index,rep,128))
        if args.mode != 'single':
            for rep in range(3):
                for indices in ((0,2),(7,8,9,10)):
                    record('batch', burst(sample,indices,rep))


if __name__ == '__main__':
    main()
