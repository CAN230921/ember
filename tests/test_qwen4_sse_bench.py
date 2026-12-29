"""Benchmark counters are based on reported tokens, not the number of SSE frames."""
from collections import Counter
import hashlib
import io
from pathlib import Path
import runpy

import pytest


bench = runpy.run_path(str(Path(__file__).parents[1]/'tools'/'bench_qwen4_sse.py'))


def test_schedule_preserves_original_and_held_out_cases():
    calls = list(bench['schedule']())
    assert len(calls) == len(set(calls)) == 34
    assert Counter(i for i,_ in calls) == {i:3 if i<6 else 2 for i in range(14)}
    assert calls[-4:] == [(6,0),(6,1),(13,0),(13,1)]


def test_visible_deltas_and_usage_are_separate():
    events = [
        '{"choices":[{"delta":{"role":"assistant"}}]}',
        '{"choices":[{"delta":{"content":"测试"}}]}',
        '{"choices":[{"delta":{"content":"OK"}}]}',
        '{"usage":{"prompt_tokens":2140,"completion_tokens":7,"prompt_tokens_details":{"cached_tokens":2048}}}',
        '[DONE]',
    ]
    stream = io.BytesIO(''.join('data: '+event+'\n\n' for event in events).encode())
    row = bench['stream_stats'](stream, 1, clock=iter([2,5,6]).__next__)
    assert row['frames'] == 2 and row['n'] == 7 and row['tok_s'] == 2
    assert row['ttft'] == 1 and row['decode'] == 3 and row['total'] == 5
    assert row['cache'] == 2048 and row['end_to_end'] == 7/5
    assert row['hash'] == hashlib.sha256('测试OK'.encode()).hexdigest()
    assert '测试' not in str(row)


def test_missing_usage_or_completion_is_an_error():
    for text in (b'', b'data: [DONE]\n', b'data: {"choices":[{"delta":{"content":"OK"}}]}\n'):
        with pytest.raises(RuntimeError):
            bench['stream_stats'](io.BytesIO(text), 0)


def test_burst_wall_time_denominator():
    def run(i,rep,n):
        return dict(case=i,n=n)
    result = bench['burst'](run,[2,7,10,11],0)
    assert result['throughput'] == 384/result['seconds']
    assert [row['case'] for row in result['rows']] == [2,7,10,11]
