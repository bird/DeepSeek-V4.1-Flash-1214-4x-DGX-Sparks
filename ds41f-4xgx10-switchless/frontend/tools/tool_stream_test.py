#!/usr/bin/env python3
"""Run with: python3 tools/tool_stream_test.py PATH_TO_DSFRONT PATH_TO_TOKENIZER_JSON.

A loopback rank fixture holds back the end of a tool invocation until the real
HTTP client sees arguments. No GPU, external server or tool execution needed.
"""
import http.client
import json
import os
from pathlib import Path
import socket
import struct
import subprocess
import sys
import tempfile
import time


MODEL = 'deepseek-v4.1-flash'
BEGIN = 'plan</think>ready\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name="write">\n'
PARAM = '<｜DSML｜ parameter name="body" string="true">'
CLOSE = '</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>'


def frame(tag, data):
    return struct.pack('<IHH', len(data), tag, 0) + data


def receive(sock, tag):
    def exact(n):
        data = bytearray()
        while len(data) < n:
            chunk = sock.recv(n - len(data))
            if not chunk:
                raise EOFError('unexpected disconnect')
            data.extend(chunk)
        return data
    size, kind, pad = struct.unpack('<IHH', exact(8))
    assert (kind, pad) == (tag, 0), (kind, pad)
    return exact(size)


def events(response):
    for line in response:
        if line.startswith(b'data:'):
            data = line[5:].strip()
            yield '[DONE]' if data == b'[DONE]' else json.loads(data)


def check(port, rank, ids, *, fail=False, reason=0, disconnect=False, abort=False, rank_error=b''):
    req = dict(model=MODEL, messages=[dict(role='user', content='write')],
               tools=[dict(type='function', function=dict(name='write', parameters=dict(type='object')))],
               stream=True, stream_options=dict(include_usage=True), reasoning_effort='max')
    conn = http.client.HTTPConnection('127.0.0.1', port, timeout=3)
    try:
        conn.request('POST', '/v1/chat/completions', json.dumps(req), {'Content-Type': 'application/json'})
        response = conn.getresponse()
        assert response.status == 200, response.read()
        req_id, *_, prompt, _pred = struct.unpack_from('<4Q2f8I', receive(rank, 2))
        stream = events(response)
        received = []
        for i, part in enumerate(ids):
            rank.sendall(frame(130, struct.pack(f'<QII{len(part)}I', req_id, len(part), 0, *part)))
            if i == len(ids) - 1 and not rank_error:
                break
            # No next batch, close marker or DONE is available to the frontend yet.
            try:
                for event in stream:
                    received.append(event)
                    calls = event['choices'][0]['delta'].get('tool_calls')
                    if calls and (not rank_error or calls[0]['index'] == 1):
                        break
                else:
                    raise AssertionError('premature EOF')
            except TimeoutError as err:
                raise AssertionError(f'no argument progress before close, batch {i}') from err
        if disconnect:
            response.close()
            conn.close()
            assert receive(rank, 3) == struct.pack('<Q', req_id)
            return
        count = sum(map(len, ids))
        done = struct.pack('<Q4I3Q2I', req_id, reason, prompt, 0, count, 0, 0, 0, len(rank_error), 0)
        rank.sendall(frame(131, done + rank_error))
        received.extend(stream)
        if fail:
            assert received[-1] == '[DONE]' and 'error' in received[-2], 'tool failure reported as success'
            if abort:
                # Parser rejects before consuming the final engine frame.
                assert receive(rank, 3) == struct.pack('<Q', req_id)
            choices = [e['choices'][0] for e in received[:-2]]
            assert not any(c['finish_reason'] for c in choices)
            assert ''.join(c['delta'].get('content', '') for c in choices) == 'ready'
            chunks = [tc for c in choices for tc in c['delta'].get('tool_calls', [])]
            if rank_error:
                assert [tc['index'] for tc in chunks] == [0, 1]
                assert json.loads(chunks[0]['function']['arguments']) == {'body': 'first'}
                chunks = chunks[1:]
            prefix = ''.join(tc['function']['arguments'] for tc in chunks)
            assert prefix.startswith('{"body": "') and not prefix.endswith('"}')
            if rank_error:
                expected = dict(message='dsfront discarded the tool call.', type='server_error', param=None, code=500)
                assert received[-2] == {'error': expected}, received[-2]
            return
        assert received[-1] == '[DONE]' and received[-2]['usage']['completion_tokens'] == count
        choices = [e['choices'][0] for e in received[:-2]]
        assert [c['finish_reason'] for c in choices if c['finish_reason']] == ['tool_calls']
        deltas = [c['delta'] for c in choices]
        assert ''.join(d.get('reasoning_content', '') for d in deltas) == 'plan'
        assert ''.join(d.get('content', '') for d in deltas) == 'ready'
        chunks = [tc for d in deltas for tc in d.get('tool_calls', [])]
        assert chunks[0]['id'].startswith('call_') and chunks[0]['type'] == 'function'
        assert chunks[0]['function']['name'] == 'write'
        assert all(tc['index'] == 0 for tc in chunks)
        assert all(set(tc) == {'index', 'function'} and set(tc['function']) == {'arguments'} for tc in chunks[1:])
        return [tc['function']['arguments'] for tc in chunks]
    finally:
        conn.close()


def main(binary, tokenizer):
    if not __debug__:
        raise SystemExit('do not disable assertions')
    with tempfile.TemporaryDirectory() as d, socket.socket(socket.AF_UNIX) as sock:
        path = str(Path(d) / 'rank')
        sock.bind(path)
        sock.listen(1)
        sock.settimeout(10)
        with socket.socket() as s:
            s.bind(('127.0.0.1', 0))
            port = s.getsockname()[1]
        def encode(text):
            src = Path(d) / 'fixture'
            src.write_bytes(text.encode())
            return json.loads(subprocess.check_output([binary, 'tokenize', str(src), '--tokenizer', tokenizer]))
        part = 'α\\"\n\t\r😀</not-a-tag> ' * 32
        ids = [encode(BEGIN + PARAM + part), encode(part), encode(CLOSE) + [1]]
        proc = subprocess.Popen([binary, 'serve', '--listen', f'127.0.0.1:{port}', '--tokenizer', tokenizer,
                                 '--encoding', '1214', '--thinking', '--engine-socket', path, '--no-loop-guard',
                                 '--model-name', MODEL], env={**os.environ, 'TOKIO_WORKER_THREADS': '2'})
        try:
            with sock.accept()[0] as rank:
                rank.settimeout(5)
                assert receive(rank, 1) == struct.pack('<II', 1, 0)
                rank.sendall(frame(129, struct.pack('<6I', 1, 1048576, 129280, 1, 64, 4) + b'test'))
                deadline = time.monotonic() + 5
                while True:
                    probe = http.client.HTTPConnection('127.0.0.1', port, timeout=2)
                    try:
                        probe.request('GET', '/health')
                        if probe.getresponse().status == 200:
                            break
                    except ConnectionRefusedError:
                        pass
                    finally:
                        probe.close()
                    assert time.monotonic() < deadline, 'frontend not ready'
                    time.sleep(0.02)
                chunks = check(port, rank, ids)
                assert len(chunks) >= 3 and all(chunks)
                assert ''.join(chunks) == json.dumps({'body': part * 2}, ensure_ascii=False)
                print('PASS: incremental arguments and exact final bytes')
                check(port, rank, ids[:2] + [[1]], fail=True, reason=1)
                cut = encode(CLOSE.split('\n</｜DSML｜ calls>')[0])
                check(port, rank, ids[:2] + [cut + [1]], fail=True)
                check(port, rank, ids, fail=True, reason=2)
                duplicate = encode('</｜DSML｜ parameter>\n' + PARAM + 'dup' + CLOSE)
                check(port, rank, ids[:2] + [duplicate + [1]], fail=True, abort=True)
                bad_value = encode('</｜DSML｜ parameter>\n<｜DSML｜ parameter name="edits" string="false">[unclosed' + CLOSE)
                check(port, rank, ids[:2] + [bad_value + [1]], fail=True, abort=True)
                check(port, rank, ids[:2] + [ids[1]], disconnect=True)
                print('PASS: truncation, missing block close, cancellation, duplicate and disconnect')
                # Wait for the second call's prefix before failing the rank. EOF text can make
                # a client recover the first complete call as a successful tool request.
                first = BEGIN + PARAM + 'first' + CLOSE.rsplit('\n', 1)[0]
                parallel = encode(first + '\n<｜DSML｜ invoke name="write">\n' + PARAM + part)
                check(port, rank, [parallel], fail=True, reason=4, rank_error=b'Unexpected EOF')
                print('PASS: rank error after parallel tool prefix is terminal and masked')
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
                raise


if __name__ == '__main__':
    main(*sys.argv[1:])
