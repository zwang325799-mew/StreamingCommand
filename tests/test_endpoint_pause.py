"""Check causal audio and command-session invariants for the optional endpoint policies."""

import asyncio
import copy
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from streamingcommand._runtime.acoustic_speech import StreamingSileroVAD
from streamingcommand._runtime.acoustic_vad import AcousticGateConfig, AcousticGateVAD
from streamingcommand._runtime.asr_backend import FakeASR
from streamingcommand._runtime.command_stream import CommandSession
from streamingcommand._runtime.incomplete_turn import incomplete_prefix
from streamingcommand._runtime.streaming import FRAME_BYTES, FRAME_SAMPLES, StreamingSession
from streamingcommand import ASRConfig, CommandConfig, StreamingASR, StreamingConfig


class AlwaysSpeech:
    def is_speech(self, frame, rate):
        return True


def tone(dbfs):
    energy = (2 ** .5) * (10 ** (dbfs / 20)) * 32768
    waveform = energy * np.sin(2 * np.pi * 500 * np.arange(FRAME_SAMPLES) / 16000)
    return np.rint(waveform).astype('<i2').tobytes()


class SileroProbe:
    def __init__(self):
        self.calls = []

    def run(self, _, values):
        self.calls.append((values['input'].copy(), values['state'].copy()))
        return np.array([[.44]]), values['state'] + 1


def test_streaming_silero_preserves_pcm_and_keeps_recurrence_per_session():
    model = SileroProbe()
    one = StreamingSileroVAD(model, .45)
    two = StreamingSileroVAD(model, .45, AlwaysSpeech())
    pcm = np.arange(5 * FRAME_SAMPLES, dtype='<i2').tobytes()
    assert not one.is_speech(pcm[:FRAME_BYTES], 16000)
    assert not one.is_speech(pcm[FRAME_BYTES:2 * FRAME_BYTES], 16000)
    assert not two.is_speech(pcm[:FRAME_BYTES], 16000)
    assert not two.is_speech(pcm[FRAME_BYTES:2 * FRAME_BYTES], 16000)
    one.set_active(True)
    for start in range(2 * FRAME_BYTES, len(pcm), FRAME_BYTES):
        assert one.is_speech(pcm[start:start + FRAME_BYTES], 16000)
    assert [state[0, 0, 0] for _, state in model.calls] == [0, 0, 1, 2]
    payloads = [audio[0] for audio, _ in model.calls]
    for i, payload in enumerate((payloads[0], payloads[2], payloads[3])):
        start = i * 512
        expect = np.frombuffer(pcm, dtype='<i2')[max(0, start - 64): start + 512] / 32768.
        np.testing.assert_array_equal(payload if i else payload[64:], expect)


@pytest.mark.parametrize('drop_before_onset', [False, True])
def test_new_onset_uses_residual_energy_instead_of_previous_voice_peak(drop_before_onset):
    cfg = AcousticGateConfig(relative_drop_db=14, relative_confirm_frames=8)
    for enabled in (False, True):
        gate = AcousticGateVAD(AlwaysSpeech(), replace(cfg, relative_residual_onset=enabled))
        gate.set_active(True)
        for level in [-15] * 18 + [-42] * 9:
            gate.is_speech(tone(level), 16000)
        assert gate.last_frame['relative_background']
        gate.set_active(False)
        for level in [-41] * 5:
            assert not gate.is_speech(tone(level), 16000)
        if drop_before_onset:
            for _ in range(3):
                assert not gate.is_speech(tone(-69), 16000)
        assert gate.is_speech(tone(-37 if drop_before_onset else -26), 16000) == enabled


class EnergyVAD:
    def is_speech(self, pcm, sample_rate):
        return any(pcm)


def frame(session, pcm, count):
    for _ in range(count):
        session._frame(pcm, FRAME_SAMPLES)


@pytest.mark.asyncio
@pytest.mark.parametrize('text,posterior,ready,allowed,hold_ms', [
    ('Give me the', .96, True, True, 750), ('把那个', .75, True, True, 900),
    ('Track the liver', .98, True, True, 0), ('Give me the', .2, True, True, 0),
    ('Give me the', .98, False, True, 0), ('停止', .99, True, True, 0),
    ('Give me the', .98, True, False, 0),
])
async def test_pause_does_not_wait_for_draft_and_keeps_exact_decoder_tail(text, posterior, ready, allowed, hold_ms):
    session = StreamingSession(SimpleNamespace(), None, vad=EnergyVAD(), preview_mode='off',
                               endpoint_lookahead_ms=60, incomplete_pause_hold_ms=hold_ms or 900,
                               pause_hold_allowed=lambda: allowed)
    events = []
    session._emit = events.append
    voice, quiet = tone(-25), bytes(FRAME_BYTES)
    frame(session, voice, 35)
    hint = asyncio.get_running_loop().create_future()
    if ready:
        hint.set_result({'native_language_tag': 'zh' if text[:1] in '把停' else 'en', 'language_probability': .98,
                         'endpoint_draft': {'text': text, 'ctc_posterior': posterior}})
    session._active.update(language_prefetch=hint, language_prefetch_voice_end=35 * FRAME_SAMPLES)
    frame(session, quiet, 15)
    assert bool(session._active) == bool(hold_ms)
    if hold_ms:
        frame(session, quiet, (hold_ms + 19) // 20 - 15)
    job, = session._finals
    assert job.pcm == voice * 35 + quiet * 12
    if hold_ms:
        assert events[-1]['incomplete_pause_hold_ms'] == ((hold_ms + 19) // 20) * 20


@pytest.mark.asyncio
@pytest.mark.parametrize('stop', [False, True])
async def test_paused_segment_resumes_raw_audio_or_releases_on_stop(stop):
    session = StreamingSession(SimpleNamespace(), None, vad=EnergyVAD(), preview_mode='off',
                               endpoint_lookahead_ms=60, incomplete_pause_hold_ms=900)
    session._emit = lambda event: None
    first, second, quiet = tone(-22), tone(-28), bytes(FRAME_BYTES)
    frame(session, first, 25)
    hint = asyncio.get_running_loop().create_future()
    hint.set_result({'native_language_tag': 'en', 'language_probability': .98,
                     'endpoint_draft': {'text': 'Bend.', 'ctc_posterior': .95}})
    session._active.update(language_prefetch=hint, language_prefetch_voice_end=25 * FRAME_SAMPLES)
    frame(session, quiet, 25)
    assert not session._finals
    if stop:
        session.interrupted_through = 0
        frame(session, quiet, 1)
        expected = first * 25
    else:
        frame(session, second, 20)
        frame(session, quiet, 15)
        expected = first * 25 + quiet * 25 + second * 20
    job, = session._finals
    assert job.pcm == expected + quiet * 12


@pytest.mark.asyncio
@pytest.mark.parametrize('endpoint,adaptive,effective_hold', [(240, False, 750), (120, False, 0), (240, True, 0)])
async def test_sdk_only_enables_acoustic_holds_with_the_canonical_tail(endpoint, adaptive, effective_hold):
    backend = FakeASR(latency_ms=0)
    backend.status.update(default_endpoint_ms=240, endpoint_lookahead_ms=60)
    config = StreamingConfig(asr=ASRConfig(backend="fake", preview_mode="cpu_draft", incomplete_pause_hold_ms=750,
                                          adaptive_quiet_endpoint=adaptive),
                             command=CommandConfig(enabled=False, acoustic_stop=False))
    async with StreamingASR(config, asr_backend=backend) as asr, asr.session(endpoint_ms=endpoint) as session:
        await session.finish()
        events = [row async for row in session.events()]
    assert events[0]['incomplete_pause_hold_ms'] == effective_hold


POOL = {'I': ['track', 'give', 'bend', 'stop'], 'T': ['liver', 'endoscope', 'none'], 'P': ['left', 'none']}
HISTORY = {'H1': 'I=bend;T=none;P=left'}


def final(text, segment, start):
    return {'type': 'transcript.final', 'segment_id': segment, 'text': text, 'revision': 1,
            'audio_start_ms': start, 'audio_end_ms': start + 720, 'vad_estimated_speech_end_ms': start + 480}


class CommandProbe:
    status = {'max_history_depth': 1}

    def __init__(self):
        self.calls = []

    async def parse_turn(self, text, candidates, history, *, session_id, commit):
        self.calls.append((text, commit, copy.deepcopy(history)))
        slots = {'Endoscope.': ('give', 'none', 'none'), 'Give me the Endoscope.': ('give', 'endoscope', 'none'),
                 'Track the liver.': ('track', 'liver', 'none'), 'Stop.': ('stop', 'none', 'none')}.get(text)
        if text == 'Go back a little.':
            return {'status': 'CLARIFY', 'clarification_required': True, 'clarification_id': 'pending'}
        return {'status': 'EXECUTE' if slots else 'NON_COMMAND',
                'slots': dict(zip('ITP', slots, strict=True)) if slots else dict.fromkeys('ITP'),
                'execute': bool(slots), 'resolved': bool(slots), 'backbone_calls': 1}

    async def feedback(self, session, reply, token):
        self.calls.append((reply, 'feedback', token))
        return {'status': 'NON_COMMAND', 'execute': False, 'resolved': False, 'clarification_id': token}


@pytest.mark.asyncio
@pytest.mark.parametrize('boundary', ['normal', 'deadline', 'missing-target', 'new-command', 'chat',
                                     'acoustic-stop', 'word-stop', 'configure', 'clear', 'clarification'])
async def test_command_pause_only_commits_checked_continuations(boundary):
    emitted, parser = [], CommandProbe()
    pool = copy.deepcopy(POOL)
    if boundary == 'missing-target':
        pool['T'].remove('endoscope')

    async def emit(event):
        emitted.append(event)

    session = CommandSession(parser, emit, pool, HISTORY, incomplete_turn_hold_ms=2000)
    try:
        if boundary == 'clarification':
            session.submit(final('Go back a little.', 0, 0))
            await session.finish()
        prefix = '这个画面挺清楚的' if boundary == 'chat' else 'Give me the.'
        session.submit(final(prefix, 1, 1000))
        await session.finish()
        result = emitted[-1]
        assert bool(result.get('incomplete_turn_held')) == (boundary not in ('chat', 'clarification'))
        assert result['history_after'] == HISTORY
        if boundary == 'acoustic-stop':
            session.interrupt(2, HISTORY)
        elif boundary == 'word-stop':
            session.submit(final('Stop.', 2, 2200))
            await session.finish()
        elif boundary == 'configure':
            session.configure(pool)
        elif boundary == 'clear':
            await session.clear_memory()
        text = 'Track the liver.' if boundary in ('new-command', 'chat') else 'Endoscope.'
        session.submit(final(text, 3, 3700 if boundary == 'deadline' else 2700))
        await session.finish()
        result = emitted[-1]
        assert ('merged_from_segment_id' in result) == (boundary == 'normal')
        if boundary == 'normal':
            assert result['slots'] == dict(I='give', T='endoscope', P='none')
            assert result['original_text'] == 'Endoscope.'
            assert result['merged_from_segment_id'] == 1
            assert parser.calls[-3:] == [('Endoscope.', False, HISTORY), ('Give me the Endoscope.', False, HISTORY),
                                          ('Give me the Endoscope.', True, HISTORY)]
            assert result['history_after'] == {'H1': 'I=give;T=endoscope;P=none'}
        elif boundary == 'clarification':
            assert parser.calls[-1] == ('Endoscope.', 'feedback', 'pending')
            assert result['history_after'] == HISTORY
    finally:
        await session.close()


@pytest.mark.asyncio
async def test_acoustic_stop_discards_continuation_already_in_speculative_parse():
    entered, release = asyncio.Event(), asyncio.Event()

    class SlowCommandProbe(CommandProbe):
        async def parse_turn(self, text, candidates, history, *, session_id, commit):
            if text == 'Give me the Endoscope.' and not commit:
                entered.set()
                await release.wait()
            return await super().parse_turn(text, candidates, history, session_id=session_id, commit=commit)

    parser, emitted = SlowCommandProbe(), []

    async def emit(event):
        emitted.append(event)

    session = CommandSession(parser, emit, POOL, HISTORY, incomplete_turn_hold_ms=2500)
    try:
        session.submit(final('Give me the.', 1, 800))
        await session.finish()
        session.submit(final('Endoscope.', 2, 2300))
        await asyncio.wait_for(entered.wait(), 1)
        session.interrupt(2, HISTORY)
        release.set()
        await session.finish()
        assert session.history == HISTORY
        assert len(emitted) == 1 and 'incomplete_turn_held' in emitted[0]
        assert all(not (text == 'Give me the Endoscope.' and commit) for text, commit, _ in parser.calls)
    finally:
        release.set()
        await session.close()


@pytest.mark.parametrize('text', ['Track the liver', 'Turn left', '噴水', '擠水', '洗洗鏡頭', '这个画面挺清楚的'])
def test_complete_or_conversational_text_never_requests_hold(text):
    assert incomplete_prefix(text) is None
