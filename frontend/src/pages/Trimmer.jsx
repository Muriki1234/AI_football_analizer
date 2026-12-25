import { localizedMessage } from '../i18n/messages';
/**
 * MatchPeriods page — formerly Trimmer.
 *
 * Sits between Upload and MultiSegmentConfig. User defines 1+ valid match
 * intervals; the gaps between them are "skip" regions that the backend
 * leaves out of analysis, tracking, and the rendered replay.
 *
 * Default state is one period covering the whole video — so a user who
 * just hits "Continue" gets the previous behaviour unchanged.
 */
import { useEffect, useMemo, useRef, useState } from 'react';
import { useLocation, useNavigate } from 'react-router-dom';
import { motion } from 'framer-motion';
import toast from 'react-hot-toast';
import {
    HiArrowLeft, HiArrowRight, HiPlus, HiMinus, HiArrowPath, HiUser, HiUsers,
} from 'react-icons/hi2';
import { getSession, saveMatchPeriods, startTeamAnalysis } from '../services/api';
import { MODE_PLAYER, MODE_COACH, resolveMode, saveMode } from '../lib/workspaceMode';
import StepNav from '../components/StepNav';
import { useLanguage } from '../i18n/LanguageContext';
import './Trimmer.css';

// For real match videos (≥5 min) keep 30s minimum so the backend is happy.
// For short test clips we drop to 3s so handles and Add-Break still work.
// Backend has a matching check — keep these in sync with handler.py.
const REAL_MATCH_THRESHOLD_SEC = 300;  // 5 minutes
const MIN_PERIOD_SEC_REAL = 30;
const MIN_PERIOD_SEC_TEST = 3;
const MAX_PERIODS = 2;           // 2 periods × 4 segs = 8 picks ceiling
const HANDLE_PX = 7;             // half the handle CSS width (14px) — for centering

function fmt(sec) {
    if (!Number.isFinite(sec) || sec < 0) return '00:00';
    const m = Math.floor(sec / 60);
    const s = Math.floor(sec % 60);
    return `${String(m).padStart(2, '0')}:${String(s).padStart(2, '0')}`;
}

function parseTimecode(str, max) {
    const m = /^(\d{1,3}):(\d{2})$/.exec(str.trim());
    if (!m) return null;
    const sec = parseInt(m[1], 10) * 60 + parseInt(m[2], 10);
    return Math.max(0, Math.min(max, sec));
}

export default function Trimmer() {
    const navigate = useNavigate();
    const location = useLocation();
    const { lang, t } = useLanguage();
    const query = new URLSearchParams(location.search);
    const sessionId =
        location.state?.sessionId || location.state?.videoId || query.get('sessionId');
    const [mode, setMode] = useState(() => resolveMode({ search: location.search, state: location.state }));
    const [startingCoach, setStartingCoach] = useState(false);
    const zh = lang === 'zh';
    const switchMode = (nextMode) => {
        setMode(saveMode(nextMode));
    };

    const [duration, setDuration] = useState(0);   // seconds
    const [videoUrl, setVideoUrl] = useState(null);
    const [sessionData, setSessionData] = useState(null);
    const [previewTime, setPreviewTime] = useState(0);

    // Dynamic minimum — short test clips use 3s so handles/Add-Break still work.
    // Real match videos (≥5 min) use the full 30s that the backend enforces.
    const minPeriodSec = duration >= REAL_MATCH_THRESHOLD_SEC
        ? MIN_PERIOD_SEC_REAL
        : MIN_PERIOD_SEC_TEST;
    const videoRef = useRef(null);

    // periods: sorted by start, non-overlapping, in SECONDS (we send frames to backend)
    // 每个 period 带一个内部 _id 用来给 "remove break" 找到"最后加的那个 break"
    // (不依赖数组下标，因为 addBreak 可能在数组中间 splice)
    const _idCounter = useRef(0);
    const _nextId = () => (++_idCounter.current);
    const _withIds = (arr) => arr.map(p => (p._id != null ? p : { ...p, _id: _nextId() }));
    const [periods, setPeriods] = useState(() => _withIds([{ start: 0, end: 0 }]));
    // breakStack: 最近加的 break 在最后。每个元素是"右侧 period"的 _id；
    // removeBreak 时 pop 它，找到该 period 跟前一个合并，撤销最后的 addBreak。
    const [breakStack, setBreakStack] = useState([]);
    const [dragging, setDragging] = useState(null);   // { idx, edge: 'start'|'end' }
    const trackRef = useRef(null);

    // Load session + initial periods (from session.extra.match_periods_sec
    // if user is coming back via "Back" from MultiSegmentConfig — point D)
    useEffect(() => {
        if (!sessionId) return;
        (async () => {
            try {
                const s = await getSession(sessionId);
                setSessionData(s);
                setVideoUrl(s?.video_url || null);

                // 视频 metadata 加载加 10s 超时 — corrupt 文件 / CORS 卡住时
                // 之前会让 duration 永远是 0，Continue 按钮永远 disabled，
                // 用户看不到任何错误就以为页面坏了。
                const dur = await new Promise((resolve) => {
                    if (!s?.video_url) return resolve(0);
                    const v = document.createElement('video');
                    v.preload = 'metadata';
                    v.src = s.video_url;
                    let settled = false;
                    const done = (val) => { if (!settled) { settled = true; resolve(val); } };
                    v.addEventListener('loadedmetadata', () => done(v.duration || 0), { once: true });
                    v.addEventListener('error', () => done(0), { once: true });
                    setTimeout(() => {
                        if (!settled) {
                            toast.error(t('trimmer.loadMetadataTimeout'));
                            done(0);
                        }
                    }, 10_000);
                });
                if (dur > 0) {
                    setDuration(dur);
                    const saved = Array.isArray(s?.match_periods_sec) ? s.match_periods_sec : null;
                    if (saved && saved.length > 0) {
                        setPeriods(_withIds(saved));
                        setBreakStack([]);
                    } else {
                        setPeriods(_withIds([{ start: 0, end: dur }]));
                        setBreakStack([]);
                    }
                } else {
                    toast.error(t('trimmer.checkingDuration'));
                }
            } catch (e) {
                toast.error(localizedMessage(e.message, lang, t('common.error')));
            }
        })();
    }, [sessionId, t]);

    // Scrub video preview when user drags a handle
    useEffect(() => {
        if (videoRef.current && Number.isFinite(previewTime)) {
            videoRef.current.currentTime = previewTime;
        }
    }, [previewTime]);

    // ── Add / remove / reset ──────────────────────────────────────────────
    const addBreak = () => {
        if (periods.length >= MAX_PERIODS) {
            toast(`Maximum ${MAX_PERIODS} periods`);
            return;
        }
        const next = [...periods];
        let longestIdx = 0;
        for (let i = 0; i < next.length; i++) {
            if (next[i].end - next[i].start > next[longestIdx].end - next[longestIdx].start) {
                longestIdx = i;
            }
        }
        const p = next[longestIdx];
        const mid = (p.start + p.end) / 2;
        // Gap between the two resulting periods — scale with minPeriodSec so
        // short test clips still get a visible gap without violating the minimum.
        const gap = Math.max(2, minPeriodSec * 0.5);
        if (mid - p.start < minPeriodSec + gap / 2
            || p.end - mid < minPeriodSec + gap / 2) {
            toast(`Period too short to split (need ≥ ${Math.ceil(2 * minPeriodSec + gap)}s)`);
            return;
        }
        // 新插入的两个 period 各拿一个新 _id；右侧那个 push 进 breakStack，
        // 这样 removeBreak 能直接找到"最后加的那个 break"。
        const leftP  = { start: p.start, end: mid - gap / 2, _id: _nextId() };
        const rightP = { start: mid + gap / 2, end: p.end, _id: _nextId() };
        next.splice(longestIdx, 1, leftP, rightP);
        setPeriods(next);
        setBreakStack([...breakStack, rightP._id]);
    };

    const removeBreak = () => {
        if (periods.length <= 1) return;
        // 优先用 breakStack：pop 最新的 break，找对应 period 跟前一个合并。
        // 如果 breakStack 跟 periods 失同步（例如从后端 load 后未操作就点删，
        // 或者 user drag 把 period 改得面目全非），回退到老逻辑（删最后一段）。
        if (breakStack.length > 0) {
            const targetId = breakStack[breakStack.length - 1];
            const idx = periods.findIndex(p => p._id === targetId);
            if (idx > 0) {
                const merged = {
                    start: periods[idx - 1].start,
                    end:   periods[idx].end,
                    _id:   _nextId(),
                };
                const next = [
                    ...periods.slice(0, idx - 1),
                    merged,
                    ...periods.slice(idx + 1),
                ];
                setPeriods(next);
                setBreakStack(breakStack.slice(0, -1));
                return;
            }
            // 找不到 → stack 过期了，丢掉这一项继续走 fallback
            setBreakStack(breakStack.slice(0, -1));
        }
        // Fallback：删数组最后一个 break（旧行为，兼容从后端 reload 的情形）
        const next = periods.slice(0, -2);
        const a = periods[periods.length - 2];
        const b = periods[periods.length - 1];
        next.push({ start: a.start, end: b.end, _id: _nextId() });
        setPeriods(next);
    };

    const reset = () => {
        setPeriods(_withIds([{ start: 0, end: duration }]));
        setBreakStack([]);
    };

    // ── Handle dragging ───────────────────────────────────────────────────
    const onTrackPointerDown = (idx, edge) => (e) => {
        e.preventDefault();
        setDragging({ idx, edge });
    };

    useEffect(() => {
        if (!dragging) return;
        const onMove = (e) => {
            if (!trackRef.current) return;
            const rect = trackRef.current.getBoundingClientRect();
            const x = (e.touches ? e.touches[0].clientX : e.clientX) - rect.left;
            const ratio = Math.max(0, Math.min(1, x / rect.width));
            const newSec = ratio * duration;

            setPeriods((prev) => {
                const next = prev.map((p) => ({ ...p }));
                const { idx, edge } = dragging;
                const prevBound = idx > 0 ? next[idx - 1].end : 0;
                const nextBound = idx < next.length - 1 ? next[idx + 1].start : duration;
                if (edge === 'start') {
                    next[idx].start = Math.max(prevBound,
                        Math.min(newSec, next[idx].end - minPeriodSec));
                } else {
                    next[idx].end = Math.min(nextBound,
                        Math.max(newSec, next[idx].start + minPeriodSec));
                }
                return next;
            });
            setPreviewTime(newSec);
        };
        const onUp = () => setDragging(null);
        window.addEventListener('mousemove', onMove);
        window.addEventListener('mouseup', onUp);
        window.addEventListener('touchmove', onMove);
        window.addEventListener('touchend', onUp);
        return () => {
            window.removeEventListener('mousemove', onMove);
            window.removeEventListener('mouseup', onUp);
            window.removeEventListener('touchmove', onMove);
            window.removeEventListener('touchend', onUp);
        };
    }, [dragging, duration]);

    // ── Numeric mm:ss inputs ──────────────────────────────────────────────
    const setEdge = (idx, edge, sec) => {
        setPeriods((prev) => {
            const next = prev.map((p) => ({ ...p }));
            const prevBound = idx > 0 ? next[idx - 1].end : 0;
            const nextBound = idx < next.length - 1 ? next[idx + 1].start : duration;
            if (edge === 'start') {
                next[idx].start = Math.max(prevBound,
                    Math.min(sec, next[idx].end - minPeriodSec));
            } else {
                next[idx].end = Math.min(nextBound,
                    Math.max(sec, next[idx].start + minPeriodSec));
            }
            return next;
        });
    };

    const totalMatchSec = useMemo(
        () => periods.reduce((sum, p) => sum + (p.end - p.start), 0),
        [periods],
    );
    const skippedSec = Math.max(0, duration - totalMatchSec);

    const handleContinue = async () => {
        if (!sessionId) {
            navigate('/upload');
            return;
        }
        for (let i = 0; i < periods.length; i++) {
            if (periods[i].end - periods[i].start < minPeriodSec) {
                toast.error(t('trimmer.periodTooShort', { n: i + 1, min: minPeriodSec }));
                return;
            }
        }
        // Strip internal _id before sending — 后端 / 下一个页面只需要 start/end。
        const cleanPeriods = periods.map(({ start, end }) => ({ start, end }));
        // Persist so "Back" works + re-pick flow remembers (point D)
        try {
            await saveMatchPeriods(sessionId, cleanPeriods);
        } catch (e) {
            console.warn('Failed to persist match periods (continuing anyway):', e);
        }
        navigate(`/configure-multi?sessionId=${encodeURIComponent(sessionId)}&mode=${encodeURIComponent(mode)}`, {
            state: {
                sessionId,
                videoId: sessionId,
                matchPeriods: cleanPeriods,
                mode,
            },
        });
    };

    const handleStartCoachFast = async () => {
        if (!sessionId || startingCoach) return;
        for (let i = 0; i < periods.length; i++) {
            if (periods[i].end - periods[i].start < minPeriodSec) {
                toast.error(t('trimmer.periodTooShort', { n: i + 1, min: minPeriodSec }));
                return;
            }
        }
        setStartingCoach(true);
        const cleanPeriods = periods.map(({ start, end }) => ({ start, end }));
        try {
            await saveMatchPeriods(sessionId, cleanPeriods);
        } catch (e) {
            console.warn('Failed to persist match periods (continuing anyway):', e);
        }
        const fps = Number(sessionData?.video_fps) || 25;
        const periodsInFrames = cleanPeriods.map(({ start, end }) => ({
            startFrame: Math.max(0, Math.round(start * fps)),
            endFrame: Math.max(1, Math.round(end * fps)),
        }));
        try {
            await startTeamAnalysis(sessionId, periodsInFrames, fps, null);
            toast.success(zh ? '已启动全队快速分析（免选人、免标点）' : 'Started fast team analysis');
            navigate(`/dashboard?sessionId=${encodeURIComponent(sessionId)}&mode=coach`, {
                state: { sessionId, videoId: sessionId, mode: MODE_COACH },
            });
        } catch (e) {
            toast.error(localizedMessage(e?.message, lang, zh ? '启动全队分析失败' : 'Failed to start team analysis'));
            setStartingCoach(false);
        }
    };

    if (!sessionId) {
        return (
            <div className="page-container">
                <p style={{ padding: 24 }}>{t('trimmer.noSession')}</p>
                <button className="btn btn-primary" onClick={() => navigate('/upload')}>
                    {t('common.stepUpload')}
                </button>
            </div>
        );
    }

    return (
        <div className="page-container trim-page">
            <div className="bg-grid" />

            <motion.div
                initial={{ opacity: 0, x: -10 }}
                animate={{ opacity: 1, x: 0 }}
                style={{ padding: '16px 24px' }}
            >
                <button className="btn btn-ghost" onClick={() => navigate('/upload')}>
                    <HiArrowLeft /> {t('common.back')}
                </button>
            </motion.div>

            <StepNav />

            <motion.div
                className="config-page__header"
                initial={{ opacity: 0, y: -20 }}
                animate={{ opacity: 1, y: 0 }}
            >
                <h1>{t('trimmer.title')}</h1>
                <p>{t('trimmer.subtitle')}</p>
            </motion.div>

            <div className="trim-page__layout">
                {videoUrl && (
                    <video
                        ref={videoRef}
                        src={videoUrl}
                        className="trim-page__video"
                        controls
                        muted
                        onLoadedMetadata={(e) => {
                            const d = e.target.duration;
                            if (d && d > 0 && duration === 0) {
                                setDuration(d);
                                const saved = Array.isArray(sessionData?.match_periods_sec) ? sessionData.match_periods_sec : null;
                                if (saved && saved.length > 0) {
                                    setPeriods(_withIds(saved));
                                } else {
                                    setPeriods((prev) => {
                                        if (prev.length === 1 && prev[0].end === 0) {
                                            return _withIds([{ start: 0, end: d }]);
                                        }
                                        return prev;
                                    });
                                }
                            }
                        }}
                    />
                )}

                <div className="periods-track" ref={trackRef}>
                    <div className="periods-track__bg" />
                    {duration > 0 && periods.map((p, i) => {
                        const left = (p.start / duration) * 100;
                        const width = Math.max(0, ((p.end - p.start) / duration) * 100);
                        return (
                            <div key={i}>
                                <div
                                    className="periods-track__band"
                                    style={{ left: `${left}%`, width: `${width}%` }}
                                    title={`Period ${i + 1}: ${fmt(p.start)} – ${fmt(p.end)}`}
                                />
                                <div
                                    className={`periods-track__handle ${dragging?.idx === i && dragging.edge === 'start' ? 'is-dragging' : ''}`}
                                    style={{ left: `${left}%`, marginLeft: `-${HANDLE_PX}px` }}
                                    onMouseDown={onTrackPointerDown(i, 'start')}
                                    onTouchStart={onTrackPointerDown(i, 'start')}
                                />
                                <div
                                    className={`periods-track__handle ${dragging?.idx === i && dragging.edge === 'end' ? 'is-dragging' : ''}`}
                                    style={{ left: `${left + width}%`, marginLeft: `-${HANDLE_PX}px` }}
                                    onMouseDown={onTrackPointerDown(i, 'end')}
                                    onTouchStart={onTrackPointerDown(i, 'end')}
                                />
                            </div>
                        );
                    })}
                </div>

                <div className="periods-track__time-labels">
                    <span>{fmt(0)}</span>
                    <span>{fmt(duration / 2)}</span>
                    <span>{fmt(duration)}</span>
                </div>

                <div className="periods-list">
                    {periods.map((p, i) => (
                        <div key={i} className="periods-list__row">
                            <span className="periods-list__label">
                                {t('trimmer.periodNofTotal', { n: i + 1, total: periods.length })}
                            </span>
                            <PeriodInput
                                value={p.start}
                                onChange={(s) => setEdge(i, 'start', s)}
                                max={duration}
                                label={t('trimmer.start')}
                            />
                            <span style={{ color: '#64748b' }}>→</span>
                            <PeriodInput
                                value={p.end}
                                onChange={(s) => setEdge(i, 'end', s)}
                                max={duration}
                                label={t('trimmer.end')}
                            />
                            <span className="periods-list__dur">
                                = {fmt(p.end - p.start)}
                            </span>
                        </div>
                    ))}
                </div>

                <div className="periods-actions">
                    <button
                        className="btn btn-secondary"
                        onClick={addBreak}
                        disabled={periods.length >= MAX_PERIODS}
                        title={t('trimmer.addBreak')}
                    >
                        <HiPlus /> {t('trimmer.addBreak')}
                    </button>
                    <button
                        className="btn btn-secondary"
                        onClick={removeBreak}
                        disabled={periods.length <= 1}
                        title={t('trimmer.removeBreak')}
                    >
                        <HiMinus /> {t('trimmer.removeBreak')}
                    </button>
                    <button
                        className="btn btn-ghost"
                        onClick={reset}
                        title={t('trimmer.resetFull')}
                    >
                        <HiArrowPath /> {t('trimmer.resetFull')}
                    </button>
                </div>

                <div className="periods-summary">
                    <span>
                        <button
                            type="button"
                            onClick={() => switchMode(MODE_PLAYER)}
                            style={{
                                display: 'inline-flex', alignItems: 'center', gap: 4, marginRight: 6,
                                padding: '3px 10px', borderRadius: 999, border: '1px solid rgba(148,163,184,0.22)',
                                cursor: 'pointer', fontSize: '0.75rem', fontWeight: 600,
                                background: mode === MODE_PLAYER ? 'rgba(16,185,129,0.2)' : 'transparent',
                                color: mode === MODE_PLAYER ? '#6ee7b7' : '#94a3b8',
                            }}
                        >
                            <HiUser /> {zh ? '球员版' : 'Player'}
                        </button>
                        <button
                            type="button"
                            onClick={() => switchMode(MODE_COACH)}
                            style={{
                                display: 'inline-flex', alignItems: 'center', gap: 4, marginRight: 12,
                                padding: '3px 10px', borderRadius: 999, border: '1px solid rgba(148,163,184,0.22)',
                                cursor: 'pointer', fontSize: '0.75rem', fontWeight: 600,
                                background: mode === MODE_COACH ? 'rgba(56,189,248,0.2)' : 'transparent',
                                color: mode === MODE_COACH ? '#7dd3fc' : '#94a3b8',
                            }}
                        >
                            <HiUsers /> {zh ? '教练版' : 'Coach'}
                        </button>
                        {lang === 'zh' ? '有效比赛时间: ' : 'Match Duration: '}
                        <strong style={{ color: '#4ade80' }}>{fmt(totalMatchSec)}</strong>
                        {skippedSec > 0.5 && (
                            <span style={{ color: '#94a3b8' }}>
                                {' '}({lang === 'zh' ? `已剔除 ${fmt(skippedSec)}` : `skipping ${fmt(skippedSec)}`})
                            </span>
                        )}
                        {mode === MODE_PLAYER && periods.length > 1 && (
                            <span style={{ color: '#94a3b8' }}>
                                {' '}— {lang === 'zh' ? `${periods.length} 个半场共需框选 ${periods.length * 4} 次球员` : `${periods.length}× 4 = ${periods.length * 4} player picks`}
                            </span>
                        )}
                    </span>
                </div>

                <div className="periods-cta" style={{ display: 'flex', flexWrap: 'wrap', gap: 12, justifyContent: 'center' }}>
                    {mode === MODE_COACH ? (
                        <>
                            <button
                                className="btn btn-primary btn-lg"
                                onClick={handleStartCoachFast}
                                disabled={!duration || startingCoach}
                            >
                                {startingCoach
                                    ? (zh ? '正在启动…' : 'Starting…')
                                    : (zh ? '一键开始全队分析（免标点、免选人）' : 'Start Team Analysis (No Calibration Needed)')}
                                <HiArrowRight />
                            </button>
                            <button
                                className="btn btn-secondary btn-lg"
                                onClick={handleContinue}
                                disabled={!duration || startingCoach}
                            >
                                {zh ? '可选：球场标定（解锁精确米制防线）' : 'Optional: Pitch Calibration (Metric Shape)'}
                            </button>
                        </>
                    ) : (
                        <button
                            className="btn btn-primary btn-lg"
                            onClick={handleContinue}
                            disabled={!duration}
                        >
                            {t('trimmer.continueToPick')} <HiArrowRight />
                        </button>
                    )}
                </div>
            </div>
        </div>
    );
}

function PeriodInput({ value, onChange, max, label }) {
    const [draft, setDraft] = useState(fmt(value));
    useEffect(() => { setDraft(fmt(value)); }, [value]);
    const commit = () => {
        const parsed = parseTimecode(draft, max);
        if (parsed != null) onChange(parsed);
        else setDraft(fmt(value));
    };
    return (
        <input
            type="text"
            value={draft}
            onChange={(e) => setDraft(e.target.value)}
            onBlur={commit}
            onKeyDown={(e) => {
                if (e.key === 'Enter') {
                    e.currentTarget.blur();
                } else if (e.key === 'ArrowUp' || e.key === 'ArrowDown') {
                    e.preventDefault();
                    const delta = e.key === 'ArrowUp' ? 1 : -1;
                    const step = e.shiftKey ? 5 : 1;
                    onChange(Math.max(0, Math.min(max, value + delta * step)));
                }
            }}
            className="periods-list__input"
            placeholder="mm:ss"
            aria-label={label}
            title={label}
        />
    );
}
