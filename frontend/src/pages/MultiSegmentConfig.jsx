import { localizedMessage } from '../i18n/messages';
import { useEffect, useRef, useState } from 'react';
import { useLocation, useNavigate } from 'react-router-dom';
import { motion } from 'framer-motion';
import toast from 'react-hot-toast';
import { HiArrowLeft, HiArrowRight, HiArrowPath, HiCheckCircle } from 'react-icons/hi2';
import { analyzeFrame, getSession, preparePanorama, startTeamAnalysis } from '../services/api';
import { MODE_COACH, resolveMode } from '../lib/workspaceMode';
import PanoramaCalibration from '../components/PanoramaCalibration';
import StepNav from '../components/StepNav';
import { useLanguage } from '../i18n/LanguageContext';
import './Configuration.css';

// Auto segment count per period: 8 segments per period (e.g. 8 for 1 period, 8+8=16 for 2 periods).
const SEGS_PER_PERIOD = 8;
const MIN_PERIOD_FOR_MULTI_SEG = 5;   // 秒

/**
 * Distribute N keyframes across a (start, end) frame range.
 * For N=1 → just the start. For N>1 → evenly-spaced 0, 1/N, 2/N, ..., (N-1)/N.
 */
function keyframesIn(startFrame, endFrame, n) {
    if (n <= 1) return [startFrame];
    const span = endFrame - startFrame;
    return Array.from({ length: n }, (_, i) =>
        Math.floor(startFrame + (i / n) * span)
    );
}

function distributeSegments(periodsFr, fps) {
    const numPeriods = Array.isArray(periodsFr) && periodsFr.length > 0 ? periodsFr.length : 1;
    const targetTotal = numPeriods * SEGS_PER_PERIOD;

    // Total duration across all periods
    const totalSec = periodsFr.reduce((sum, pr) => sum + (pr.endFrame - pr.startFrame) / fps, 0);
    
    // Initial proportional distribution
    const counts = periodsFr.map(pr => {
        const periodSec = (pr.endFrame - pr.startFrame) / fps;
        if (!Number.isFinite(periodSec) || periodSec < MIN_PERIOD_FOR_MULTI_SEG) return 1;
        return Math.max(1, Math.round((periodSec / totalSec) * targetTotal));
    });

    // Adjust sum to exactly targetTotal
    while (counts.reduce((a, b) => a + b, 0) !== targetTotal) {
        const sum = counts.reduce((a, b) => a + b, 0);
        if (sum < targetTotal) {
            // Find longest period and add 1
            const maxIdx = periodsFr.reduce((maxI, pr, i, arr) => 
                (pr.endFrame - pr.startFrame) > (arr[maxI].endFrame - arr[maxI].startFrame) ? i : maxI, 0);
            counts[maxIdx]++;
        } else {
            // Find longest period > 1 and subtract 1
            const maxIdx = counts.reduce((maxI, c, i, arr) => 
                (c > 1 && (maxI === -1 || counts[i] > counts[maxI])) ? i : maxI, -1);
            if (maxIdx !== -1) counts[maxIdx]--;
            else break; // safety breakout
        }
    }
    return counts;
}

export default function MultiSegmentConfig() {
    const navigate = useNavigate();
    const location = useLocation();
    const { lang, t } = useLanguage();
    const query = new URLSearchParams(location.search);
    const sessionId =
        location.state?.sessionId || location.state?.videoId || query.get('sessionId');
    const mode = resolveMode({ search: location.search, state: location.state });
    const isCoachMode = mode === MODE_COACH;

    // Match periods come from /trim → location.state.matchPeriods (in seconds),
    // or get restored from session.extra.match_periods_sec on direct navigation.
    const matchPeriodsFromNav = location.state?.matchPeriods || null;

    // Frame indices for the N segments (filled once session is loaded)
    const [frameIndices, setFrameIndices] = useState([]);
    // Cached video total — needed to recompute indices when user +/- segments
    const [totalFrames, setTotalFrames] = useState(0);
    // [{startFrame, endFrame}] in original-video frames
    const [periodsFrames, setPeriodsFrames] = useState([]);
    // Derived
    const segmentCount = frameIndices.length;
    // Per-segment state: { detecting, error, players, frameUrl, imgDims, selectedBbox }
    const [segments, setSegments] = useState([]);
    const [activeIdx, setActiveIdx] = useState(0);
    const [starting, setStarting] = useState(false);
    const [calibrationStep, setCalibrationStep] = useState(null);
    const calibrationRequest = useRef(0);
    const step = calibrationStep?.sessionId === sessionId ? calibrationStep : null;
    const selectingPlayers = step?.status === 'done';

    async function generatePanorama() {
        const request = ++calibrationRequest.current;
        const cacheKey = `panorama_cache_${sessionId}`;
        try {
            const cachedRaw = sessionStorage.getItem(cacheKey);
            if (cachedRaw) {
                const cached = JSON.parse(cachedRaw);
                if (cached?.preview && cached?.reference) {
                    setCalibrationStep({ sessionId, status: 'marking', result: cached });
                    return;
                }
            }
        } catch {
            // ignore storage errors
        }
        setCalibrationStep({ sessionId, status: 'loading' });
        const periods = matchPeriodsFromNav || (await getSession(sessionId).catch(() => null))?.match_periods_sec;
        try {
            const result = await preparePanorama(sessionId, periods?.map(({ start, end }) => [start, end]));
            if (request !== calibrationRequest.current) return;
            if (result?.preview && result?.reference) {
                try {
                    sessionStorage.setItem(cacheKey, JSON.stringify(result));
                } catch {
                    // ignore quota exceeded
                }
            }
            setCalibrationStep({ sessionId, status: result?.preview ? 'marking' : 'unavailable', result });
        } catch {
            if (request === calibrationRequest.current) setCalibrationStep({ sessionId, status: 'unavailable' });
        }
    }

    async function finishCalibration(fit) {
        ++calibrationRequest.current;
        const prepared = fit ? { fit, reference: step.result.reference } : null;
        if (isCoachMode) {
            if (starting) return;
            setStarting(true);
            try {
                const s_nav = await getSession(sessionId).catch(() => ({}));
                const fps = Number(s_nav?.video_fps) || 25;
                await startTeamAnalysis(sessionId, periodsFrames, fps, prepared);
                toast.success(lang === 'zh' ? '已启动教练全队分析' : 'Started coach team analysis');
                navigate(`/dashboard?sessionId=${encodeURIComponent(sessionId)}&mode=coach`, {
                    state: { sessionId, videoId: sessionId, mode: MODE_COACH },
                });
            } catch (e) {
                toast.error(localizedMessage(e?.message, lang, lang === 'zh' ? '启动全队分析失败' : 'Failed to start team analysis'));
                setStarting(false);
            }
            return;
        }
        setCalibrationStep({
            sessionId, status: 'done',
            prepared,
        });
    }

    const detectedSegs = useRef(new Set());
    const nudgeTimeout = useRef(null);

    // 1. Compute keyframe indices.
    //    Sources for the match periods, in priority order:
    //      a. location.state.matchPeriods  (just came from /trim)
    //      b. session.extra.match_periods_sec  (saved by /trim earlier)
    //      c. [{start:0, end:fullDuration}]  (single-period default — same
    //         behaviour as before the Trim page existed)
    //    For each period we drop SEGS_PER_PERIOD evenly-spaced keyframes,
    //    or 1 keyframe if the period is < 20s (single-pick fallback).
    useEffect(() => {
        if (!sessionId) return;
        (async () => {
            try {
                const s = await getSession(sessionId);
                if (['queued', 'processing', 'tracking', 'analyzing', 'analysis_done'].includes(s?.status)) {
                    navigate(`/dashboard?sessionId=${sessionId}`, { replace: true, state: { sessionId, videoId: sessionId } });
                    return;
                }
                const fps = Number(s?.video_fps) || 25;
                let total = Number(s?.total_frames) || 0;
                let durationSec = total > 0 ? total / fps : 0;

                // Probe the <video> element if backend hasn't filled fps/total yet
                if (!total && s?.video_url) {
                    const probed = await new Promise((resolve) => {
                        const v = document.createElement('video');
                        v.preload = 'metadata';
                        v.src = s.video_url;
                        v.addEventListener('loadedmetadata', () => {
                            const d = v.duration || 0;
                            v.removeAttribute('src'); v.load();
                            resolve(d);
                        }, { once: true });
                        v.addEventListener('error', () => resolve(0), { once: true });
                    });
                    durationSec = probed;
                    total = Math.floor(probed * fps);
                }
                if (!total) { total = 1500; durationSec = 60; }
                setTotalFrames(total);

                // Resolve match periods (priority: nav state → DB → default)
                const periodsSec = matchPeriodsFromNav
                    || (Array.isArray(s?.match_periods_sec) ? s.match_periods_sec : null)
                    || [{ start: 0, end: durationSec }];

                // Convert sec → frames, clamp inside the video
                const periodsFr = periodsSec.map((p) => ({
                    startFrame: Math.max(0, Math.floor(p.start * fps)),
                    endFrame:   Math.min(total, Math.floor(p.end   * fps)),
                }));
                setPeriodsFrames(periodsFr);

                // Build the segment list — each period contributes its share of segments (8 per period)
                const newSegments = [];
                const indices = [];
                const segmentCounts = distributeSegments(periodsFr, fps);
                
                periodsFr.forEach((pr, periodIdx) => {
                    const n = segmentCounts[periodIdx];
                    keyframesIn(pr.startFrame, pr.endFrame, n).forEach((f) => {
                        indices.push(f);
                        newSegments.push({
                            frame: f,
                            periodIdx,
                            periodStartFrame: pr.startFrame,
                            periodEndFrame: pr.endFrame,
                            detecting: false,
                            error: null,
                            players: [],
                            frameUrl: null,
                            imgDims: null,
                            selectedBbox: null,
                        });
                    });
                });
                setFrameIndices(indices);
                setSegments(newSegments);
            } catch (e) {
                toast.error(localizedMessage(e.message, lang, t('common.error')));
            }
        })();
        // eslint-disable-next-line react-hooks/exhaustive-deps
    }, [sessionId]);

    // 2. Background loading queue for segment detection.
    // Concurrency pool with up to 4 parallel detections.
    // Prioritizes the active segment, then fills remaining slots in order.
    useEffect(() => {
        if (!selectingPlayers || segments.length === 0) return;
        
        const MAX_CONCURRENT_DETECTIONS = 4;
        const currentlyDetecting = segments.filter(s => s.detecting).length;
        const availableSlots = MAX_CONCURRENT_DETECTIONS - currentlyDetecting;
        if (availableSlots <= 0) return;
        
        // Find segments to detect next (up to availableSlots)
        const candidates = [];

        const needsDetection = (idx) => {
            const seg = segments[idx];
            if (!seg || seg.detecting || seg.error || seg.frameUrl) return false;
            const key = `${idx}:${seg.frame}`;
            return !detectedSegs.current.has(key);
        };

        // Priority 1: The currently active segment
        if (needsDetection(activeIdx)) {
            candidates.push(activeIdx);
        }

        // Priority 2: Next segments in order from activeIdx
        for (let i = 1; i < segments.length && candidates.length < availableSlots; i++) {
            const checkIdx = (activeIdx + i) % segments.length;
            if (checkIdx !== activeIdx && needsDetection(checkIdx)) {
                candidates.push(checkIdx);
            }
        }

        if (candidates.length === 0) return;

        // Mark candidate keys in detectedSegs ref immediately to avoid duplicate dispatch
        candidates.forEach(idx => {
            const key = `${idx}:${segments[idx].frame}`;
            detectedSegs.current.add(key);
        });

        // Set detecting: true in state for all chosen candidates
        setSegments((prev) => prev.map((s, i) =>
            candidates.includes(i) ? { ...s, detecting: true, error: null } : s
        ));

        // Dispatch requests in parallel
        candidates.forEach(targetIdx => {
            const targetFrame = segments[targetIdx].frame;
            const detectKey = `${targetIdx}:${targetFrame}`;

            analyzeFrame(sessionId, targetFrame)
                .then((data) => {
                    const players = (data.players_data || []).map((p, i) => ({
                        id: p.id || i + 1,
                        bbox: p.bbox,
                    }));
                    setSegments((prev) => prev.map((s, i) =>
                        i === targetIdx
                            ? {
                                ...s,
                                detecting: false,
                                players,
                                frameUrl: data.annotated_frame_url,
                                imgDims: data.image_dimensions,
                                error: players.length === 0
                                    ? 'noPlayers'
                                    : null,
                              }
                            : s
                    ));
                })
                .catch((e) => {
                    detectedSegs.current.delete(detectKey);  // allow retry
                    setSegments((prev) => prev.map((s, i) =>
                        i === targetIdx
                            ? { ...s, detecting: false, error: e.message || t('config.detectionFailed') }
                            : s
                    ));
                });
        });
    }, [selectingPlayers, segments, activeIdx, sessionId]);

    /**
     * Shift one segment's keyframe by ±N frames. Useful when the auto-split
     * lands on the player out-of-frame / occluded — user nudges a few frames
     * forward, hits Retry-detect (auto-triggered by frame change), picks again.
     */
    const nudgeFrame = (idx, delta) => {
        if (nudgeTimeout.current) clearTimeout(nudgeTimeout.current);

        setSegments((prev) => prev.map((s, i) => {
            if (i !== idx) return s;
            // Clamp inside this segment's PERIOD (not the whole video).
            // Prevents user from nudging into a skipped halftime range.
            const lo = s.periodStartFrame ?? 0;
            const hi = (s.periodEndFrame ?? totalFrames) - 1;
            const newFrame = Math.max(lo, Math.min(hi, (s.frame || lo) + delta));
            if (newFrame === s.frame) return s;
            return {
                ...s,
                frame: newFrame,
                detecting: true, // Mark as true to instantly block the queue and show spinner
                error: null,
                players: [],
                frameUrl: null,
                imgDims: null,
                selectedBbox: null,
                selectedPlayerId: null,
            };
        }));

        // Release the lock after 600ms of inactivity to trigger the actual API call
        nudgeTimeout.current = setTimeout(() => {
            setSegments((prev) => prev.map((s, i) => 
                i === idx ? { ...s, detecting: false } : s
            ));
        }, 600);
    };

    const setSelectedFor = (idx, bbox, playerId) => {
        setSegments((prev) => prev.map((s, i) =>
            i === idx ? { ...s, selectedBbox: bbox, selectedPlayerId: playerId } : s
        ));
    };

    const allPicked = segments.length > 0 && segments.every((s) => s.selectedBbox);

    const startAnalysis = async () => {
        if (!sessionId || !allPicked) return;
        setStarting(true);
        // Tag each segment with its periodIdx so the backend knows which
        // (start_frame, end_frame) range it belongs to. Also send the
        // periods themselves so the backend can skip non-match frames.
        const payload = segments.map((s) => ({
            frame: s.frame,
            bbox: s.selectedBbox,
            period_idx: s.periodIdx ?? 0,
            img_dims: s.imgDims,
        }));
        const s_nav = await getSession(sessionId).catch(() => ({}));
        navigate(`/dashboard?sessionId=${encodeURIComponent(sessionId)}&mode=${encodeURIComponent(mode)}`, {
            state: {
                sessionId,
                videoId: sessionId,
                multiSegments: payload,
                matchPeriodsFrames: periodsFrames,
                clientFps: s_nav.video_fps || 25,
                preparedPanorama: step?.prepared,
                mode,
            },
        });
    };

    const active = segments[activeIdx];

    if (!sessionId) {
        return (
            <div className="page-container config-page">
                <div className="bg-grid" />
                <StepNav />
                <p style={{ padding: 24 }}>{t('config.noSession')}</p>
                <button className="btn btn-primary" onClick={() => navigate('/upload')}>
                    {t('common.back')}
                </button>
            </div>
        );
    }

    if (!selectingPlayers) {
        const zh = lang === 'zh';
        return (
            <div className="page-container config-page">
                <div className="bg-grid" />
                <div className="config-calibration__back">
                    <button type="button" className="btn btn-ghost" onClick={() => navigate(
                        `/trim?sessionId=${encodeURIComponent(sessionId)}`,
                        { state: { sessionId, videoId: sessionId } },
                    )}><HiArrowLeft /> {t('config.backToPeriods')}</button>
                </div>
                <StepNav />
                <header className="config-page__header config-calibration__header">
                    <h1>{isCoachMode
                        ? (zh ? '可选：球场标定（教练版）' : 'Optional: Pitch Calibration (Coach)')
                        : (zh ? '球场标定（球员版）' : 'Pitch Calibration (Player)')}</h1>
                    <p>{isCoachMode
                        ? (zh ? '可选：标定 6–10 个地标以解锁精确米制防线高度与阵型纵深；也可以直接跳过开始全队分析。'
                            : 'Optional: mark 6–10 pitch landmarks for metric defensive line & compactness, or skip straight to team analysis.')
                        : (zh ? '先标定球场（建议 8 点），再锁定你自己。看不清地标时可以跳过。'
                            : 'Calibrate the pitch (8 pts recommended) before locking onto yourself. Skip if landmarks are unclear.')}</p>
                </header>
                <section className="config-calibration__card">
                    {step?.status === 'loading' ? (
                        <div className="config-calibration__loading" role="status">
                            <span className="config-loading-spinner" aria-hidden="true" />
                            <div>
                                <p>{zh ? '正在拼接球场全景…' : 'Preparing the pitch panorama…'}</p>
                                <p>{zh ? '正在处理比赛画面，完成后会打开标点窗口。'
                                    : 'Processing the match footage. The marking window will open when ready.'}</p>
                            </div>
                        </div>
                    ) : (
                        <button type="button" className="btn btn-primary" onClick={generatePanorama}>
                            {step?.status === 'unavailable' ? (zh ? '重试生成全景' : 'Retry panorama')
                                : (zh ? '生成球场全景' : 'Prepare pitch panorama')}
                        </button>
                    )}
                    {step?.status === 'unavailable' && (
                        <p role="status">{zh ? '暂时无法生成全景。可以继续选择球员。'
                            : 'The panorama is unavailable. You can continue to player selection.'}</p>
                    )}
                    <button type="button" className="btn btn-secondary" onClick={() => finishCalibration()} disabled={starting}>
                        {isCoachMode
                            ? (starting ? (zh ? '正在启动…' : 'Starting…') : (zh ? '跳过，直接开始全队分析' : 'Skip and start team analysis'))
                            : (zh ? '跳过，选择球员' : 'Skip and pick a player')}
                    </button>
                    {step?.status === 'marking' && (
                        <PanoramaCalibration panorama={step.result.preview} chinese={zh} continueToPlayers
                            onApply={finishCalibration} onClose={() => setCalibrationStep(null)} />
                    )}
                </section>
            </div>
        );
    }

    return (
        <div className="page-container config-page">
            <div className="bg-grid" />

            <motion.div
                initial={{ opacity: 0, x: -10 }}
                animate={{ opacity: 1, x: 0 }}
                style={{ padding: '16px 24px' }}
            >
                <button
                    className="btn btn-ghost"
                    onClick={() => navigate(`/trim?sessionId=${encodeURIComponent(sessionId)}`, {
                        state: { sessionId, videoId: sessionId },
                    })}
                    disabled={starting}
                >
                    <HiArrowLeft /> {t('config.backToPeriods')}
                </button>
            </motion.div>

            <StepNav />

            <motion.div
                className="config-page__header"
                initial={{ opacity: 0, y: -20 }}
                animate={{ opacity: 1, y: 0 }}
            >
                <h1>
                    {lang === 'zh'
                        ? (segmentCount === 1 ? '锁定你自己（单段）' : '锁定你自己（多段高精度追踪）')
                        : (segmentCount === 1 ? 'Lock onto yourself' : 'Lock onto yourself across segments')}
                </h1>
                <p>
                    {segmentCount === 1
                        ? t('config.singleHint')
                        : t('config.multiHint', { count: segmentCount })}
                </p>
            </motion.div>

            {/* Segment progress dots — count auto-decided from video length */}
            <div className="mseg__dots">
                {segments.map((s, i) => {
                    const done = !!s.selectedBbox;
                    const isActive = i === activeIdx;
                    return (
                        <button
                            key={i}
                            type="button"
                            className={`mseg__dot ${isActive ? 'is-active' : ''} ${done ? 'is-done' : ''}`}
                            onClick={() => setActiveIdx(i)}
                        >
                            {done ? <HiCheckCircle /> : i + 1}
                            <span className="mseg__dot-label">{t('config.segBadge', { n: i + 1 })}</span>
                        </button>
                    );
                })}
            </div>

            <div className="config-split-view">
                <motion.div
                    className="config-frame-container"
                    initial={{ opacity: 0, x: -20 }}
                    animate={{ opacity: 1, x: 0 }}
                    key={activeIdx}   // force fresh mount on segment change
                >
                    {!active ? (
                        <div className="config-frame-placeholder">{t('common.loading')}</div>
                    ) : active.detecting ? (
                        <div className="config-frame-placeholder">
                            <div className="config-loading-spinner" />
                            <span>{t('config.scanningPlayers', { frame: active.frame })}</span>
                        </div>
                    ) : active.error ? (
                        <div className="config-frame-placeholder">
                            <span style={{ color: '#f87171' }}>{active.error === 'noPlayers' ? t('config.noPlayersDetected') : localizedMessage(active.error, lang, t('config.detectionFailed'))}</span>
                            <button
                                className="btn btn-ghost"
                                style={{ marginTop: 12 }}
                                onClick={() => {
                                    detectedSegs.current.delete(`${activeIdx}:${active.frame}`);
                                    setSegments(prev => prev.map((s, i) => i === activeIdx ? { ...s, error: null } : s));
                                }}
                            >
                                <HiArrowPath /> {t('config.retryScan')}
                            </button>
                        </div>
                    ) : active.frameUrl ? (
                        <div className="config-frame-wrapper">
                            <img
                                src={active.frameUrl}
                                alt={`Segment ${activeIdx + 1} frame`}
                                className="config-frame-img"
                                onError={() => toast.error(t('config.frameLoadError'))}
                            />
                            {active.imgDims && (
                                <svg
                                    viewBox={`0 0 ${active.imgDims.width} ${active.imgDims.height}`}
                                    className="config-frame-svg"
                                    preserveAspectRatio="none"
                                >
                                    {active.players
                                        .filter((p) => p.bbox)
                                        .map((player) => {
                                            const [x1, y1, x2, y2] = player.bbox;
                                            const isSel = active.selectedPlayerId === player.id;
                                            return (
                                                <rect
                                                    key={player.id}
                                                    x={x1}
                                                    y={y1}
                                                    width={x2 - x1}
                                                    height={y2 - y1}
                                                    className={`config-bbox ${isSel ? 'config-bbox--selected' : ''}`}
                                                    onClick={() => setSelectedFor(activeIdx, player.bbox, player.id)}
                                                    rx="4"
                                                />
                                            );
                                        })}
                                </svg>
                            )}
                        </div>
                    ) : (
                        <div className="config-frame-placeholder">
                            <span>{t('config.noFrameData')}</span>
                        </div>
                    )}
                </motion.div>

                <div className="config-sidebar">
                    <div className="mseg__sidebar-status">
                        <strong>{t('config.segmentNofTotal', { n: activeIdx + 1, total: segmentCount })}</strong>

                        {/* Frame nudge — only meaningful for multi-segment
                            mode where the auto-extracted frame may not show
                            the player. For single-segment mode at frame 0
                            we hide it to keep the UI clean. */}
                        {segmentCount > 1 && (
                            <>
                                <p className="mseg__nudge-hint">
                                    {t('config.nudgeHint')}
                                </p>
                                <div className="mseg__frame-nudge">
                                    {/* Nudge bounds are the segment's PERIOD (not full video),
                                        so the user can never land on a frame inside a skipped halftime. */}
                                    <button
                                        type="button"
                                        className="mseg__nudge-btn"
                                        onClick={() => nudgeFrame(activeIdx, -150)}
                                        disabled={!active || active.frame - 150 < (active.periodStartFrame ?? 0)}
                                        title={t('config.nudgeBack150')}
                                    >−150</button>
                                    <button
                                        type="button"
                                        className="mseg__nudge-btn"
                                        onClick={() => nudgeFrame(activeIdx, -30)}
                                        disabled={!active || active.frame - 30 < (active.periodStartFrame ?? 0)}
                                        title={t('config.nudgeBack30')}
                                    >−30</button>
                                    <button
                                        type="button"
                                        className="mseg__nudge-btn"
                                        onClick={() => nudgeFrame(activeIdx, -5)}
                                        disabled={!active || active.frame - 5 < (active.periodStartFrame ?? 0)}
                                        title={t('config.nudgeBack5')}
                                    >−5</button>
                                    <span className="mseg__frame-display" style={{ padding: '0 0.5rem' }}>
                                        {active?.frame ?? 0}
                                    </span>
                                    <button
                                        type="button"
                                        className="mseg__nudge-btn"
                                        onClick={() => nudgeFrame(activeIdx, 5)}
                                        disabled={!active || active.frame + 5 >= (active.periodEndFrame ?? totalFrames)}
                                        title={t('config.nudgeFwd5')}
                                    >+5</button>
                                    <button
                                        type="button"
                                        className="mseg__nudge-btn"
                                        onClick={() => nudgeFrame(activeIdx, 30)}
                                        disabled={!active || active.frame + 30 >= (active.periodEndFrame ?? totalFrames)}
                                        title={t('config.nudgeFwd30')}
                                    >+30</button>
                                    <button
                                        type="button"
                                        className="mseg__nudge-btn"
                                        onClick={() => nudgeFrame(activeIdx, 150)}
                                        disabled={!active || active.frame + 150 >= (active.periodEndFrame ?? totalFrames)}
                                        title={t('config.nudgeFwd150')}
                                    >+150</button>
                                </div>
                            </>
                        )}

                        <p style={{ color: '#94a3b8', margin: '0.4rem 0 1rem', fontSize: '0.85rem' }}>
                            {active?.selectedBbox
                                ? t('config.playerChosen')
                                : t('config.clickPlayerPrompt')}
                        </p>
                    </div>

                    <div className="mseg__nav-row">
                        <button
                            className="btn btn-secondary"
                            disabled={activeIdx === 0}
                            onClick={() => setActiveIdx(activeIdx - 1)}
                        >
                            <HiArrowLeft /> {t('config.prevSeg')}
                        </button>
                        <button
                            className="btn btn-secondary"
                            disabled={activeIdx === segmentCount - 1}
                            onClick={() => setActiveIdx(activeIdx + 1)}
                        >
                            {t('config.nextSeg')} <HiArrowRight />
                        </button>
                    </div>

                    <motion.div
                        className="config-cta"
                        initial={{ opacity: 0 }}
                        animate={{ opacity: 1 }}
                        transition={{ delay: 0.3 }}
                    >
                        <button
                            className={`btn btn-primary btn-lg w-full ${starting ? 'btn--loading' : ''}`}
                            onClick={startAnalysis}
                            disabled={!allPicked || starting}
                        >
                            {starting ? (
                                <><span className="config-spinner" />{t('config.starting')}</>
                            ) : (
                                <>{t('config.startAnalysis')}<HiArrowRight /></>
                            )}
                        </button>
                        <p className="config-cta__hint">
                            {allPicked
                                ? t('config.allPickedReady', { total: segmentCount })
                                : t('config.pickedProgress', {
                                    count: segments.filter((s) => s.selectedBbox).length,
                                    total: segmentCount,
                                  })}
                        </p>
                    </motion.div>
                </div>
            </div>
        </div>
    );
}
