import { useState, useEffect } from 'react';
import { useNavigate } from 'react-router-dom';
import { motion as Motion, AnimatePresence } from 'framer-motion';
import { IoFootball } from 'react-icons/io5';
import { HiArrowRight, HiClock, HiXMark, HiUser, HiUsers, HiCheckCircle } from 'react-icons/hi2';
import { getRecentSessions, removeRecentSession, addRecentSession } from '../lib/recentSessions';
import { MODE_PLAYER, MODE_COACH, getSavedMode, saveMode } from '../lib/workspaceMode';
import { getSession, listMySessions } from '../services/api';
import './Welcome.css';
import { useAuth } from '../auth/AuthContext';
import { useLanguage } from '../i18n/LanguageContext';

export default function Welcome() {
    const navigate = useNavigate();
    const { user } = useAuth();
    const { lang, t } = useLanguage();

    const formatRelative = (ts) => {
        const diff = Math.max(0, Date.now() - ts);
        const m = Math.floor(diff / 60000);
        if (m < 1) return t('common.justNow');
        if (m < 60) return t('common.minutesAgo', { m });
        const h = Math.floor(m / 60);
        if (h < 24) return t('common.hoursAgo', { h });
        return t('common.daysAgo', { d: Math.floor(h / 24) });
    };

    function sessionStage(s) {
        if (!s) return null;
        const st = s.status || 'uploaded';
        if (['analysis_done'].includes(st))
            return { label: t('welcome.statusDone'), cls: 'badge--done', tier: 'done' };
        if (['tracking', 'samurai_multi_pending', 'samurai_done', 'analyzing', 'queued'].includes(st)) {
            const lastUpdated = new Date(s.updated_at || s.created_at).getTime();
            const minsSinceUpdate = (Date.now() - lastUpdated) / 60000;
            if (minsSinceUpdate > 20) {
                return { label: t('welcome.statusTimeout'), cls: 'badge--failed', tier: 'needs-pick' };
            }
            return { label: t('welcome.statusAnalyzing'), cls: 'badge--progress', tier: 'in-progress' };
        }
        if (['tracking_failed', 'analysis_failed', 'failed'].includes(st))
            return { label: t('welcome.statusFailed'), cls: 'badge--failed', tier: 'needs-pick' };
        const hasPeriods = Array.isArray(s.match_periods_sec) && s.match_periods_sec.length > 0;
        if (hasPeriods)
            return { label: t('welcome.statusPickPlayer'), cls: 'badge--pick', tier: 'needs-pick' };
        return { label: t('welcome.statusContinueSetup'), cls: 'badge--setup', tier: 'needs-trim' };
    }

    const [recents, setRecents] = useState(() => getRecentSessions());
    // Live status fetched once per recent session (keyed by id)
    const [sessionMeta, setSessionMeta] = useState({});
    const [openingId, setOpeningId] = useState(null);  // which card is loading

    // 兜底：localStorage 里没有 recents 时（新浏览器/清过缓存/匿名 token
    // 翻新），从 DB 直接拉最近 5 条 session 灌进 recents，让用户能看到
    // 自己之前传过的视频，而不是面对一个空主页。
    useEffect(() => {
        if (!user || recents.length > 0) return undefined;
        let cancelled = false;
        listMySessions({ limit: 5 }).then((rows) => {
            if (cancelled || !rows || rows.length === 0) return;
            const seeded = rows.map((row) => ({
                id: row.id,
                fileName: row.fileName,
                videoUrl: row.video_url,
                size: 0,
                addedAt: new Date(row.updated_at || row.created_at).getTime(),
            }));
            // 写回 localStorage，下次进 home 不需要再查 DB
            seeded.forEach((r) => addRecentSession(r));
            setRecents(getRecentSessions());
            // 同时把 row 自己当 meta 填进去，省一次 getSession 往返
            setSessionMeta((prev) => {
                const next = { ...prev };
                rows.forEach((row) => { next[row.id] = row; });
                return next;
            });
        }).catch((e) => {
            console.warn('Failed to seed recents from DB:', e);
        });
        const enterMode = (mode) => {
        saveMode(mode);
        navigate(`/upload?mode=${encodeURIComponent(mode)}`, { state: { mode } });
    };

    const zh = lang === 'zh';

    return () => { cancelled = true; };
    }, [recents.length, user]);

    // Fetch live session data for each recent item on mount so we can show
    // up-to-date status badges without the user having to click anything.
    // Uses Promise.allSettled so one failure doesn't drop the rest, and an
    // AbortController-style flag to skip setState after unmount.
    useEffect(() => {
        if (recents.length === 0) return undefined;
        let cancelled = false;
        const ids = recents.map((r) => r.id);

        Promise.allSettled(ids.map((id) => getSession(id))).then((results) => {
            if (cancelled) return;
            setSessionMeta((prev) => {
                const next = { ...prev };
                results.forEach((res, i) => {
                    if (res.status === 'fulfilled') next[ids[i]] = res.value;
                    // rejected → stale / deleted; leave badge hidden
                });
                return next;
            });
        });

        const enterMode = (mode) => {
        saveMode(mode);
        navigate(`/upload?mode=${encodeURIComponent(mode)}`, { state: { mode } });
    };

    const zh = lang === 'zh';

    return () => { cancelled = true; };
    }, [recents]);

    const handleOpenRecent = async (sessionId) => {
        setOpeningId(sessionId);
        try {
            const s = await getSession(sessionId);
            const stage = sessionStage(s);

            const targetMode = s?.analysis_mode || getSavedMode();
            if (stage?.tier === 'done' || stage?.tier === 'in-progress') {
                // Analysis started or complete → show dashboard
                navigate(`/dashboard?sessionId=${encodeURIComponent(sessionId)}&mode=${encodeURIComponent(targetMode)}`, {
                    state: { sessionId, mode: targetMode },
                });
                return;
            }

            if (stage?.tier === 'needs-pick') {
                // Match periods already saved → skip /trim, go straight to player pick / optional calib
                navigate(`/configure-multi?sessionId=${encodeURIComponent(sessionId)}&mode=${encodeURIComponent(targetMode)}`, {
                    state: {
                        sessionId,
                        videoId: sessionId,
                        matchPeriods: s.match_periods_sec,
                        mode: targetMode,
                    },
                });
                return;
            }

            // 'needs-trim' or unknown → start at the trim/periods page
            navigate(`/trim?sessionId=${encodeURIComponent(sessionId)}&mode=${encodeURIComponent(targetMode)}`, {
                state: { sessionId, videoId: sessionId, mode: targetMode },
            });
        } catch (e) {
            // Session deleted or network error — fall back to dashboard empty state
            console.warn('Recent session lookup failed:', e);
            navigate(`/dashboard?sessionId=${encodeURIComponent(sessionId)}`, {
                state: { sessionId },
            });
        } finally {
            setOpeningId(null);
        }
    };

    const handleRemoveRecent = (e, sessionId) => {
        e.stopPropagation();
        removeRecentSession(sessionId);
        setRecents(getRecentSessions());
    };

    const enterMode = (mode) => {
        saveMode(mode);
        navigate(`/upload?mode=${encodeURIComponent(mode)}`, { state: { mode } });
    };

    const zh = lang === 'zh';

    return (
        <div className="welcome">
            <div className="bg-grid" />

            {/* Floating orbs */}
            <Motion.div
                className="welcome__orb welcome__orb--1"
                animate={{ y: [0, -30, 0], x: [0, 15, 0] }}
                transition={{ duration: 6, repeat: Infinity, ease: 'easeInOut' }}
            />
            <Motion.div
                className="welcome__orb welcome__orb--2"
                animate={{ y: [0, 20, 0], x: [0, -20, 0] }}
                transition={{ duration: 8, repeat: Infinity, ease: 'easeInOut' }}
            />

            <Motion.div
                className="welcome__content"
                initial={{ opacity: 0, y: 40 }}
                animate={{ opacity: 1, y: 0 }}
                transition={{ duration: 0.8, ease: 'easeOut' }}
            >
                {/* Logo */}
                <Motion.div
                    className="welcome__logo"
                    initial={{ scale: 0 }}
                    animate={{ scale: 1 }}
                    transition={{ delay: 0.2, type: 'spring', stiffness: 200 }}
                >
                    <IoFootball />
                </Motion.div>

                <Motion.h1
                    className="welcome__title"
                    initial={{ opacity: 0, y: 20 }}
                    animate={{ opacity: 1, y: 0 }}
                    transition={{ delay: 0.4 }}
                >
                    Foot<span className="text-gradient">Nova</span> AI
                </Motion.h1>

                <Motion.p
                    className="welcome__subtitle"
                    initial={{ opacity: 0 }}
                    animate={{ opacity: 1 }}
                    transition={{ delay: 0.6 }}
                >
                    {t('welcome.subtitle')}
                </Motion.p>

                {/* Dual Role Entry Cards */}
                <Motion.div
                    className="welcome__mode-grid"
                    initial={{ opacity: 0, y: 18 }}
                    animate={{ opacity: 1, y: 0 }}
                    transition={{ delay: 0.75, duration: 0.45 }}
                >
                    <button
                        type="button"
                        className="welcome__mode-card welcome__mode-card--player"
                        onClick={() => enterMode(MODE_PLAYER)}
                    >
                        <div className="welcome__mode-head">
                            <span className="welcome__mode-icon welcome__mode-icon--player">
                                <HiUser />
                            </span>
                            <span className="welcome__mode-tag">
                                {zh ? '个人表现 · 8点高精度标定' : 'Individual · 8-pt Calibration'}
                            </span>
                        </div>
                        <h2 className="welcome__mode-title">
                            {zh ? '球员个人版' : 'Player Mode'}
                        </h2>
                        <ul className="welcome__mode-list">
                            <li><HiCheckCircle /> {zh ? '跑动距离与最高冲刺速度' : 'Distance & peak sprint speed'}</li>
                            <li><HiCheckCircle /> {zh ? '个人跑位热图与选位评估' : 'Personal positioning & zone profile'}</li>
                            <li><HiCheckCircle /> {zh ? '每次触球与冲刺片段复盘' : 'Every touch & sprint clip review'}</li>
                        </ul>
                        <span className="welcome__mode-cta">
                            {zh ? '进入球员版' : 'Start as Player'} <HiArrowRight />
                        </span>
                    </button>

                    <button
                        type="button"
                        className="welcome__mode-card welcome__mode-card--coach"
                        onClick={() => enterMode(MODE_COACH)}
                    >
                        <div className="welcome__mode-head">
                            <span className="welcome__mode-icon welcome__mode-icon--coach">
                                <HiUsers />
                            </span>
                            <span className="welcome__mode-tag welcome__mode-tag--coach">
                                {zh ? '全队复盘 · 免选人免强制标点' : 'Team Review · No Player Pick'}
                            </span>
                        </div>
                        <h2 className="welcome__mode-title">
                            {zh ? '教练战术版' : 'Coach Mode'}
                        </h2>
                        <ul className="welcome__mode-list">
                            <li><HiCheckCircle /> {zh ? '两队 100% 控球与攻防三区' : '100% possession & pitch thirds'}</li>
                            <li><HiCheckCircle /> {zh ? '阵型紧凑度与防线高度' : 'Team compactness & defensive line'}</li>
                            <li><HiCheckCircle /> {zh ? '战术片段连播 + 画板 + 训练建议' : 'Clip reels, board & training drills'}</li>
                        </ul>
                        <span className="welcome__mode-cta welcome__mode-cta--coach">
                            {zh ? '进入教练版' : 'Start as Coach'} <HiArrowRight />
                        </span>
                    </button>
                </Motion.div>

                <AnimatePresence>
                    {recents.length > 0 && (
                        <Motion.div
                            className="welcome__recents"
                            initial={{ opacity: 0, y: 20 }}
                            animate={{ opacity: 1, y: 0 }}
                            exit={{ opacity: 0, y: 10 }}
                            transition={{ delay: 1.5 }}
                        >
                            <div className="welcome__recents-header">
                                <span><HiClock /> {t('welcome.recentMatches')}</span>
                                <button
                                    className="welcome__recents-view-all"
                                    onClick={() => navigate('/sessions')}
                                >
                                    {lang === 'zh' ? '查看全部 →' : 'View all →'}
                                </button>
                            </div>
                            <ul className="welcome__recents-list">
                                {recents.map((r) => {
                                    const stage = sessionStage(sessionMeta[r.id]);
                                    const isOpening = openingId === r.id;
                                    const enterMode = (mode) => {
        saveMode(mode);
        navigate(`/upload?mode=${encodeURIComponent(mode)}`, { state: { mode } });
    };

    const zh = lang === 'zh';

    return (
                                        <li
                                            key={r.id}
                                            className={`welcome__recent-item${isOpening ? ' is-opening' : ''}`}
                                            onClick={() => !isOpening && handleOpenRecent(r.id)}
                                        >
                                            <span className="welcome__recent-name" title={r.fileName}>
                                                {r.fileName}
                                            </span>
                                            <span className="welcome__recent-time">
                                                {formatRelative(r.addedAt)}
                                            </span>
                                            {/* Status badge — shows once live data arrives */}
                                            {stage && !isOpening && (
                                                <span className={`welcome__recent-badge ${stage.cls}`}>
                                                    {stage.label}
                                                </span>
                                            )}
                                            {isOpening && (
                                                <span className="welcome__recent-spinner" />
                                            )}
                                            <button
                                                className="welcome__recent-remove"
                                                onClick={(e) => handleRemoveRecent(e, r.id)}
                                                aria-label={t('welcome.removeFromRecent')}
                                                title={t('welcome.removeFromRecent')}
                                            >
                                                <HiXMark />
                                            </button>
                                        </li>
                                    );
                                })}
                            </ul>
                        </Motion.div>
                    )}
                </AnimatePresence>
            </Motion.div>
        </div>
    );
}
