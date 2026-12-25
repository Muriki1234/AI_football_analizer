import { useEffect, useMemo, useRef, useState } from 'react';
import {
    HiBolt,
    HiArrowTrendingUp,
    HiArrowsUpDown,
    HiGlobeAlt,
    HiForward,
    HiUserCircle,
    HiPlay,
    HiStop,
    HiFilm,
    HiMapPin,
    HiSparkles,
    HiArrowRight,
} from 'react-icons/hi2';
import { localizedMessage } from '../i18n/messages';
import './PlayerWorkspacePanel.css';

const formatClock = (sec) => {
    const s = Math.max(0, Math.floor(Number(sec) || 0));
    const m = Math.floor(s / 60);
    const r = String(s % 60).padStart(2, '0');
    return `${m}:${r}`;
};

const numberOrNull = (value) => {
    if (value === null || value === undefined || value === '') return null;
    const n = Number(value);
    return Number.isFinite(n) ? n : null;
};

const formatMetric = (value, unit = '', decimals = 1, fallback = '-') => {
    const n = numberOrNull(value);
    return n === null ? fallback : `${n.toFixed(decimals)}${unit}`;
};

export default function PlayerWorkspacePanel({
    playerSummary,
    coachReview,
    videoRef,
    lang = 'zh',
    onPickPlayer,
}) {
    const zh = lang === 'zh';
    const [activeFilter, setActiveFilter] = useState('all');
    const [activeClipId, setActiveClipId] = useState(null);
    const [reelPlaying, setReelPlaying] = useState(false);
    const reelIndexRef = useRef(0);

    const raw = playerSummary?.overall || playerSummary || null;
    const profile = coachReview?.player_profile || null;
    const allClips = useMemo(
        () => (Array.isArray(coachReview?.coach_clips) ? coachReview.coach_clips : []),
        [coachReview],
    );
    const personalClips = useMemo(
        () => allClips.filter((c) => c.type === 'player_touch' || c.type === 'sprint_burst'),
        [allClips],
    );
    const filteredClips = useMemo(() => {
        if (activeFilter === 'all') return personalClips;
        return personalClips.filter((c) => c.type === activeFilter);
    }, [personalClips, activeFilter]);

    const touchesCount = profile?.touches_count ?? personalClips.filter((c) => c.type === 'player_touch').length;
    const sprintsCount = raw?.sprint_count ?? raw?.speed_telemetry?.sprint_count ?? profile?.sprints_count ?? null;

    const hasTrackedPlayer = Boolean(
        profile ||
        numberOrNull(raw?.total_distance_m) !== null ||
        numberOrNull(raw?.max_speed_kmh) !== null ||
        (numberOrNull(raw?.possession_seconds) || 0) > 0 ||
        personalClips.length > 0,
    );

    const seekToClip = (clip) => {
        if (!clip || !videoRef?.current) return;
        setActiveClipId(clip.id);
        videoRef.current.currentTime = Math.max(0, Number(clip.start_sec) || 0);
        videoRef.current.play().catch(() => {});
    };

    useEffect(() => {
        if (!reelPlaying || !videoRef?.current || filteredClips.length === 0) return undefined;
        const video = videoRef.current;

        const playIdx = (idx) => {
            if (idx >= filteredClips.length) {
                setReelPlaying(false);
                setActiveClipId(null);
                video.pause();
                return;
            }
            reelIndexRef.current = idx;
            const clip = filteredClips[idx];
            setActiveClipId(clip.id);
            video.currentTime = Math.max(0, Number(clip.start_sec) || 0);
            video.play().catch(() => {});
        };

        playIdx(0);

        const onTimeUpdate = () => {
            const cur = filteredClips[reelIndexRef.current];
            if (!cur) return;
            if (video.currentTime >= Number(cur.end_sec || cur.timestamp_sec + 4)) {
                playIdx(reelIndexRef.current + 1);
            }
        };

        video.addEventListener('timeupdate', onTimeUpdate);
        return () => {
            video.removeEventListener('timeupdate', onTimeUpdate);
        };
    }, [reelPlaying, filteredClips, videoRef]);

    if (!raw) {
        return (
            <p className="drawer__empty">
                {zh ? '正在等待个人分析数据…' : 'Waiting for player analytics…'}
            </p>
        );
    }

    if (!hasTrackedPlayer) {
        return (
            <div className="player-ws">
                <div className="player-ws__empty-card">
                    <span className="player-ws__empty-icon"><HiUserCircle /></span>
                    <h3>{zh ? '当前场次为全队战术分析' : 'This session is team-only'}</h3>
                    <p>
                        {zh
                            ? '当前场次尚未锁定单个球员。点击下方按钮锁定你自己，即可生成个人跑动、冲刺、跑位评估与触球复盘清单。'
                            : 'No individual player was tracked in this Coach Mode session. Lock onto yourself to unlock distance, sprint, positioning, and touch clips.'}
                    </p>
                    {onPickPlayer && (
                        <button type="button" className="btn btn-primary" onClick={onPickPlayer}>
                            {zh ? '锁定我自己（生成个人报告）' : 'Lock Onto Yourself'} <HiArrowRight />
                        </button>
                    )}
                </div>
            </div>
        );
    }

    const uncalibrated = raw.calibration_status === 'NEEDS_CALIBRATION';
    const isDistanceBlocked = uncalibrated || raw.total_distance_m === null || raw.analytics_contract?.total_distance_m === 'EXPLICITLY_UNAVAILABLE';
    const isSpeedBlocked = uncalibrated || raw.max_speed_kmh === null;
    const isSprintsBlocked = uncalibrated || raw.sprint_count === null || raw.analytics_contract?.sprints_count === 'EXPLICITLY_UNAVAILABLE';
    const cannotMeasure = zh ? '待标定' : 'N/A';

    const segments = uncalibrated ? [] : (playerSummary?.by_segment || []);
    const reasons = [...new Set([
        raw.max_speed_unavailable_reason,
        raw.sprints_unavailable_reason,
        raw.distance_unavailable_reason,
    ].filter(Boolean))];

    const maxSpeedVal = numberOrNull(raw.max_speed_kmh);
    const avgSpeedVal = numberOrNull(raw.avg_speed_kmh);
    const maxBarRef = Math.max(20, maxSpeedVal || 0, avgSpeedVal || 0);

    return (
        <div className="player-ws">
            {/* 1. Core Personal Match Stats */}
            <div className="player-ws__card">
                <div className="player-ws__head">
                    <span className="player-ws__title">
                        <HiUserCircle /> {zh ? '个人赛后核心数据' : 'Personal Match Card'}
                    </span>
                    {raw.jersey_number != null && (
                        <span className="player-ws__jersey">#{raw.jersey_number}</span>
                    )}
                </div>
                <div className="player-ws__kpi-grid">
                    <div className="player-ws__kpi">
                        <span className="player-ws__kpi-label"><HiArrowsUpDown /> {zh ? '跑动距离' : 'Distance'}</span>
                        <strong className="player-ws__kpi-val">
                            {isDistanceBlocked ? cannotMeasure : formatMetric(raw.total_distance_m, ' m', 0, cannotMeasure)}
                        </strong>
                    </div>
                    <div className="player-ws__kpi">
                        <span className="player-ws__kpi-label"><HiBolt /> {zh ? '最高冲刺' : 'Max Sprint'}</span>
                        <strong className="player-ws__kpi-val player-ws__kpi-val--amber">
                            {isSpeedBlocked ? cannotMeasure : formatMetric(raw.max_speed_kmh, ' km/h', 1, cannotMeasure)}
                        </strong>
                    </div>
                    <div className="player-ws__kpi">
                        <span className="player-ws__kpi-label"><HiArrowTrendingUp /> {zh ? '平均速度' : 'Avg Speed'}</span>
                        <strong className="player-ws__kpi-val">
                            {isSpeedBlocked ? cannotMeasure : formatMetric(raw.avg_speed_kmh, ' km/h', 1, cannotMeasure)}
                        </strong>
                    </div>
                    <div className="player-ws__kpi">
                        <span className="player-ws__kpi-label"><HiGlobeAlt /> {zh ? '持球时间' : 'On-Ball Time'}</span>
                        <strong className="player-ws__kpi-val player-ws__kpi-val--emerald">
                            {formatMetric(raw.possession_seconds, ' s', 1, '0.0 s')}
                        </strong>
                    </div>
                    <div className="player-ws__kpi">
                        <span className="player-ws__kpi-label"><HiFilm /> {zh ? '触球回合' : 'Touches'}</span>
                        <strong className="player-ws__kpi-val">{touchesCount}</strong>
                    </div>
                    <div className="player-ws__kpi">
                        <span className="player-ws__kpi-label"><HiForward /> {zh ? '冲刺次数' : 'Sprints'}</span>
                        <strong className="player-ws__kpi-val">
                            {isSprintsBlocked ? '-' : (sprintsCount ?? '-')}
                        </strong>
                    </div>
                </div>
                {reasons.map((reason, idx) => (
                    <p key={idx} className="player-ws__note">
                        {localizedMessage(reason, lang, zh ? '标定或追踪证据不足，部分米制指标已保护性屏蔽。' : 'Limited calibration/tracking evidence for metric distance/speed.')}
                    </p>
                ))}
            </div>

            {/* 2. Positioning & Zone Profile */}
            {profile && (profile.thirds_pct || profile.channels_pct || (profile.positioning_feedback?.length > 0)) && (
                <div className="player-ws__card">
                    <div className="player-ws__head">
                        <span className="player-ws__title">
                            <HiMapPin /> {zh ? '个人跑位与活动热区' : 'Positioning & Zone Profile'}
                        </span>
                        {profile.avg_position_m && (
                            <span className="player-ws__meta">
                                {zh ? `重心 ${profile.avg_position_m[0]}m` : `Avg X ${profile.avg_position_m[0]}m`}
                            </span>
                        )}
                    </div>

                    {profile.thirds_pct && (
                        <div className="player-ws__bar-group">
                            <div className="player-ws__bar-label">
                                <span>{zh ? '纵向区域（后场 / 中场 / 前场）' : 'Pitch Thirds (Def / Mid / Att)'}</span>
                            </div>
                            <div className="player-ws__seg-bar">
                                <span style={{ width: `${profile.thirds_pct.defensive}%`, background: '#64748b' }} />
                                <span style={{ width: `${profile.thirds_pct.middle}%`, background: '#38bdf8' }} />
                                <span style={{ width: `${profile.thirds_pct.attacking}%`, background: '#22c55e' }} />
                            </div>
                            <div className="player-ws__seg-vals">
                                <span>{zh ? '后场' : 'Def'} {profile.thirds_pct.defensive}%</span>
                                <span>{zh ? '中场' : 'Mid'} {profile.thirds_pct.middle}%</span>
                                <span>{zh ? '前场' : 'Att'} {profile.thirds_pct.attacking}%</span>
                            </div>
                        </div>
                    )}

                    {profile.channels_pct && (
                        <div className="player-ws__bar-group">
                            <div className="player-ws__bar-label">
                                <span>{zh ? '横向走廊（左路 / 中路 / 右路）' : 'Channels (Left / Center / Right)'}</span>
                            </div>
                            <div className="player-ws__seg-bar">
                                <span style={{ width: `${profile.channels_pct.left}%`, background: '#a855f7' }} />
                                <span style={{ width: `${profile.channels_pct.center}%`, background: '#10b981' }} />
                                <span style={{ width: `${profile.channels_pct.right}%`, background: '#f59e0b' }} />
                            </div>
                            <div className="player-ws__seg-vals">
                                <span>{zh ? '左路' : 'L'} {profile.channels_pct.left}%</span>
                                <span>{zh ? '中路' : 'C'} {profile.channels_pct.center}%</span>
                                <span>{zh ? '右路' : 'R'} {profile.channels_pct.right}%</span>
                            </div>
                        </div>
                    )}

                    {Array.isArray(profile.positioning_feedback) && profile.positioning_feedback.length > 0 && (
                        <div className="player-ws__tips">
                            {profile.positioning_feedback.map((item, idx) => (
                                <div key={idx} className="player-ws__tip">
                                    <div className="player-ws__tip-title">
                                        <HiSparkles /> {zh ? item.title_zh : item.title_en}
                                    </div>
                                    <div className="player-ws__tip-desc">
                                        {zh ? item.tip_zh : item.tip_en}
                                    </div>
                                </div>
                            ))}
                        </div>
                    )}
                </div>
            )}

            {/* 3. Compact Speed & Period Comparison */}
            {!isSpeedBlocked && (avgSpeedVal !== null || maxSpeedVal !== null) && (
                <div className="player-ws__card">
                    <div className="player-ws__head">
                        <span className="player-ws__title">
                            <HiBolt /> {zh ? '速度与分半场表现' : 'Speed & Period Splits'}
                        </span>
                    </div>
                    <div className="player-ws__speed-bars">
                        {avgSpeedVal !== null && (
                            <div className="player-ws__speed-row">
                                <span>{zh ? '平均' : 'Avg'}</span>
                                <div className="player-ws__speed-track">
                                    <div style={{ width: `${Math.min(100, (avgSpeedVal / maxBarRef) * 100)}%`, background: '#60a5fa' }} />
                                </div>
                                <strong>{avgSpeedVal.toFixed(1)} km/h</strong>
                            </div>
                        )}
                        {maxSpeedVal !== null && (
                            <div className="player-ws__speed-row">
                                <span>{zh ? '最高' : 'Max'}</span>
                                <div className="player-ws__speed-track">
                                    <div style={{ width: `${Math.min(100, (maxSpeedVal / maxBarRef) * 100)}%`, background: '#f59e0b' }} />
                                </div>
                                <strong>{maxSpeedVal.toFixed(1)} km/h</strong>
                            </div>
                        )}
                    </div>
                    {segments.length > 0 && (
                        <table className="player-ws__table">
                            <thead>
                                <tr>
                                    <th>{zh ? '时段' : 'Period'}</th>
                                    <th>{zh ? '距离' : 'Dist'}</th>
                                    <th>{zh ? '均速' : 'Avg'}</th>
                                    <th>{zh ? '极速' : 'Max'}</th>
                                </tr>
                            </thead>
                            <tbody>
                                {segments.map((seg, i) => (
                                    <tr key={i}>
                                        <td>
                                            {({
                                                first_half: zh ? '上半场' : '1st Half',
                                                second_half: zh ? '下半场' : '2nd Half',
                                                full_match: zh ? '全场' : 'Full',
                                                match: zh ? '比赛' : 'Match',
                                            })[seg.segment_type] || `${zh ? '片段' : 'Seg'} ${i + 1}`}
                                        </td>
                                        <td>{formatMetric(seg.total_distance_m, 'm', 0, '-')}</td>
                                        <td>{formatMetric(seg.avg_speed_kmh, '', 1, '-')}</td>
                                        <td>{formatMetric(seg.max_speed_kmh, '', 1, '-')}</td>
                                    </tr>
                                ))}
                            </tbody>
                        </table>
                    )}
                </div>
            )}

            {/* 4. Personal Touch & Sprint Clips + Highlight Reel */}
            <div className="player-ws__card">
                <div className="player-ws__head">
                    <span className="player-ws__title">
                        <HiFilm /> {zh ? '我的触球与冲刺复盘' : 'My Touches & Sprints'}
                    </span>
                    {filteredClips.length > 0 && (
                        <button
                            type="button"
                            className={`player-ws__reel-btn ${reelPlaying ? 'is-playing' : ''}`}
                            onClick={() => setReelPlaying((v) => !v)}
                        >
                            {reelPlaying ? <HiStop /> : <HiPlay />}
                            {reelPlaying
                                ? (zh ? '停止连播' : 'Stop Reel')
                                : (zh ? `个人高光连播 (${filteredClips.length})` : `Play My Reel (${filteredClips.length})`)}
                        </button>
                    )}
                </div>

                {personalClips.length > 0 ? (
                    <>
                        <div className="player-ws__filters">
                            {[
                                { key: 'all', label: zh ? '全部' : 'All', count: personalClips.length },
                                { key: 'player_touch', label: zh ? '触球' : 'Touches', count: personalClips.filter((c) => c.type === 'player_touch').length },
                                { key: 'sprint_burst', label: zh ? '冲刺' : 'Sprints', count: personalClips.filter((c) => c.type === 'sprint_burst').length },
                            ].map((item) => (
                                item.key === 'all' || item.count > 0 ? (
                                    <button
                                        key={item.key}
                                        type="button"
                                        className={`player-ws__pill ${activeFilter === item.key ? 'is-active' : ''}`}
                                        onClick={() => {
                                            setReelPlaying(false);
                                            setActiveFilter(item.key);
                                        }}
                                    >
                                        {item.label} <span>{item.count}</span>
                                    </button>
                                ) : null
                            ))}
                        </div>
                        <div className="player-ws__clips">
                            {filteredClips.map((clip) => (
                                <button
                                    key={clip.id}
                                    type="button"
                                    className={`player-ws__clip ${activeClipId === clip.id ? 'is-selected' : ''}`}
                                    onClick={() => {
                                        setReelPlaying(false);
                                        seekToClip(clip);
                                    }}
                                >
                                    <span className="player-ws__clip-icon" style={{ color: clip.type === 'sprint_burst' ? '#a855f7' : '#22c55e' }}>
                                        {clip.type === 'sprint_burst' ? <HiBolt /> : <HiUserCircle />}
                                    </span>
                                    <span className="player-ws__clip-body">
                                        <strong>{zh ? clip.title_zh : clip.title_en}</strong>
                                        <span>{zh ? clip.detail_zh : clip.detail_en}</span>
                                    </span>
                                    <span className="player-ws__clip-time">{formatClock(clip.timestamp_sec)}</span>
                                </button>
                            ))}
                        </div>
                    </>
                ) : (
                    <p className="player-ws__note">
                        {zh ? '本段未捕捉到明显触球或冲刺片段，可拖动进度条查看你的完整跟拍画面。' : 'No touch or sprint clips flagged in this video segment.'}
                    </p>
                )}
            </div>
        </div>
    );
}
