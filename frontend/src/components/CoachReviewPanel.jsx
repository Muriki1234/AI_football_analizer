import { useEffect, useMemo, useRef, useState } from 'react';
import {
    HiPlay,
    HiStop,
    HiFilm,
    HiSquares2X2,
    HiClipboardDocumentCheck,
    HiArrowPath,
    HiBolt,
    HiFlag,
    HiUserCircle,
} from 'react-icons/hi2';
import './CoachReviewPanel.css';

const formatClock = (sec) => {
    const s = Math.max(0, Math.floor(Number(sec) || 0));
    const m = Math.floor(s / 60);
    const r = String(s % 60).padStart(2, '0');
    return `${m}:${r}`;
};

const CLIP_META = {
    all: { zh: '全部', en: 'All', icon: HiFilm, color: '#38bdf8' },
    turnover: { zh: '球权转换', en: 'Turnovers', icon: HiArrowPath, color: '#f59e0b' },
    player_touch: { zh: '球员触球', en: 'Touches', icon: HiUserCircle, color: '#22c55e' },
    box_entry: { zh: '禁区威胁', en: 'Box Entries', icon: HiFlag, color: '#ef4444' },
    sprint_burst: { zh: '高速冲刺', en: 'Sprints', icon: HiBolt, color: '#a855f7' },
};

export default function CoachReviewPanel({ overall = null, coachReview, teamColors = {}, videoRef, lang = 'zh' }) {
    const zh = lang === 'zh';
    const [activeFilter, setActiveFilter] = useState('all');
    const [activeClipId, setActiveClipId] = useState(null);
    const [reelPlaying, setReelPlaying] = useState(false);
    const reelIndexRef = useRef(0);

    const clips = useMemo(() => (Array.isArray(coachReview?.coach_clips) ? coachReview.coach_clips : []), [coachReview]);
    const teamShape = coachReview?.team_shape || null;
    const attackingZones = coachReview?.attacking_zones || null;
    const trainingFocus = useMemo(
        () => (Array.isArray(coachReview?.training_focus) ? coachReview.training_focus : []),
        [coachReview],
    );

    const filteredClips = useMemo(() => {
        if (activeFilter === 'all') return clips;
        return clips.filter((c) => c.type === activeFilter);
    }, [clips, activeFilter]);

    const counts = useMemo(() => {
        const map = { all: clips.length, turnover: 0, player_touch: 0, box_entry: 0, sprint_burst: 0 };
        for (const c of clips) {
            if (map[c.type] !== undefined) map[c.type] += 1;
        }
        return map;
    }, [clips]);

    const seekToClip = (clip) => {
        if (!clip || !videoRef?.current) return;
        setActiveClipId(clip.id);
        videoRef.current.currentTime = Math.max(0, Number(clip.start_sec) || 0);
        videoRef.current.play().catch(() => {});
    };

    // Sequential highlight-reel playback across filtered clips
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

    const first = Number(overall?.team1_possession_pct ?? 0);
    const second = Number(overall?.team2_possession_pct ?? 0);
    const assigned = first + second;
    const hasPossession = Number.isFinite(assigned) && assigned > 0;
    const t1Pct = hasPossession ? Math.round((1000 * first) / assigned) / 10 : 0;
    const t2Pct = hasPossession ? Math.round((1000 - t1Pct * 10)) / 10 : 0;
    const switches = overall?.possession_switches ?? null;

    if (!hasPossession && (!coachReview || (!clips.length && !teamShape && !trainingFocus.length))) {
        return null;
    }

    const t1Color = teamColors['1'] || '#3498db';
    const t2Color = teamColors['2'] || '#e74c3c';

    return (
        <div className="coach-panel">
            {/* 0. Clean 2-Team 100% Possession & Turnovers Card */}
            {hasPossession && (
                <div className="coach-card">
                    <div className="coach-card__head">
                        <span className="coach-card__title">
                            <HiArrowPath /> {zh ? '两队控球率（100% 归一化）' : 'Team Possession (100%)'}
                        </span>
                        {switches !== null && (
                            <span className="coach-badge">
                                {zh ? `球权转换 ${switches}` : `${switches} Turnovers`}
                            </span>
                        )}
                    </div>
                    <div className="coach-poss-row">
                        <span className="coach-poss-side">
                            <span className="coach-dot" style={{ background: t1Color }} />
                            {zh ? '一队' : 'Team 1'} <strong>{t1Pct.toFixed(1)}%</strong>
                        </span>
                        <span className="coach-poss-side">
                            <strong>{t2Pct.toFixed(1)}%</strong> {zh ? '二队' : 'Team 2'}
                            <span className="coach-dot" style={{ background: t2Color }} />
                        </span>
                    </div>
                    <div className="coach-poss-bar">
                        <span style={{ width: `${t1Pct}%`, background: t1Color }} />
                        <span style={{ width: `${t2Pct}%`, background: t2Color }} />
                    </div>
                </div>
            )}

            {/* 1. Auto-Tagged Coach Review Clips */}
            {clips.length > 0 && (
                <div className="coach-card">
                    <div className="coach-card__head">
                        <span className="coach-card__title">
                            <HiFilm /> {zh ? '教练战术片段清单' : 'Coach Review Clips'}
                        </span>
                        <button
                            type="button"
                            className={`coach-reel-btn ${reelPlaying ? 'is-playing' : ''}`}
                            onClick={() => setReelPlaying((v) => !v)}
                            disabled={filteredClips.length === 0}
                        >
                            {reelPlaying ? <HiStop /> : <HiPlay />}
                            {reelPlaying
                                ? (zh ? '停止连播' : 'Stop Reel')
                                : (zh ? `连播 (${filteredClips.length})` : `Play Reel (${filteredClips.length})`)}
                        </button>
                    </div>

                    <div className="coach-filters">
                        {Object.entries(CLIP_META).map(([key, meta]) => {
                            if (key !== 'all' && !counts[key]) return null;
                            return (
                                <button
                                    key={key}
                                    type="button"
                                    className={`coach-filter-pill ${activeFilter === key ? 'is-active' : ''}`}
                                    onClick={() => {
                                        setReelPlaying(false);
                                        setActiveFilter(key);
                                    }}
                                >
                                    {zh ? meta.zh : meta.en}
                                    <span className="coach-filter-pill__count">{counts[key]}</span>
                                </button>
                            );
                        })}
                    </div>

                    <div className="coach-clip-list">
                        {filteredClips.map((clip) => {
                            const meta = CLIP_META[clip.type] || CLIP_META.all;
                            const Icon = meta.icon;
                            const isSelected = activeClipId === clip.id;
                            return (
                                <button
                                    key={clip.id}
                                    type="button"
                                    className={`coach-clip-item ${isSelected ? 'is-selected' : ''}`}
                                    onClick={() => {
                                        setReelPlaying(false);
                                        seekToClip(clip);
                                    }}
                                >
                                    <span className="coach-clip-item__icon" style={{ color: meta.color }}>
                                        <Icon />
                                    </span>
                                    <span className="coach-clip-item__body">
                                        <span className="coach-clip-item__title">
                                            {zh ? clip.title_zh : clip.title_en}
                                        </span>
                                        <span className="coach-clip-item__detail">
                                            {zh ? clip.detail_zh : clip.detail_en}
                                        </span>
                                    </span>
                                    <span className="coach-clip-item__time">
                                        {formatClock(clip.timestamp_sec)}
                                    </span>
                                </button>
                            );
                        })}
                    </div>
                </div>
            )}

            {/* 2. Team Shape & Compactness + Attacking Channels */}
            {teamShape && (teamShape.team1 || teamShape.team2) && (
                <div className="coach-card">
                    <div className="coach-card__head">
                        <span className="coach-card__title">
                            <HiSquares2X2 /> {zh ? '阵型紧凑度 & 防线高度' : 'Team Shape & Compactness'}
                        </span>
                    </div>
                    <div className="coach-shape-grid">
                        {[
                            { key: 'team1', label: zh ? '一队' : 'Team 1', color: t1Color },
                            { key: 'team2', label: zh ? '二队' : 'Team 2', color: t2Color },
                        ].map(({ key, label, color }) => {
                            const ts = teamShape[key];
                            if (!ts) return null;
                            const az = attackingZones?.[key];
                            const stretched = ts.compactness_length_m > 38;
                            return (
                                <div key={key} className="coach-shape-col" style={{ borderTopColor: color }}>
                                    <div className="coach-shape-col__head">
                                        <span className="coach-dot" style={{ background: color }} />
                                        <strong>{label}</strong>
                                        <span className="coach-badge">
                                            {zh ? ts.block_label_zh : ts.block_label_en}
                                        </span>
                                    </div>
                                    <div className="coach-shape-metrics">
                                        <div>
                                            <span>{zh ? '防线高度' : 'Def. Line'}</span>
                                            <strong>{ts.defensive_line_m} m</strong>
                                        </div>
                                        <div>
                                            <span>{zh ? '阵型纵深' : 'Length'}</span>
                                            <strong style={{ color: stretched ? '#fbbf24' : '#34d399' }}>
                                                {ts.compactness_length_m} m
                                            </strong>
                                        </div>
                                        <div>
                                            <span>{zh ? '阵型宽度' : 'Width'}</span>
                                            <strong>{ts.width_m} m</strong>
                                        </div>
                                    </div>
                                    {az?.thirds_pct && (
                                        <div className="coach-thirds">
                                            <span className="coach-thirds__label">
                                                {zh ? '后场 / 中场 / 前场控球' : 'Def / Mid / Final 3rd'}
                                            </span>
                                            <div className="coach-thirds__bar">
                                                <span style={{ width: `${az.thirds_pct.defensive}%`, background: '#64748b' }} />
                                                <span style={{ width: `${az.thirds_pct.middle}%`, background: '#38bdf8' }} />
                                                <span style={{ width: `${az.thirds_pct.attacking}%`, background: '#22c55e' }} />
                                            </div>
                                            <div className="coach-thirds__vals">
                                                <span>{az.thirds_pct.defensive}%</span>
                                                <span>{az.thirds_pct.middle}%</span>
                                                <span>{az.thirds_pct.attacking}%</span>
                                            </div>
                                        </div>
                                    )}
                                </div>
                            );
                        })}
                    </div>
                </div>
            )}

            {/* 3. Match -> Training Ground Action Items */}
            {trainingFocus.length > 0 && (
                <div className="coach-card">
                    <div className="coach-card__head">
                        <span className="coach-card__title">
                            <HiClipboardDocumentCheck /> {zh ? '下周训练课重点建议' : 'Next Training Focus'}
                        </span>
                    </div>
                    <div className="coach-drills">
                        {trainingFocus.map((item, idx) => (
                            <div key={idx} className="coach-drill-item">
                                <div className="coach-drill-item__title">
                                    {zh ? item.title_zh : item.title_en}
                                </div>
                                <div className="coach-drill-item__desc">
                                    {zh ? item.drill_zh : item.drill_en}
                                </div>
                            </div>
                        ))}
                    </div>
                </div>
            )}
        </div>
    );
}
