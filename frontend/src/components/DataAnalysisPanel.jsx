import { localizedMessage } from '../i18n/messages';
import React from 'react';
import {
    BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer, Cell, PieChart, Pie
} from 'recharts';
import {
    HiBolt,
    HiArrowTrendingUp,
    HiArrowsUpDown,
    HiGlobeAlt,
    HiArrowPath,
    HiForward,
    HiVideoCamera,
    HiIdentification,
    HiExclamationTriangle,
    HiInformationCircle
} from 'react-icons/hi2';
import { useLanguage } from '../i18n/LanguageContext';

const StatRow = ({ icon, label, value, sub }) => (
    <div className="stat-row">
        <div className="stat-row__icon">{icon}</div>
        <div className="stat-row__main">
            <div className="stat-row__label">{label}</div>
            <div className="stat-row__value">
                {value}
                {sub && (
                    <span
                        className="stat-row__sub"
                        style={{
                            marginLeft: '6px',
                            fontSize: '0.72rem',
                            color: '#f59e0b',
                            background: 'rgba(245, 158, 11, 0.15)',
                            padding: '2px 5px',
                            borderRadius: '4px',
                            fontWeight: 600,
                            verticalAlign: 'middle',
                            display: 'inline-flex',
                            alignItems: 'center',
                            gap: '3px'
                        }}
                    >
                        <HiExclamationTriangle style={{ fontSize: '0.8rem' }} /> {sub}
                    </span>
                )}
            </div>
        </div>
    </div>
);

const numberOrNull = (value) => {
    if (value === undefined || value === null || value === '') return null;
    const n = Number(value);
    return Number.isFinite(n) ? n : null;
};

const formatMetric = (value, suffix = '', decimals = 1, unavailable = '-') => {
    const n = numberOrNull(value);
    if (n === null) return unavailable;
    return n.toFixed(decimals) + suffix;
};

const ChartTooltip = ({ active, payload, label, suffix = '', decimals = 1 }) => {
    if (!active || !payload || !payload.length) return null;
    return (
        <div className="chart-tooltip">
            <div className="chart-tooltip__label">{label}</div>
            {payload.map((entry, i) => {
                const val = (typeof entry.value === 'number')
                    ? entry.value.toFixed(decimals) + suffix
                    : entry.value;
                return (
                    <div key={i} className="chart-tooltip__row">
                        <span className="chart-tooltip__dot" style={{ background: entry.color || entry.fill }} />
                        {entry.name}
                        <strong>{val}</strong>
                    </div>
                );
            })}
        </div>
    );
};

const PossessionTooltip = ({ active, payload }) => {
    if (!active || !payload || !payload.length) return null;
    const item = payload[0];
    return (
        <div className="chart-tooltip" style={{ minWidth: 100 }}>
            <div className="chart-tooltip__row">
                <span className="chart-tooltip__dot" style={{ background: item.payload.fill }} />
                {item.name}
                <strong>{Number(item.value).toFixed(1)}%</strong>
            </div>
        </div>
    );
};

const PossessionBar = ({ team1, team2, t1Color, t2Color }) => {
    const t1 = Math.max(0, Math.min(100, team1 ?? 0));
    const t2 = Math.max(0, Math.min(100, team2 ?? 0));

    return (
        <div className="poss-bar">
            <div className="poss-bar__labels">
                <span>{t1.toFixed(1)}%</span>
                <span style={{ textAlign: 'right' }}>{t2.toFixed(1)}%</span>
            </div>
            <div className="poss-bar__track">
                <div className="poss-bar__fill poss-bar__fill--t1" style={{ width: `${t1}%`, background: t1Color || undefined }} />
                <div className="poss-bar__fill poss-bar__fill--t2" style={{ width: `${t2}%`, background: t2Color || undefined }} />
            </div>
        </div>
    );
};

export default function DataAnalysisPanel({ playerSummary }) {
    const { t, lang: language } = useLanguage();

    if (!playerSummary) {
        return <p className="drawer__empty">{t('dashboard.analytics.waitingStats')}</p>;
    }
    const raw = playerSummary.overall || playerSummary;
    const uncalibrated = raw.calibration_status === 'NEEDS_CALIBRATION';
    const estimates = (raw.by_target_segment || []).filter(seg =>
        seg.calibration_status === 'ASSISTED_ESTIMATE' && seg.analyzed_duration_s > 0);
    // Never carry uncalibrated totals into the calibrated portion of the match.
    const overall = uncalibrated ? {
        ...raw, total_distance_m: null, avg_speed_kmh: null, max_speed_kmh: null, sprint_count: null,
        ...(estimates.length ? { distance_unavailable_reason: null, max_speed_unavailable_reason: null,
            sprints_unavailable_reason: null } : {}),
    } : raw;
    const segments = uncalibrated ? estimates : (playerSummary.by_segment || []);

    const first = Number(overall.team1_possession_pct ?? 0);
    const second = Number(overall.team2_possession_pct ?? 0);
    const assigned = first + second;
    const t1 = assigned > 0 ? Math.round(1000 * first / assigned) / 10 : 0;
    const t2 = 100 - t1;
    const teamColors = overall.team_colors_hex || {};
    const t1Color = teamColors['1'] || '#3498db';
    const t2Color = teamColors['2'] || '#e74c3c';

    const possessionData = [
        { name: t('dashboard.analytics.team1'), value: t1, fill: t1Color },
        { name: t('dashboard.analytics.team2'), value: t2, fill: t2Color },
    ].filter((item) => item.value > 0);

    const cannotMeasure = language === 'zh' ? '无法可靠统计' : 'Unavailable';
    const speedData = [
        { name: language === 'zh' ? '平均速度' : 'Avg', value: numberOrNull(overall.avg_speed_kmh), fill: '#60a5fa' },
        { name: language === 'zh' ? '最高速度' : 'Max', value: numberOrNull(overall.max_speed_kmh), fill: '#f59e0b' },
    ].filter((item) => item.value !== null);

    const periodData = segments.map((seg, i) => ({
        name: ({
            first_half: language === 'zh' ? '上半场' : 'First half',
            second_half: language === 'zh' ? '下半场' : 'Second half',
            full_match: language === 'zh' ? '全场' : 'Full match',
            match: language === 'zh' ? '比赛' : 'Match',
        })[seg.segment_type] || `${language === 'zh' ? '片段' : 'Segment'} ${seg.target_segment ?? i + 1}`,
        analyzed: seg.calibration_status === 'ASSISTED_ESTIMATE' ? seg.analyzed_duration_s : null,
        distance: numberOrNull(seg.total_distance_m),
        avg: numberOrNull(seg.avg_speed_kmh),
        max: numberOrNull(seg.max_speed_kmh),
    }));
    const isSprintsBlocked = overall.sprint_count === null || overall.analytics_contract?.sprints_count === 'EXPLICITLY_UNAVAILABLE';
    const isDistanceBlocked = overall.total_distance_m === null || overall.analytics_contract?.total_distance_m === 'EXPLICITLY_UNAVAILABLE';
    const speedFlag = numberOrNull(overall.max_speed_kmh) !== null && (overall.speed_reliability === 'suspect' || Number(overall.max_speed_kmh) >= 37.5);
    const speedSub = overall.max_speed_kmh === null && overall.max_speed_unavailable_reason
        ? (language === 'zh' ? '已屏蔽' : 'Disabled')
        : (speedFlag ? (language === 'zh' ? '待校验' : 'Verify') : null);
    const sprintsSub = isSprintsBlocked && overall.sprints_unavailable_reason ? (language === 'zh' ? '已停用' : 'Disabled') : null;

    // Detect truncated tracking / distance anomaly
    const durationSec = Number(overall.duration_s || (segments[0]?.end_sec ? (segments[segments.length - 1].end_sec - segments[0].start_sec) : 0));
    const totalDist = Number(overall.total_distance_m ?? 0);
    const trackingCov = overall.tracking_coverage_pct !== undefined ? Number(overall.tracking_coverage_pct) : null;
    const distanceRate = durationSec > 0 ? (totalDist / (durationSec / 60.0)) : 999;
    const isDistanceTruncated = !isDistanceBlocked && (
        Boolean(overall.distance_unavailable_reason) ||
        (durationSec >= 180 && totalDist > 0 && totalDist < 200 && (distanceRate < 20.0 || durationSec >= 600))
    );
    const distanceSub = isDistanceBlocked && overall.distance_unavailable_reason
        ? (language === 'zh' ? '已停用' : 'Disabled')
        : (isDistanceTruncated ? (trackingCov !== null && trackingCov < 25 ? (language === 'zh' ? '片段不完整' : 'Partial') : (language === 'zh' ? '数值偏低' : 'Low')) : null);

    // A focal player's time on the ball says nothing about team coverage.
    const reported = numberOrNull(overall.control_coverage_pct);
    const coverage = Number.isFinite(assigned) && first >= 0 && second >= 0 && assigned <= 100.1
        ? Math.min(100, Math.max(0, Math.min(reported ?? assigned, assigned))) : 0;
    const isPossessionSparse = Boolean(overall.possession_unavailable_reason) || !assigned || coverage <= 90;

    return (
        <div className="drawer__section-body">
            {overall.video_confidence && (
                <div style={{
                    marginBottom: '12px',
                    padding: '8px 12px',
                    borderRadius: '6px',
                    background: overall.footage_quality_tier === 'TIER_5_SEVERELY_DEGRADED' ? 'rgba(239, 68, 68, 0.12)' : 'rgba(59, 130, 246, 0.10)',
                    border: `1px solid ${overall.footage_quality_tier === 'TIER_5_SEVERELY_DEGRADED' ? 'rgba(239, 68, 68, 0.3)' : 'rgba(59, 130, 246, 0.25)'}`,
                    display: 'flex',
                    alignItems: 'center',
                    justifyContent: 'space-between',
                    fontSize: '0.8rem',
                }}>
                    <span style={{ fontWeight: 600, color: overall.footage_quality_tier === 'TIER_5_SEVERELY_DEGRADED' ? '#f87171' : '#93c5fd', display: 'flex', alignItems: 'center', gap: '6px' }}>
                        <HiVideoCamera /> {language === 'zh' ? (overall.video_confidence.tier_label_zh || overall.footage_quality_tier) : (overall.video_confidence.tier_label_en || overall.footage_quality_tier)}
                    </span>
                    <span style={{ fontSize: '0.75rem', color: '#94a3b8' }}>
                        {t('dashboard.analytics.calibConfidence')}: {overall.video_confidence.overall_confidence_score?.toFixed(0)}{t('dashboard.analytics.points')}
                    </span>
                </div>
            )}
            {overall.jersey_number !== undefined && overall.jersey_number !== null && (
                <div style={{
                    marginBottom: '12px',
                    padding: '8px 12px',
                    borderRadius: '6px',
                    background: 'rgba(16, 185, 129, 0.12)',
                    border: '1px solid rgba(16, 185, 129, 0.3)',
                    display: 'flex',
                    alignItems: 'center',
                    justifyContent: 'space-between',
                    fontSize: '0.8rem',
                }}>
                    <span style={{ fontWeight: 600, color: '#34d399', display: 'flex', alignItems: 'center', gap: '6px' }}>
                        <HiIdentification /> {t('dashboard.analytics.jerseyNumber')}: #{overall.jersey_number}
                    </span>
                    <span style={{ fontSize: '0.75rem', color: '#94a3b8' }}>
                        {t('dashboard.analytics.confidence')}: {overall.jersey_confidence ? `${Math.round(overall.jersey_confidence * 100)}%` : t('dashboard.analytics.confirmed')}
                    </span>
                </div>
            )}
            <div className="stat-grid">
                <StatRow icon={<HiBolt />} label={t('dashboard.analytics.maxSpeed')} value={formatMetric(overall.max_speed_kmh, ' km/h', 1, cannotMeasure)} sub={speedSub} />
                <StatRow icon={<HiArrowTrendingUp />} label={t('dashboard.analytics.avgSpeed')} value={formatMetric(overall.avg_speed_kmh, ' km/h', 1, cannotMeasure)} />
                <StatRow icon={<HiArrowsUpDown />} label={t('dashboard.analytics.distance')} value={isDistanceBlocked ? cannotMeasure : formatMetric(overall.total_distance_m, ' m', 0, cannotMeasure)} sub={distanceSub} />
                <StatRow icon={<HiGlobeAlt />} label={t('dashboard.analytics.possessionSec')} value={formatMetric(overall.possession_seconds, ' s')} />
                <StatRow icon={<HiArrowPath />} label={t('dashboard.analytics.switches')} value={overall.possession_switches ?? '-'} />
                <StatRow icon={<HiForward />} label={t('dashboard.analytics.sprints')} value={isSprintsBlocked ? '-' : (overall.sprint_count ?? overall.speed_telemetry?.sprint_count ?? '-')} sub={sprintsSub} />
            </div>
            {[...new Set([
                overall.max_speed_unavailable_reason,
                overall.sprints_unavailable_reason,
                overall.distance_unavailable_reason,
            ].filter(Boolean))].map((reason, idx) => (
                <p key={idx} className="drawer__note" style={{ color: '#f87171', borderLeft: '3px solid #ef4444', display: 'flex', alignItems: 'center', gap: '6px' }}>
                    <HiInformationCircle /> {localizedMessage(reason, language, language === 'zh'
                        ? '追踪或标定证据不足，无法可靠测量。' : 'Insufficient tracking or calibration evidence for a reliable measurement.')}
                </p>
            ))}
            {isDistanceTruncated && !overall.distance_unavailable_reason && (
                <p className="drawer__note" style={{ color: '#fbbf24', borderLeft: '3px solid #f59e0b', display: 'flex', alignItems: 'center', gap: '6px' }}>
                    <HiInformationCircle /> {language === 'zh' ? `全场跑动数值偏低（当前仅记录到 ${totalDist}m），可能受低活动量或局部中断影响，已降级标注。` : `Low recorded distance (${totalDist}m), potentially due to low activity or occlusions.`}
                </p>
            )}
            {speedFlag && !overall.max_speed_unavailable_reason && (
                <p className="drawer__note" style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
                    <HiInformationCircle /> {language === 'zh' ? `峰值速度 (${overall.max_speed_kmh} km/h) 可能受镜头位移或追踪噪点影响，可靠度已降级标注。` : `Peak speed (${overall.max_speed_kmh} km/h) is flagged as likely tracking/camera noise.`}
                </p>
            )}

            <h4 className="drawer__subhead">{t('dashboard.analytics.speedKmh')}</h4>
            {speedData.length ? (
                <div className="chart-wrap" style={{ height: 140 }}>
                    <ResponsiveContainer width="100%" height="100%">
                        <BarChart data={speedData} margin={{ top: 8, right: 8, left: -16, bottom: 0 }}>
                            <XAxis dataKey="name" stroke="#94a3b8" fontSize={12} />
                            <YAxis stroke="#94a3b8" fontSize={11} />
                            <Tooltip content={(props) => <ChartTooltip {...props} suffix=" km/h" />} cursor={{ fill: 'rgba(255,255,255,0.04)' }} />
                            <Bar dataKey="value" radius={[6, 6, 0, 0]}>
                                {speedData.map((entry) => (
                                    <Cell key={entry.name} fill={entry.fill} />
                                ))}
                            </Bar>
                        </BarChart>
                    </ResponsiveContainer>
                </div>
            ) : <p className="drawer__note">{cannotMeasure}</p>}

            <h4 className="drawer__subhead">{overall.control_method === 'visible_control'
                ? (language === 'zh' ? '可见控球时间占比' : 'Visible control')
                : t('dashboard.analytics.teamPossession')}</h4>
            {isPossessionSparse && (
                <p className="drawer__note" style={{ color: '#fbbf24', borderLeft: '3px solid #f59e0b', margin: '4px 0 10px 0', display: 'flex', alignItems: 'center', gap: '6px' }}>
                    <HiExclamationTriangle /> {localizedMessage(overall.possession_unavailable_reason, language, language === 'zh' ? `可判断队伍的时长占 ${coverage.toFixed(1)}%。覆盖超过 90% 才比较两队控球比例。` : `Team assigned for ${coverage.toFixed(1)}% of play. More than 90% coverage is required to compare teams.`)}
                </p>
            )}
            {overall.pass_events_unavailable_reason && (
                <p className="drawer__note" style={{ color: '#fbbf24', borderLeft: '3px solid #f59e0b', margin: '4px 0 10px 0', display: 'flex', alignItems: 'center', gap: '6px' }}>
                    <HiInformationCircle /> {localizedMessage(overall.pass_events_unavailable_reason, language, language === 'zh' ? '证据不足，无法可靠判断传球。' : 'Insufficient evidence to identify passes reliably.')}
                </p>
            )}
            {!isPossessionSparse && <>
                <p className="drawer__note">{language === 'zh'
                    ? `仅比较可判定的 ${coverage.toFixed(1)}% 时段`
                    : `Shares within the ${coverage.toFixed(1)}% of play assigned to a team`}</p>
                <div className="poss-row">
                    <div className="chart-wrap chart-wrap--donut">
                        <ResponsiveContainer width="100%" height="100%">
                            <PieChart>
                                <Pie
                                    data={possessionData}
                                    innerRadius={32}
                                    outerRadius={56}
                                    paddingAngle={2}
                                    dataKey="value"
                                    stroke="none"
                                >
                                    {possessionData.map((entry, i) => (
                                        <Cell key={i} fill={entry.fill} />
                                    ))}
                                </Pie>
                                <Tooltip content={(props) => <PossessionTooltip {...props} />} />
                            </PieChart>
                        </ResponsiveContainer>
                    </div>
                    <div className="poss-row__legend">
                        <div><span className="poss-dot poss-dot--t1" style={t1Color ? { background: t1Color } : {}} /> {t('dashboard.analytics.team1')} <strong>{t1.toFixed(1)}%</strong></div>
                        <div><span className="poss-dot poss-dot--t2" style={t2Color ? { background: t2Color } : {}} /> {t('dashboard.analytics.team2')} <strong>{t2.toFixed(1)}%</strong></div>
                    </div>
                </div>
                <PossessionBar team1={t1} team2={t2} t1Color={t1Color} t2Color={t2Color} />
            </>}

            {periodData.length > 0 && (
                <>
                    <h4 className="drawer__subhead">{uncalibrated
                        ? (language === 'zh' ? '辅助标定片段估算' : 'Estimates for calibrated segments')
                        : t('dashboard.analytics.byPeriodDistance')}</h4>
                    <div className="chart-wrap" style={{ height: 140 }}>
                        <ResponsiveContainer width="100%" height="100%">
                            <BarChart data={periodData} margin={{ top: 8, right: 8, left: -16, bottom: 0 }}>
                                <XAxis dataKey="name" stroke="#94a3b8" fontSize={11} />
                                <YAxis stroke="#94a3b8" fontSize={11} />
                                <Tooltip content={(props) => <ChartTooltip {...props} suffix=" m" decimals={0} />} cursor={{ fill: 'rgba(255,255,255,0.04)' }} />
                                <Bar dataKey="distance" fill="#22d3ee" radius={[6, 6, 0, 0]} />
                            </BarChart>
                        </ResponsiveContainer>
                    </div>
                    <table className="seg-table">
                        <thead>
                            <tr><th>{t('dashboard.analytics.period')}</th><th>{t('dashboard.analytics.distance')}</th><th>{t('dashboard.analytics.avgSpeed')}</th><th>{t('dashboard.analytics.maxSpeed')}</th></tr>
                        </thead>
                        <tbody>
                            {periodData.map((seg, i) => (
                                <tr key={i}>
                                    <td>{seg.name}{seg.analyzed > 0 && <small style={{ display: 'block' }}>
                                        {language === 'zh' ? `本片段有效分析 ${seg.analyzed} 秒` : `${seg.analyzed} s analyzed in this segment`}
                                    </small>}</td>
                                    <td>{formatMetric(seg.distance, ' m', 0, cannotMeasure)}</td>
                                    <td>{formatMetric(seg.avg, ' km/h', 1, cannotMeasure)}</td>
                                    <td>{formatMetric(seg.max, ' km/h', 1, cannotMeasure)}</td>
                                </tr>
                            ))}
                        </tbody>
                    </table>
                </>
            )}
        </div>
    );
}
