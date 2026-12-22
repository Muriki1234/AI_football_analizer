import React, { useState } from 'react';
import PropTypes from 'prop-types';
import {
  HiChartBar,
  HiShieldCheck,
  HiArrowsPointingIn,
  HiPlayCircle,
  HiInformationCircle,
} from 'react-icons/hi2';
import './PitchZoneAnalysisPanel.css';

// 20-Zone Juego de Posición Grid Definition: 4 Rows x 5 Columns
// Rows (top to bottom: Opponent Goal -> Own Goal):
// 1. Penalty Box (攻方大禁区)
// 2. Attacking Third (前场进攻三区, 含 Zone 14)
// 3. Middle Third (中场控制三区)
// 4. Defensive Third (后场防守三区)
const PITCH_ROWS = [
  {
    id: 'box',
    label: '禁区',
    zones: [
      { id: 'box_lf', name: '左禁角', en: 'Left corner' },
      { id: 'box_lhs', name: '左肋禁区', en: 'Left channel', isHalfSpace: true },
      { id: 'box_c', name: '禁区核心', en: 'Central box' },
      { id: 'box_rhs', name: '右肋禁区', en: 'Right channel', isHalfSpace: true },
      { id: 'box_rf', name: '右禁角', en: 'Right corner' },
    ],
  },
  {
    id: 'att',
    label: '前场三区',
    zones: [
      { id: 'att_lf', name: '左前翼', en: 'Left wing' },
      { id: 'att_lhs', name: '左半空间', en: 'Left half-space', isHalfSpace: true },
      { id: 'zone_14', name: '14号位 (弧顶)', en: 'Zone 14', isZone14: true },
      { id: 'att_rhs', name: '右半空间', en: 'Right half-space', isHalfSpace: true },
      { id: 'att_rf', name: '右前翼', en: 'Right wing' },
    ],
  },
  {
    id: 'mid',
    label: '中场三区',
    zones: [
      { id: 'mid_lf', name: '左边中', en: 'Left midfield' },
      { id: 'mid_lhs', name: '左半中场', en: 'Left inside', isHalfSpace: true },
      { id: 'mid_c', name: '中场中枢', en: 'Central midfield' },
      { id: 'mid_rhs', name: '右半中场', en: 'Right inside', isHalfSpace: true },
      { id: 'mid_rf', name: '右边中', en: 'Right midfield' },
    ],
  },
  {
    id: 'def',
    label: '后场三区',
    zones: [
      { id: 'def_lf', name: '左后卫', en: 'Left back' },
      { id: 'def_lhs', name: '左肋防区', en: 'Left channel', isHalfSpace: true },
      { id: 'def_c', name: '后防中枢', en: 'Centre back' },
      { id: 'def_rhs', name: '右肋防区', en: 'Right channel', isHalfSpace: true },
      { id: 'def_rf', name: '右后卫', en: 'Right back' },
    ],
  },
];

export default function PitchZoneAnalysisPanel({ onSeekTimestamp, zoneStats, lang = "zh" }) {
  const zh = lang === 'zh';
  const [hoveredZone, setHoveredZone] = useState(null);

  const handleSeek = (timeStr) => {
    if (!onSeekTimestamp) return;
    const match = timeStr.match(/(\d{2}):(\d{2})/);
    if (match) {
      const sec = parseInt(match[1], 10) * 60 + parseInt(match[2], 10);
      onSeekTimestamp(sec);
    }
  };

  const halfSpacePct = zoneStats?.halfspace_pct ?? zoneStats?.halfSpaceOccupancyPct;
  const zone14Entries = zoneStats?.zone_14_samples ?? zoneStats?.zone14EntriesCount;
  const restDefenseStructure = zoneStats?.restDefenseStructure?.match(/^[0-9+ -]+/)?.[0]?.trim();
  const teamDepth = zoneStats?.teamDepthM ?? '—';
  const analystReportText = zoneStats?.reports?.[lang];

  return (
    <div className="pitch-zone-panel">
      {/* Panel Header */}
      <div className="pitch-zone-panel__header">
        <div className="pitch-zone-panel__title-group">
          <HiChartBar className="pitch-zone-panel__icon" />
          <div>
            <h3 className="pitch-zone-panel__title">{zh ? '20区空间战术雷达 (JDP 4×5)' : '20-zone spatial analysis (JDP 4×5)'}</h3>
            <p className="pitch-zone-panel__subtitle">{zh ? 'Juego de Posición 4纵深×5通道（含14号黄金位与双肋半空间）战术网格' : 'Four bands and five channels, including Zone 14 and both half-spaces'}</p>
          </div>
        </div>
        <span className="pitch-zone-panel__badge">{zh ? '专业分析' : 'Pro Analytics'}</span>
      </div>

      {/* 20-Zone Pitch Visual Grid */}
      <div className="pitch-grid-wrapper">
        <div className="pitch-grid-header">
          <span className="pitch-grid-header__label">
            {hoveredZone
              ? (zh ? '当前高亮: ' + hoveredZone.name : 'Selected: ' + hoveredZone.en) + (hoveredZone.pct == null ? '' : ' (' + hoveredZone.pct + '%)')
              : (zh ? '球场20分区热力网格 (攻方朝上)' : '20-zone pitch grid (attacking up)')}
          </span>
          <div className="pitch-grid-legend">
            <span className="pitch-grid-legend__dot" style={{ background: 'rgba(245, 158, 11, 0.8)' }} />
            <span>{zh ? '14号黄金位' : 'Zone 14'}</span>
            <span className="pitch-grid-legend__dot" style={{ background: 'rgba(0, 180, 216, 0.6)' }} />
            <span>{zh ? '半空间(肋部)' : 'Half-spaces'}</span>
          </div>
        </div>

        <div className="pitch-grid-board">
          {PITCH_ROWS.map((row) =>
            row.zones.map((z) => {
              const pct = zoneStats?.zonePcts?.[z.id] ?? null;
              let extraClass = '';
              if (z.isZone14) extraClass = 'pitch-grid-cell--zone14';
              else if (z.isHalfSpace) extraClass = 'pitch-grid-cell--halfspace';

              return (
                <div
                  key={z.id}
                  className={`pitch-grid-cell ${extraClass}`}
                  onMouseEnter={() => setHoveredZone({ ...z, pct })}
                  onMouseLeave={() => setHoveredZone(null)}
                >
                  <span className="pitch-grid-cell__name">{zh ? z.name : z.en}</span>
                  <span className="pitch-grid-cell__pct">{pct == null ? "—" : pct + "%"}</span>
                </div>
              );
            })
          )}
        </div>
      </div>

      {/* KPI Metric Cards */}
      <div className="pitch-metrics-grid">
        <div className="pitch-metric-card">
          <div className="pitch-metric-card__header">
            <span className="pitch-metric-card__label">{zh ? '半空间利用率' : 'Half-space occupancy'}</span>
            <HiInformationCircle style={{ color: 'var(--color-text-muted)' }} />
          </div>
          <div className="pitch-metric-card__val pitch-metric-card__val--accent">{halfSpacePct == null ? "—" : halfSpacePct + "%"}</div>
          <span className="pitch-metric-card__sub">{zh ? '左右肋部' : 'Left and right channels'}</span>
        </div>

        <div className="pitch-metric-card">
          <div className="pitch-metric-card__header">
            <span className="pitch-metric-card__label">{zh ? '14号位样本数' : 'Zone 14 samples'}</span>
            <HiInformationCircle style={{ color: 'var(--color-text-muted)' }} />
          </div>
          <div className="pitch-metric-card__val pitch-metric-card__val--warning">{zone14Entries == null ? '—' : zone14Entries + (zh ? ' 次' : '')}</div>
          <span className="pitch-metric-card__sub">{zh ? '大禁区弧顶' : 'Outside the penalty area'}</span>
        </div>

        <div className="pitch-metric-card">
          <div className="pitch-metric-card__header">
            <span className="pitch-metric-card__label">{zh ? '防守防反结构' : 'Rest defence'}</span>
            <HiShieldCheck style={{ color: 'var(--color-accent)' }} />
          </div>
          <div className="pitch-metric-card__val">{zh ? (zoneStats?.restDefenseStructure ?? '—') : (restDefenseStructure || '—')}</div>
          <span className="pitch-metric-card__sub">{zh ? '防守结构' : 'Defensive structure'}</span>
        </div>

        <div className="pitch-metric-card">
          <div className="pitch-metric-card__header">
            <span className="pitch-metric-card__label">{zh ? '纵向紧凑度' : 'Team depth'}</span>
            <HiArrowsPointingIn style={{ color: 'var(--color-text-muted)' }} />
          </div>
          <div className="pitch-metric-card__val">{teamDepth}</div>
          <span className="pitch-metric-card__sub">{zh ? '全队纵深防守间距' : 'Vertical spacing'}</span>
        </div>
      </div>

      {/* Professional Tactical Analyst Report */}
      {analystReportText && <div className="pitch-analyst-section">
        <div className="pitch-analyst-section__title">
          <HiChartBar />
          <span>{zh ? '战术分析师客观复盘' : 'Tactical review'}</span>
        </div>
        <p className="pitch-analyst-section__text">
          {analystReportText.split(/(\[\d{2}:\d{2}\])/g).map((part, i) => {
            if (/\[\d{2}:\d{2}\]/.test(part)) {
              return (
                <button
                  key={i}
                  className="pitch-timestamp-btn"
                  onClick={() => handleSeek(part)}
                  title={(zh ? '点击跳转至 ' : 'Jump to ') + part}
                >
                  <HiPlayCircle />
                  {part}
                </button>
              );
            }
            return part;
          })}
        </p>
      </div>}
    </div>
  );
}

PitchZoneAnalysisPanel.propTypes = {
  onSeekTimestamp: PropTypes.func,
  lang: PropTypes.oneOf(['en', 'zh']),
  zoneStats: PropTypes.shape({
    reports: PropTypes.objectOf(PropTypes.string),
    halfSpaceOccupancyPct: PropTypes.number,
    zone14EntriesCount: PropTypes.number,
    restDefenseStructure: PropTypes.string,
    teamDepthM: PropTypes.string,
    zonePcts: PropTypes.objectOf(PropTypes.number),
  }),
};
