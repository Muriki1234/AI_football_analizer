import React from 'react';
import { render, screen, cleanup } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';
import DataAnalysisPanel from '../DataAnalysisPanel';

vi.mock('../../i18n/LanguageContext', () => ({
    useLanguage: () => ({ lang: 'zh', t: (key) => key }),
}));
vi.mock('react-icons/hi2', () => Object.fromEntries([
    'HiBolt', 'HiArrowTrendingUp', 'HiArrowsUpDown', 'HiGlobeAlt', 'HiArrowPath',
    'HiForward', 'HiVideoCamera', 'HiIdentification', 'HiExclamationTriangle', 'HiInformationCircle',
].map((name) => [name, () => null])));
vi.mock('recharts', () => {
    const Box = ({ children }) => <div>{children}</div>;
    return Object.fromEntries(['BarChart', 'Bar', 'XAxis', 'YAxis', 'Tooltip',
        'ResponsiveContainer', 'Cell', 'PieChart', 'Pie'].map((name) => [name, Box]));
});
afterEach(cleanup);

describe('analytics availability', () => {
    it('hides unavailable running charts and normalizes team possession without neutral slice', () => {
        const { container } = render(<DataAnalysisPanel playerSummary={{ overall: {
            team1_possession_pct: 3.4, team2_possession_pct: 4.4, neutral_possession_pct: 92.2,
            duration_s: 51.3, max_speed_kmh: null, avg_speed_kmh: null,
            total_distance_m: null, sprint_count: null,
        } }} />);
        expect(container.querySelector('.poss-row')).not.toBeNull();
        expect(container.querySelector('.poss-bar')).not.toBeNull();
        expect(screen.getAllByText('无法可靠统计').length).toBeGreaterThan(2);
        expect(container.textContent).not.toContain('92.2%');
        expect(container.textContent).not.toContain('0.0 km/h');
        expect(container.textContent).toContain('43.6%');
        expect(container.textContent).toContain('56.4%');
    });

    it('does not confuse zero personal possession with missing team coverage or genuine zero speed', () => {
        const { container } = render(<DataAnalysisPanel playerSummary={{ overall: {
            team1_possession_pct: 50, team2_possession_pct: 45, neutral_possession_pct: 5,
            possession_seconds: 0, duration_s: 60,
            max_speed_kmh: 0, avg_speed_kmh: 0, total_distance_m: 0, sprint_count: 0,
        } }} />);
        expect(container.querySelector('.poss-row')).not.toBeNull();
        expect(screen.getAllByText('0.0 km/h')).toHaveLength(2);
    });

    it('suppresses stale nonzero measurements when calibration is explicitly missing', () => {
        const { container } = render(<DataAnalysisPanel playerSummary={{ overall: {
            calibration_status: 'NEEDS_CALIBRATION', max_speed_kmh: 23,
            avg_speed_kmh: 7, total_distance_m: 123, sprint_count: 3,
        } }} />);
        expect(container.textContent).not.toContain('23.0 km/h');
        expect(container.textContent).not.toContain('123 m');
    });

    it('shows assisted segment duration without carrying over old missing-coordinate warnings or period totals', () => {
        const { container } = render(<DataAnalysisPanel playerSummary={{ overall: {
            calibration_status: 'NEEDS_CALIBRATION', calibration_note: '仅估算有效片段',
            sprints_unavailable_reason: '旧的缺少坐标提示',
            by_target_segment: [{ target_segment: 1, start_sec: 0, end_sec: 10,
                analyzed_duration_s: 5.2, calibration_status: 'ASSISTED_ESTIMATE',
                total_distance_m: 8, avg_speed_kmh: 5.4, max_speed_kmh: 13.2 }],
        }, by_segment: [{segment_type:'stale_match', total_distance_m: 1234}] }} />);
        expect(container.textContent).toContain('本片段有效分析 5.2 秒');
        expect(container.textContent).toContain('8 m');
        expect(container.textContent).not.toContain('旧的缺少坐标提示');
        expect(container.textContent).not.toContain('stale match');
    });
});
