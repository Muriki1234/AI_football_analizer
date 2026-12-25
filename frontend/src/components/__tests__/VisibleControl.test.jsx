import { cleanup, render } from '@testing-library/react';
import { afterEach, expect, it, vi } from 'vitest';
import DataAnalysisPanel from '../DataAnalysisPanel';

vi.mock('../../i18n/LanguageContext', () => ({
    useLanguage: () => ({ lang: 'zh', t: key => key }),
}));
vi.unmock('react-icons/hi2');
vi.mock('recharts', () => {
    const Box = ({ children }) => <div>{children}</div>;
    return Object.fromEntries(['BarChart', 'Bar', 'XAxis', 'YAxis', 'Tooltip',
        'ResponsiveContainer', 'Cell', 'PieChart', 'Pie'].map(name => [name, Box]));
});
afterEach(cleanup);

it('normalizes two-team possession to 100% without unknown slice even when player had no touches', () => {
    const overall = { control_method: 'visible_control', possession_seconds: 0,
        team1_possession_pct: 57, team2_possession_pct: 38, neutral_possession_pct: 5 };
    const view = render(<DataAnalysisPanel playerSummary={{ overall }} />);
    expect(view.container.querySelector('.poss-row')).not.toBeNull();
    expect(view.container.textContent).not.toContain('未判定');
    expect(view.container.textContent).toContain('60.0%');
    expect(view.container.textContent).toContain('40.0%');
});

it('always displays normalized 2-team possession split regardless of coverage level', () => {
    const overall = { control_method: 'team_continuity', team1_possession_pct: 37.7,
        team2_possession_pct: 33.4, neutral_possession_pct: 28.9, control_coverage_pct: 71.1 };
    const view = render(<DataAnalysisPanel playerSummary={{ overall }} />);
    expect(view.container.querySelector('.poss-row')).not.toBeNull();
    expect(view.container.querySelector('.poss-bar')).not.toBeNull();
    expect(view.container.textContent).toContain('53.0%');
    expect(view.container.textContent).toContain('47.0%');
});

it('shows unavailable notice only when neither team has possession data', () => {
    const overall = { control_method: 'team_continuity', team1_possession_pct: 0,
        team2_possession_pct: 0, neutral_possession_pct: 0 };
    const view = render(<DataAnalysisPanel playerSummary={{ overall }} />);
    expect(view.container.querySelector('.poss-row')).toBeNull();
    expect(view.container.textContent).toContain('暂无有效控球数据');
});
