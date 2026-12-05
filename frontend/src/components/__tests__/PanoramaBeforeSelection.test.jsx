import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { MemoryRouter, Route, Routes, useLocation } from 'react-router-dom';
import { afterEach, expect, it, vi } from 'vitest';
import MultiSegmentConfig from '../../pages/MultiSegmentConfig';
import { analyzeFrame, getSession, preparePanorama } from '../../services/api';

vi.mock('../../i18n/LanguageContext', () => ({
    useLanguage: () => ({ lang: 'zh', t: key => key }),
}));
vi.mock('react-icons/hi2', () => ({
    HiArrowLeft: () => null, HiArrowRight: () => null,
    HiArrowPath: () => null, HiCheckCircle: () => null,
}));
vi.mock('../StepNav', () => ({ default: () => null }));
vi.mock('../../services/api', () => ({
    analyzeFrame: vi.fn(),
    getSession: vi.fn(),
    preparePanorama: vi.fn(),
}));
vi.mock('../PanoramaCalibration', () => ({
    default: ({ onApply }) => <button onClick={() => onApply({ forward: [], inverse: [] })}>Apply</button>,
}));

function DashboardState() {
    const { state } = useLocation();
    return <output>{JSON.stringify(state.preparedPanorama)}</output>;
}

function renderConfig() {
    getSession.mockResolvedValue({ status: 'uploaded', video_fps: 25, total_frames: 250 });
    analyzeFrame.mockResolvedValue({
        players_data: [{ bbox: [1, 2, 20, 34] }],
        annotated_frame_url: '/frame.jpg',
        image_dimensions: { width: 100, height: 100 },
    });
    return render(
        <MemoryRouter initialEntries={[{
            pathname: '/configure', search: '?sessionId=match',
            state: { matchPeriods: [{ start: 0, end: 10 }] },
        }]}>
            <Routes>
                <Route path="/configure" element={<MultiSegmentConfig />} />
                <Route path="/dashboard" element={<DashboardState />} />
            </Routes>
        </MemoryRouter>,
    );
}

afterEach(() => {
    cleanup();
    vi.clearAllMocks();
});

it('passes the confirmed panorama into analysis after player selection', async () => {
    const reference = { total: 250, transforms: {} };
    preparePanorama.mockResolvedValue({ preview: {}, reference });
    const { container } = renderConfig();
    await waitFor(() => expect(getSession).toHaveBeenCalledWith('match'));
    expect(analyzeFrame).not.toHaveBeenCalled();

    fireEvent.click(screen.getByText('生成球场全景'));
    const apply = await screen.findByText('Apply');
    expect(preparePanorama).toHaveBeenCalledWith('match', [[0, 10]]);
    expect(analyzeFrame).not.toHaveBeenCalled();
    fireEvent.click(apply);
    await waitFor(() => expect(analyzeFrame).toHaveBeenCalledTimes(8));

    for (const dot of container.querySelectorAll('.mseg__dot')) {
        fireEvent.click(dot);
        fireEvent.click(container.querySelector('.config-bbox'));
    }
    fireEvent.click(screen.getByText('config.startAnalysis'));
    expect(JSON.parse((await screen.findByRole('status')).textContent)).toEqual({
        reference, fit: { forward: [], inverse: [] },
    });
});

it('allows player selection if the panorama is unavailable', async () => {
    preparePanorama.mockResolvedValue({ unavailable: true });
    renderConfig();
    fireEvent.click(screen.getByText('生成球场全景'));
    await screen.findByText('暂时无法生成全景。可以继续选择球员。');
    expect(analyzeFrame).not.toHaveBeenCalled();
    fireEvent.click(screen.getByText('跳过，选择球员'));
    await screen.findByAltText('Segment 1 frame');
    expect(analyzeFrame).toHaveBeenCalled();
});

it('shows active stitching feedback and lets the user skip an unfinished request', async () => {
    let finish;
    preparePanorama.mockReturnValue(new Promise(resolve => { finish = resolve; }));
    renderConfig();
    fireEvent.click(screen.getByText('生成球场全景'));
    expect(screen.getByRole('status').textContent).toContain('正在拼接球场全景');
    fireEvent.click(screen.getByRole('button', { name: '跳过，选择球员' }));
    finish({ preview: {} });
    await screen.findByAltText('Segment 1 frame');
    expect(screen.queryByText('Apply')).toBeNull();
});
