import { cleanup, fireEvent, render, screen } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';
import PanoramaCalibration from '../PanoramaCalibration';
import { fitPanorama, LANDMARKS, panoramaBallPosition, panoramaPositions } from '../panoramaGeometry';

const model = {
    floor: [-480, -270], focal: 700, principal: [480, 270],
    panoramaSize: [960, 540], image: 'data:image/jpeg;base64,AA==',
    frames: [[{ id: -1, tr: 1, x: 480, y: 300, t: 0 }], null],
    ball: [[480, 300], null],
};
const pitch = { length: 12000, width: 7000 };
const toPanoramaPoint = ([fieldX, fieldY]) => {
    const x = 120 + fieldX / 105 * 720;
    const y = 180 + fieldY / 68 * 240;
    const dx = x - model.principal[0];
    return [
        model.focal * Math.atan(dx / model.focal) - model.floor[0],
        model.focal * (y - model.principal[1]) / Math.hypot(dx, model.focal) - model.floor[1],
    ];
};
const marks10 = LANDMARKS.map((lm) => toPanoramaPoint(lm));
const marks6 = marks10.slice(0, 6);

afterEach(cleanup);

describe('Panorama calibration', () => {
    it('unlocks at 8 marks, accepts up to 10 marks, and projects players & ball', () => {
        const onApply = vi.fn();
        render(<PanoramaCalibration panorama={model} onApply={onApply} onClose={vi.fn()} chinese continueToPlayers />);
        const image = screen.getByAltText('球场全景');
        vi.spyOn(image, 'getBoundingClientRect').mockReturnValue({ left: 0, top: 0, width: 960, height: 540 });
        expect(screen.getByRole('status').textContent).toContain('画面左边球门 · 靠近镜头的门柱底部');
        const apply = screen.getByRole('button', { name: /应用标定.*并选择球员/ });
        expect(apply.disabled).toBe(true);
        // Clicking 5 marks is not enough (minimum is 6)
        for (const [clientX, clientY] of marks10.slice(0, 5)) fireEvent.click(image, { clientX, clientY });
        expect(apply.disabled).toBe(true);
        // 6th mark unlocks apply
        fireEvent.click(image, { clientX: marks10[5][0], clientY: marks10[5][1] });
        expect(apply.disabled).toBe(false);
        // Clicking the remaining 4 marks (total 10) keeps it valid
        for (const [clientX, clientY] of marks10.slice(6)) fireEvent.click(image, { clientX, clientY });
        expect(apply.disabled).toBe(false);
        fireEvent.click(apply);
        const [fit] = onApply.mock.calls[0];
        const [target] = panoramaPositions(model, 0, fit, pitch);
        expect(target.tr).toBe(1);
        expect(target.x).toBeCloseTo(6000, -1);
        expect(target.y).toBeCloseTo(3500, -1);
        expect(panoramaPositions(model, 1, fit, pitch)).toBeNull();
        const ball = panoramaBallPosition(model, 0, fit, pitch);
        expect(ball).not.toBeNull();
        expect(ball[0]).toBeCloseTo(6000, -1);
        expect(ball[1]).toBeCloseTo(3500, -1);
        expect(panoramaBallPosition(model, 1, fit, pitch)).toBeNull();
    });

    it('remains backwards-compatible with 6-point programmatic fitPanorama', () => {
        const fit = fitPanorama(model, marks6);
        expect(fit).not.toBeNull();
        expect(fit.pointCount).toBe(6);
    });

    it('keeps players and ball aligned and drops off-field samples', () => {
        const fit = fitPanorama(model, marks10);
        const dot = { x: 300, y: 240 };
        const data = { frames: [[dot]], ball: [[300, 240], dot, [100, 240], [NaN, 1]] };
        const [player] = panoramaPositions(data, 0, fit, pitch);
        expect(panoramaBallPosition(data, 0, fit, pitch)).toEqual([player.x, player.y]);
        expect(panoramaBallPosition(data, 1, fit, pitch)).toEqual([player.x, player.y]);
        expect(panoramaBallPosition(data, 2, fit, pitch)).toBeNull();
        expect(panoramaBallPosition(data, 3, fit, pitch)).toBeNull();
    });

    it('rejects duplicate points', () => {
        expect(fitPanorama(model, Array(8).fill([100, 100]))).toBeNull();
    });

    it('lets the user restart after invalid marks', () => {
        render(<PanoramaCalibration panorama={model} onApply={vi.fn()} onClose={vi.fn()} chinese />);
        const image = screen.getByAltText('球场全景');
        vi.spyOn(image, 'getBoundingClientRect').mockReturnValue({ left: 0, top: 0, width: 960, height: 540 });
        for (let i = 0; i < 8; i++) {
            fireEvent.click(image, { clientX: 100, clientY: 100 });
        }
        expect(screen.getByRole('alert').textContent).toContain('标记的点没能对齐球场');
        expect(screen.getByRole('button', { name: /应用标定/ }).disabled).toBe(true);
        fireEvent.click(screen.getByRole('button', { name: '重新标记' }));
        expect(screen.queryByRole('alert')).toBeNull();
        expect(screen.getByRole('status').textContent).toContain('1 / 10');
    });
});
