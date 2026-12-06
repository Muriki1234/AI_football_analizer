import { expect, it } from 'vitest';
import { numberPitchFrames } from '../minimapRoster';
import { panoramaPositions } from '../panoramaGeometry';

const pitch = { length: 12000, width: 7000 };
const dot = (id, t, x, y = 2000) => ({ id, t, x, y });

it('reserves one set of 11 numbers per team and restores a short, unambiguous return', () => {
    const home = Array.from({ length: 11 }, (_, i) => dot(i + 100, 1, 1000 + 700 * i));
    const away = Array.from({ length: 11 }, (_, i) => dot(i + 300, 2, 1000 + 700 * i));
    const [first, , returned] = numberPitchFrames([
        [...home, ...away, dot(800, 1, 11000)],
        [...home.slice(1), ...away],
        [dot(801, 1, 1050), ...home.slice(1), ...away],
    ], [0, 3, 9], 30, pitch);
    expect(first.flatMap(player => player.number ? [player.number] : [])).toEqual(
        Array.from({ length: 22 }, (_, i) => i + 1),
    );
    expect(returned[0]).toMatchObject({ id: 801, number: first[0].number });
});

it('does not relink an ambiguous observation', () => {
    const [, result] = numberPitchFrames([
        [dot(10, 1, 2000), dot(11, 1, 2200)],
        [dot(12, 1, 2100)],
    ], [0, 9], 30, pitch);
    expect(result[0].number).toBeUndefined();
});

it('excludes off-pitch feet, keeping an empty aligned frame distinct from a failed match', () => {
    const calibration = { forward: [1,0,0,0,1,0,0,0,1], inverse: [1,0,0,0,1,0,0,0,1] };
    const panorama = { frames: [[dot(101, 1, -60, 500), dot(102, 2, 450, 500)], [dot(103, 1, 1000, 800)], null] };
    expect(panoramaPositions(panorama, 0, calibration, pitch, true).map(player => player.id)).toEqual([102]);
    expect(panoramaPositions(panorama, 1, calibration, pitch, true)).toEqual([]);
    expect(panoramaPositions(panorama, 2, calibration, pitch, true)).toBeNull();
});

it('keeps uncertain kit matches visible without letting them claim a number', () => {
    const [[confirmed, uncertain]] = numberPitchFrames(
        [[dot(10, 1, 2000), dot(20, 1, 2200)]], [0], 30, pitch, new Set([10]),
    );
    expect(confirmed.number).toBe(1);
    expect(uncertain.number).toBeUndefined();
});

it('does not reuse a vanished teammate’s number during a close crossing', () => {
    const [, frame] = numberPitchFrames([
        [dot(10, 1, 2000), dot(11, 1, 2250)],
        [dot(12, 1, 2020), dot(11, 1, 2150)],
    ], [0, 9], 30, pitch);
    expect(frame[0].number).toBeUndefined();
    expect(frame[1].number).toBe(2);
});

it('uses the marked touchline when the six-point boundary would include a spectator', () => {
    const fit = { forward: [1,0,0,0,1,0,0,0,1], inverse: [1,0,0,0,1,0,0,0,1] };
    const panorama = { frames: [[dot(10, 1, 480, 870), dot(20, 1, 480, 925)]] };
    expect(panoramaPositions(panorama, 0, fit, pitch, true)).toHaveLength(2);
    const corrected = { ...fit, touchlines: [[0, 0.94], [0, 0]] };
    expect(panoramaPositions(panorama, 0, corrected, pitch, true).map(player => player.id)).toEqual([10]);
});
