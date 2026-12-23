export const LANDMARKS = [
    [0, 37.66],     // 1: Left goal · near post base
    [0, 30.34],     // 2: Left goal · far post base
    [105, 30.34],   // 3: Right goal · far post base
    [105, 37.66],   // 4: Right goal · near post base
    [52.5, 24.85],  // 5: Halfway × center circle · far
    [52.5, 43.15],  // 6: Halfway × center circle · near
    [16.5, 13.84],  // 7: Left penalty area corner · far
    [16.5, 54.16],  // 8: Left penalty area corner · near
    [88.5, 13.84],  // 9: Right penalty area corner · far
    [88.5, 54.16],  // 10: Right penalty area corner · near
];

export const MIN_CALIBRATION_POINTS = 6;

function project(matrix, x, y) {
    const z = matrix[6] * x + matrix[7] * y + matrix[8];
    return [(matrix[0] * x + matrix[1] * y + matrix[2]) / z, (matrix[3] * x + matrix[4] * y + matrix[5]) / z];
}

export function fitPanorama(panorama, points, minPoints = 6) {
    if (!panorama || !Array.isArray(points)) return null;

    // Support sparse 10-slot arrays (with null for skipped landmarks) as well as dense 6..10 arrays
    const pairs = [];
    for (let k = 0; k < Math.min(points.length, LANDMARKS.length); k++) {
        const pt = points[k];
        if (Array.isArray(pt) && pt.length === 2 && Number.isFinite(pt[0]) && Number.isFinite(pt[1])) {
            pairs.push({ point: pt, world: [LANDMARKS[k][0] / 105, LANDMARKS[k][1] / 68] });
        }
    }
    const required = Math.max(6, Math.min(minPoints, LANDMARKS.length));
    if (pairs.length < required) return null;

    const { floor, focal, principal } = panorama;
    const inputs = pairs.map(({ point: [x, y] }) => {
        const theta = (x + floor[0]) / focal;
        return [
            (focal * Math.tan(theta) + principal[0]) / 960,
            ((y + floor[1]) / Math.cos(theta) + principal[1]) / 960,
        ];
    });
    const world = pairs.map((p) => p.world);

    const normal = Array.from({ length: 8 }, () => Array(9).fill(0));
    world.forEach(([x, y], k) => {
        const [u, v] = inputs[k];
        for (const row of [[x, y, 1, 0, 0, 0, -u * x, -u * y, u], [0, 0, 0, x, y, 1, -v * x, -v * y, v]]) {
            for (let i = 0; i < 8; i++) {
                for (let j = 0; j < 9; j++) normal[i][j] += row[i] * row[j];
            }
        }
    });

    for (let i = 0; i < 8; i++) {
        let pivot = i;
        for (let j = i + 1; j < 8; j++) {
            if (Math.abs(normal[j][i]) > Math.abs(normal[pivot][i])) pivot = j;
        }
        [normal[i], normal[pivot]] = [normal[pivot], normal[i]];
        const diagonal = normal[i][i];
        if (!Number.isFinite(diagonal) || Math.abs(diagonal) < 1e-10) return null;
        normal[i] = normal[i].map((value) => value / diagonal);
        for (let j = 0; j < 8; j++) {
            if (j === i) continue;
            const fraction = normal[j][i];
            normal[j] = normal[j].map((value, k) => value - fraction * normal[i][k]);
        }
    }

    const forward = [...normal.map((row) => row[8]), 1];
    const [a, b, c, d, e, f, g, h, i] = forward;
    const inverse = [
        e * i - f * h, c * h - b * i, b * f - c * e,
        f * g - d * i, a * i - c * g, c * d - a * f,
        d * h - e * g, b * g - a * h, a * e - b * d,
    ];
    const determinant = forward[0] * inverse[0] + forward[1] * inverse[3] + forward[2] * inverse[6];
    // Measure reprojection error in cylindrical DISPLAY pixels (where the user actually clicked),
    // not in the tan(theta)-stretched flat plane where wide panoramas amplify 4px errors by 5x.
    const errs = world.map(([x, y], k) => {
        const [u, v] = project(forward, x, y);
        const dx = u * 960 - principal[0];
        const dy = v * 960 - principal[1];
        const dispX = focal * Math.atan(dx / focal) - floor[0];
        const dispY = (focal * dy) / Math.hypot(dx, focal) - floor[1];
        return Math.hypot(dispX - pairs[k].point[0], dispY - pairs[k].point[1]);
    });
    const maxResidual = Math.max(...errs);
    const rmsResidual = Math.sqrt(errs.reduce((acc, val) => acc + val * val, 0) / errs.length);
    const maxAllowed = pairs.length >= 8 ? 26 : 16;
    const rmsAllowed = pairs.length >= 8 ? 15 : 10;
    // Check depth positivity on the marked landmarks + pitch center (not unviewed near-touchline
    // corner flags [0,1]/[1,1], which legitimately cross z<=0 behind a sideline camera's central plane).
    const landmarkDepths = [[0.5, 0.5], ...world].map(([x, y]) => 1 + g * x + h * y);
    if (
        !Number.isFinite(maxResidual)
        || maxResidual > maxAllowed
        || rmsResidual > rmsAllowed
        || Math.min(...landmarkDepths) <= 0.02 * Math.max(...landmarkDepths)
        || !Number.isFinite(determinant)
        || Math.abs(determinant) < 1e-9
    ) {
        return null;
    }
    return { forward, inverse, pointCount: pairs.length, rmsPx: Number(rmsResidual.toFixed(2)) };
}

function sampleSegment(x0, y0, x1, y1, steps = 24) {
    return Array.from({ length: steps + 1 }, (_, k) => {
        const t = k / steps;
        return [x0 + (x1 - x0) * t, y0 + (y1 - y0) * t];
    });
}

export function calibrationLines(panorama, fit) {
    const { focal, principal, floor, panoramaSize } = panorama;
    const toDisplay = ([x, y]) => {
        const [u, v] = project(fit.forward, x, y).map((value) => value * 960);
        const dx = u - principal[0];
        return [
            focal * Math.atan(dx / focal) - floor[0],
            (focal * (v - principal[1])) / Math.hypot(dx, focal) - floor[1],
        ];
    };
    const circle = Array.from({ length: 73 }, (_, i) => {
        const theta = (i * Math.PI) / 36;
        return [0.5 + (Math.cos(theta) * 9.15) / 105, 0.5 + (Math.sin(theta) * 9.15) / 68];
    });
    const halfway = sampleSegment(0.5, 0.0, 0.5, 1.0, 32);
    // Keep the 4 touchlines/goal lines as separate edges and split any line whenever
    // points cross behind the central camera plane (z <= 0.06) so SVG never draws a
    // stray diagonal chord across the grass.
    const farTouchline = sampleSegment(0, 0, 1, 0, 32);
    const rightGoalLine = sampleSegment(1, 0, 1, 1, 24);
    const nearTouchline = sampleSegment(1, 1, 0, 1, 32);
    const leftGoalLine = sampleSegment(0, 1, 0, 0, 24);
    const py0 = 13.84 / 68;
    const py1 = 54.16 / 68;
    const pxL = 16.5 / 105;
    const pxR = 88.5 / 105;
    const leftPenaltyBox = [
        ...sampleSegment(0, py0, pxL, py0, 14),
        ...sampleSegment(pxL, py0, pxL, py1, 20),
        ...sampleSegment(pxL, py1, 0, py1, 14),
    ];
    const rightPenaltyBox = [
        ...sampleSegment(1, py0, pxR, py0, 14),
        ...sampleSegment(pxR, py0, pxR, py1, 20),
        ...sampleSegment(pxR, py1, 1, py1, 14),
    ];

    const splitVisiblePolylines = (pts) => {
        const segments = [];
        let current = [];
        for (const [x, y] of pts) {
            const z = fit.forward[6] * x + fit.forward[7] * y + fit.forward[8];
            if (z > 0.06) {
                const [dx, dy] = toDisplay([x, y]);
                if (Number.isFinite(dx) && Number.isFinite(dy)) {
                    const cx = Math.max(-panoramaSize[0], Math.min(dx, panoramaSize[0] * 2));
                    const cy = Math.max(-panoramaSize[1], Math.min(dy, panoramaSize[1] * 2));
                    current.push(`${cx},${cy}`);
                    continue;
                }
            }
            if (current.length >= 2) segments.push(current.join(' '));
            current = [];
        }
        if (current.length >= 2) segments.push(current.join(' '));
        return segments;
    };

    return [
        circle,
        halfway,
        farTouchline,
        rightGoalLine,
        nearTouchline,
        leftGoalLine,
        leftPenaltyBox,
        rightPenaltyBox,
    ].flatMap(splitVisiblePolylines);
}

export function panoramaPositions(panorama, index, calibration, pitch) {
    if (!calibration || !panorama?.frames?.[index]?.length) return null;
    const { forward, inverse } = calibration;
    const positions = panorama.frames[index].flatMap((dot) => {
        const [x, y] = project(inverse, dot.x / 960, dot.y / 960);
        if (!Number.isFinite(x + y) || x < -1 / 105 || x > 1 + 1 / 105 || y < -1 / 68 || y > 1 + 1 / 68 || 1 + forward[6] * x + forward[7] * y <= 0.02) {
            return [];
        }
        const cx = Math.max(0, Math.min(1, x));
        const cy = Math.max(0, Math.min(1, y));
        return [{ ...dot, x: cx * pitch.length, y: cy * pitch.width }];
    });
    return positions.length ? positions : null;
}

export function panoramaBallPosition(panorama, index, calibration, pitch) {
    const ballDot = panorama?.ball?.[index];
    const [u, v] = Array.isArray(ballDot) ? ballDot : [ballDot?.x, ballDot?.y];
    if (!calibration || !Number.isFinite(u) || !Number.isFinite(v)) return null;
    const { forward, inverse } = calibration;
    const [x, y] = project(inverse, u / 960, v / 960);
    if (!Number.isFinite(x + y) || x < -1 / 105 || x > 1 + 1 / 105 || y < -1 / 68 || y > 1 + 1 / 68 || 1 + forward[6] * x + forward[7] * y <= 0.02) {
        return null;
    }
    return [Math.max(0, Math.min(1, x)) * pitch.length, Math.max(0, Math.min(1, y)) * pitch.width];
}
