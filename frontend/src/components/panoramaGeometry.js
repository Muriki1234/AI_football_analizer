const landmarks = [[0,37.66],[0,30.34],[105,30.34],[105,37.66],[52.5,24.85],[52.5,43.15]];
function project(matrix, x, y) {
    const z = matrix[6]*x + matrix[7]*y + matrix[8];
    return [(matrix[0]*x + matrix[1]*y + matrix[2])/z, (matrix[3]*x + matrix[4]*y + matrix[5])/z];
}

function panoramaToPlane({ floor, focal, principal }, [x, y]) {
    const theta = (x + floor[0]) / focal;
    return [(focal * Math.tan(theta) + principal[0]) / 960,
        ((y + floor[1]) / Math.cos(theta) + principal[1]) / 960];
}

export function fitTouchlines(panorama, fit, points) {
    if (points.length !== 4) return null;
    const world = points.map(point => project(fit.inverse, ...panoramaToPlane(panorama, point)));
    if (world.some(point => !point.every(Number.isFinite))) return null;
    const lines = [0, 2].map(i => {
        const [x1, y1] = world[i];
        const [x2, y2] = world[i + 1];
        if (Math.abs(x2 - x1) < 0.3) return null;
        const slope = (y2 - y1) / (x2 - x1);
        return [slope, y1 - slope * x1];
    });
    const [near, far] = lines;
    if (!near || !far || [0, 1].some(x => {
        const lower = far[0] * x + far[1];
        const upper = near[0] * x + near[1];
        return lower < -0.35 || lower > 0.3 || upper < 0.7 || upper > 1.35 || upper - lower < 0.5;
    })) return null;
    return lines;
}

export function fitPanorama(panorama, points) {
    if (points.length !== landmarks.length) return null;
    const inputs = points.map(point => panoramaToPlane(panorama, point));
    const world = landmarks.map(([x, y]) => [x / 105, y / 68]);
    const normal = Array.from({ length: 8 }, () => Array(9).fill(0));
    world.forEach(([x, y], k) => {
        const [u, v] = inputs[k];
        for (const row of [[x,y,1,0,0,0,-u*x,-u*y,u], [0,0,0,x,y,1,-v*x,-v*y,v]]) {
            for (let i = 0; i < 8; i++) for (let j = 0; j < 9; j++) normal[i][j] += row[i]*row[j];
        }
    });
    for (let i = 0; i < 8; i++) {
        let pivot = i;
        for (let j = i+1; j < 8; j++) if (Math.abs(normal[j][i]) > Math.abs(normal[pivot][i])) pivot = j;
        [normal[i], normal[pivot]] = [normal[pivot], normal[i]];
        const diagonal = normal[i][i];
        if (!Number.isFinite(diagonal) || Math.abs(diagonal) < 1e-10) return null;
        normal[i] = normal[i].map(value => value / diagonal);
        for (let j = 0; j < 8; j++) {
            if (j === i) continue;
            const fraction = normal[j][i];
            normal[j] = normal[j].map((value, k) => value - fraction * normal[i][k]);
        }
    }
    const forward = [...normal.map(row => row[8]), 1];
    const [a,b,c,d,e,f,g,h,i] = forward;
    const inverse = [e*i-f*h,c*h-b*i,b*f-c*e,f*g-d*i,a*i-c*g,c*d-a*f,d*h-e*g,b*g-a*h,a*e-b*d];
    const determinant = forward[0]*inverse[0] + forward[1]*inverse[3] + forward[2]*inverse[6];
    const residual = Math.max(...world.map(([x, y], k) => {
        const [u, v] = project(forward, x, y);
        return 960 * Math.hypot(u-inputs[k][0], v-inputs[k][1]);
    }));
    const depth = world.map(([x, y]) => 1 + g*x + h*y);
    if (!Number.isFinite(residual) || residual > 12 || Math.min(...depth) <= 0.02 * Math.max(...depth)
        || !Number.isFinite(determinant) || Math.abs(determinant) < 1e-9) return null;
    return { forward, inverse };
}

export function calibrationLines(panorama, fit) {
    const { focal, principal, floor, panoramaSize } = panorama;
    const toDisplay = ([x, y]) => {
        const [u, v] = project(fit.forward, x, y).map(value => value * 960);
        const dx = u - principal[0];
        return [focal * Math.atan(dx / focal) - floor[0],
            focal * (v - principal[1]) / Math.hypot(dx, focal) - floor[1]];
    };
    const circle = Array.from({ length: 73 }, (_, i) => {
        const theta = i * Math.PI / 36;
        return [0.5 + Math.cos(theta) * 9.15 / 105, 0.5 + Math.sin(theta) * 9.15 / 68];
    });
    const halfway = Array.from({ length: 33 }, (_, i) => [0.5, 0.25 + i / 64]);
    const boundaries = (fit.touchlines || []).map(([slope, offset]) => Array.from(
        { length: 49 }, (_, i) => [i / 48, offset + slope * i / 48],
    ));
    return [circle, halfway, ...boundaries].map(line => line.map(toDisplay)
        .map(([x,y]) => `${Math.max(-panoramaSize[0], Math.min(x, panoramaSize[0]*2))},${y}`).join(' '));
}

export function panoramaPositions(panorama, index, calibration, pitch, keepEmpty = false) {
    const frame = panorama?.frames?.[index];
    if (!calibration || !Array.isArray(frame) || (!keepEmpty && !frame.length)) return null;
    const { forward, inverse } = calibration;
    const positions = frame.flatMap(dot => {
        const [x, y] = project(inverse, dot.x/960, dot.y/960);
        if (!Number.isFinite(x+y) || x<0 || x>1 || 1+forward[6]*x+forward[7]*y <= 0.02) return [];
        const [near, far] = calibration.touchlines || [[0, 1], [0, 0]];
        const minY = far[0] * x + far[1];
        const maxY = near[0] * x + near[1];
        if (y < minY || y > maxY || maxY <= minY) return [];
        return [{ ...dot, x: x*pitch.length, y: (y-minY)/(maxY-minY)*pitch.width }];
    });
    return keepEmpty || positions.length ? positions : null;
}
