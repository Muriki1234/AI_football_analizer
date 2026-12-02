import { useEffect, useRef, useState } from 'react';
import { createPortal } from 'react-dom';

const landmarks = [[0,37.66],[0,30.34],[105,30.34],[105,37.66],[52.5,24.85],[52.5,43.15]];
const labels = [
    ['左侧球门的左门柱底部', 'Left goal, left post'],
    ['左侧球门的右门柱底部', 'Left goal, right post'],
    ['右侧球门的左门柱底部', 'Right goal, left post'],
    ['右侧球门的右门柱底部', 'Right goal, right post'],
    ['中线与中圈远端交点', 'Far halfway-line and center-circle intersection'],
    ['中线与中圈近端交点', 'Near halfway-line and center-circle intersection'],
];

function project(matrix, x, y) {
    const z = matrix[6]*x + matrix[7]*y + matrix[8];
    return [(matrix[0]*x + matrix[1]*y + matrix[2])/z, (matrix[3]*x + matrix[4]*y + matrix[5])/z];
}

export function fitPanorama(panorama, points) {
    if (points.length !== labels.length) return null;
    const { floor, focal, principal } = panorama;
    const inputs = points.map(([x, y]) => {
        const theta = (x + floor[0]) / focal;
        return [(focal * Math.tan(theta) + principal[0]) / 960,
            ((y + floor[1]) / Math.cos(theta) + principal[1]) / 960];
    });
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

function calibrationLines(panorama, fit) {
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
    return [circle, halfway].map(line => line.map(toDisplay)
        .map(([x,y]) => `${Math.max(-panoramaSize[0], Math.min(x, panoramaSize[0]*2))},${y}`).join(' '));
}

export function panoramaPositions(panorama, index, calibration, pitch) {
    if (!calibration || !panorama?.frames?.[index]?.length) return null;
    const { forward, inverse } = calibration;
    const positions = panorama.frames[index].flatMap(dot => {
        const [x, y] = project(inverse, dot.x/960, dot.y/960);
        if (!Number.isFinite(x+y) || x<0 || x>1 || y<0 || y>1 || 1+forward[6]*x+forward[7]*y <= 0.02) return [];
        return [{ ...dot, x: x*pitch.length, y: y*pitch.width }];
    });
    return positions.length ? positions : null;
}

export default function PanoramaCalibration({ panorama, onApply, onClose, chinese }) {
    const [points, setPoints] = useState([]);
    const dialog = useRef(null);
    useEffect(() => {
        const node = dialog.current;
        if (node.showModal) node.showModal();
        else node.setAttribute('open', '');
    }, []);
    const fitted = points.length === labels.length ? fitPanorama(panorama, points) : null;
    const [width, height] = panorama.panoramaSize;
    const next = labels[points.length]?.[chinese ? 0 : 1];
    return createPortal(
        <dialog ref={dialog} aria-label={chinese ? '全景标定' : 'Panorama calibration'}
            style={{ position: 'fixed', top: '8vh', margin: '0 auto', width: 'min(94vw, 960px)', maxHeight: '82vh', overflow: 'auto', zIndex: 1000, color: '#edf6f0', background: '#172a22' }}
            onCancel={event => {event.preventDefault();onClose();}}
            onMouseDown={event => event.stopPropagation()} onClick={event => event.stopPropagation()}>
            <p role="status">{next ? `${points.length + 1} / 6 · ${next}`
                : chinese ? '检查六个标点，然后应用。' : 'Review the six points, then apply.'}</p>
            <div style={{ position: 'relative' }}>
                <img src={panorama.image} alt={chinese ? '球场全景' : 'Pitch panorama'}
                    style={{ display:'block', width:'100%', cursor:'crosshair' }} onClick={event => {
                        if (points.length === labels.length) return;
                        const rect = event.currentTarget.getBoundingClientRect();
                        setPoints([...points, [(event.clientX-rect.left)*width/rect.width, (event.clientY-rect.top)*height/rect.height]]);
                    }} />
                {points.map(([x,y], k) => <span key={k} style={{ position:'absolute', left:`${x/width*100}%`, top:`${y/height*100}%`, pointerEvents:'none',
                    border:'2px solid #fcd34d', color:'#fcd34d', background:'#172a22', borderRadius:'50%', width:'20px', textAlign:'center', transform:'translate(-50%, -50%)' }}>{k+1}</span>)}
                {fitted && <svg viewBox={`0 0 ${width} ${height}`} aria-hidden="true"
                    style={{position:'absolute', inset:0, width:'100%', height:'100%', pointerEvents:'none'}}>
                    {calibrationLines(panorama, fitted).map((line,index) =>
                        <polyline key={index} points={line} fill="none" stroke="#67e8f9" strokeWidth="3" />)}
                </svg>}
            </div>
            {points.length === labels.length && !fitted && <p role="alert">{chinese ? '标点未通过检查，请撤销并核对点位。' : 'Calibration failed. Undo and check the marked landmarks.'}</p>}
            <button type="button" disabled={!points.length} onClick={() => setPoints(points.slice(0,-1))}>{chinese ? '撤销上一点' : 'Undo'}</button>{' '}
            <button type="button" disabled={!fitted} onClick={() => onApply(fitted)}>{chinese ? '应用标定' : 'Apply calibration'}</button>{' '}
            <button type="button" onClick={onClose}>{chinese ? '关闭' : 'Close'}</button>
        </dialog>, document.body,
    );
}
