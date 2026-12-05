import { useEffect, useRef, useState } from 'react';
import { createPortal } from 'react-dom';
import { calibrationLines, fitPanorama } from './panoramaGeometry';

const labels = [
    ['左侧球门的左门柱底部', 'Left goal, left post'],
    ['左侧球门的右门柱底部', 'Left goal, right post'],
    ['右侧球门的左门柱底部', 'Right goal, left post'],
    ['右侧球门的右门柱底部', 'Right goal, right post'],
    ['中线与中圈远端交点', 'Far halfway-line and center-circle intersection'],
    ['中线与中圈近端交点', 'Near halfway-line and center-circle intersection'],
];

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
