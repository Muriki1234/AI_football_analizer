import { useEffect, useRef, useState } from 'react';
import { createPortal } from 'react-dom';
import { calibrationLines, fitPanorama, fitTouchlines } from './panoramaGeometry';
import './PanoramaCalibration.css';

const labels = [
    ['画面左边球门 · 靠近镜头的门柱底部', 'Screen-left goal · base of the nearer post'],
    ['画面左边球门 · 远离镜头的门柱底部', 'Screen-left goal · base of the farther post'],
    ['画面右边球门 · 远离镜头的门柱底部', 'Screen-right goal · base of the farther post'],
    ['画面右边球门 · 靠近镜头的门柱底部', 'Screen-right goal · base of the nearer post'],
    ['中线与中圈交点 · 远离镜头的一端', 'Halfway line meets center circle · farther end'],
    ['中线与中圈交点 · 靠近镜头的一端', 'Halfway line meets center circle · nearer end'],
];

export default function PanoramaCalibration({ panorama, onApply, onClose, chinese, continueToPlayers = false }) {
    const [points, setPoints] = useState([]);
    const [markingTouchlines, setMarkingTouchlines] = useState(false);
    const dialog = useRef(null);
    useEffect(() => {
        const node = dialog.current;
        if (node.showModal) node.showModal();
        else node.setAttribute('open', '');
    }, []);
    const fit = points.length >= labels.length ? fitPanorama(panorama, points.slice(0, 6)) : null;
    const touchlines = fit && fitTouchlines(panorama, fit, points.slice(6));
    const fitted = touchlines ? { ...fit, touchlines } : fit;
    const edgeStep = points.length - 6;
    const edgeNames = chinese
        ? ['近边线，点画面左边', '同一条近边线，点画面右边', '远边线，点画面左边', '同一条远边线，点画面右边']
        : ['Near touchline, screen left', 'Same near touchline, screen right', 'Far touchline, screen left', 'Same far touchline, screen right'];
    const [width, height] = panorama.panoramaSize;
    const next = labels[points.length]?.[chinese ? 0 : 1];
    return createPortal(
        <dialog ref={dialog} aria-label={chinese ? '全景标定' : 'Panorama calibration'}
            className="panorama-dialog"
            onCancel={event => {event.preventDefault();onClose();}}
            onMouseDown={event => event.stopPropagation()} onClick={event => event.stopPropagation()}>
            <h2>{chinese ? '标记球场地标' : 'Mark pitch landmarks'}</h2>
            <p className="panorama-dialog__hint">{chinese
                ? '左右按你看到的全景画面。近端靠近拍摄镜头，远端靠近对面边线。按编号点门柱与草地相接的位置，再标中圈的两个交点。'
                : 'Left and right follow the panorama as you see it. Near is toward the camera, far is toward the opposite touchline. Mark the post bases, then the two center-circle intersections.'}</p>
            <table className="panorama-dialog__guide">
                <caption>{chinese ? '标点位置参考' : 'Landmark reference'}</caption>
                <thead><tr><td /><th scope="col">{chinese ? '画面左边' : 'Screen left'}</th><th scope="col">{chinese ? '中圈' : 'Center circle'}</th><th scope="col">{chinese ? '画面右边' : 'Screen right'}</th></tr></thead>
                <tbody>{[[2, 5, 3], [1, 6, 4]].map((row, index) => (
                    <tr key={row[0]}>
                        <th scope="row">{index === 0 ? (chinese ? '远端' : 'Far') : (chinese ? '近端' : 'Near')}</th>
                        {row.map(number => (
                            <td key={number}><span className="panorama-dialog__number"
                                data-current={number === points.length + 1}>{number}</span></td>
                        ))}
                    </tr>
                ))}</tbody>
            </table>
            <p className="panorama-dialog__step" role="status">{next ? `${points.length + 1} / 6 · ${next}`
                : markingTouchlines && edgeStep < 4 ? `${edgeStep + 1} / 4 · ${edgeNames[edgeStep]}`
                    : touchlines ? (chinese ? '请确认绿色线条贴合真实边线。' : 'Check that the green lines match the touchlines.')
                        : fitted ? (chinese ? '请确认蓝线贴合中圈和中线。' : 'Check that the blue lines match the circle and halfway line.')
                            : (chinese ? '已标记 6 个点' : '6 landmarks marked')}</p>
            <div style={{ position: 'relative' }}>
                <img src={panorama.image} alt={chinese ? '球场全景' : 'Pitch panorama'}
                    style={{ display:'block', width:'100%', cursor:'crosshair' }} onClick={event => {
                        if (points.length >= (markingTouchlines ? 10 : 6)) return;
                        const rect = event.currentTarget.getBoundingClientRect();
                        setPoints([...points, [(event.clientX-rect.left)*width/rect.width, (event.clientY-rect.top)*height/rect.height]]);
                    }} />
                {points.map(([x,y], k) => <span key={k} style={{ position:'absolute', left:`${x/width*100}%`, top:`${y/height*100}%`, pointerEvents:'none',
                    border:'2px solid #fcd34d', color:'#fcd34d', background:'#172a22', borderRadius:'50%', width:'20px', textAlign:'center', transform:'translate(-50%, -50%)' }}>{k+1}</span>)}
                {fitted && <svg viewBox={`0 0 ${width} ${height}`} aria-hidden="true"
                    style={{position:'absolute', inset:0, width:'100%', height:'100%', pointerEvents:'none'}}>
                    {calibrationLines(panorama, fitted).map((line,index) =>
                        <polyline key={index} points={line} fill="none" stroke={index < 2 ? "#67e8f9" : "#4ade80"} strokeWidth="3" />)}
                </svg>}
            </div>
            {points.length === labels.length && !fitted && <p className="panorama-dialog__error" role="alert">{chinese
                ? '六个点没能对齐球场。请按上方对照表核对门柱的近端和远端，撤销错点或重新标记。'
                : 'The six points did not align with the pitch. Check the near and far goalposts above, then undo incorrect points or start over.'}</p>}
            {fit && !markingTouchlines && <p className="panorama-dialog__hint">{chinese
                ? '要显示球员编号，请再标两条实际边线。每条点两个相距较远的位置。'
                : 'To display player numbers, mark the actual touchlines. Pick two well-separated points on each.'}</p>}
            {markingTouchlines && edgeStep === 4 && !touchlines && <p className="panorama-dialog__error" role="alert">{chinese
                ? '边线未通过检查。请确认点在边线上，同一条线的两个点要尽量拉开。'
                : 'The touchlines did not pass validation. Mark two well-separated points on each line.'}</p>}
            <footer className="panorama-dialog__actions">
                <button type="button" className="btn btn-ghost" onClick={onClose}>{chinese ? '关闭' : 'Close'}</button>
                <button type="button" className="btn btn-secondary" disabled={!points.length}
                    onClick={() => setPoints(previous => previous.slice(0, -1))}>{chinese ? '撤销上一点' : 'Undo last point'}</button>
                <button type="button" className="btn btn-secondary" disabled={!points.length}
                    onClick={() => { setPoints([]); setMarkingTouchlines(false); }}>{chinese ? '重新标记' : 'Start over'}</button>
                {fit && <button type="button" className="btn btn-secondary" onClick={() => {
                    setPoints(previous => previous.slice(0, 6));
                    setMarkingTouchlines(!markingTouchlines);
                }}>{markingTouchlines ? (chinese ? '跳过边线' : 'Skip touchlines')
                    : (chinese ? '标边线以启用编号' : 'Mark touchlines for numbering')}</button>}
                <button type="button" className="btn btn-primary panorama-dialog__apply"
                    disabled={!fitted || (markingTouchlines && !touchlines)} onClick={() => onApply(fitted)}>
                    {continueToPlayers ? (chinese ? '应用标定并选择球员' : 'Apply and pick a player')
                        : (chinese ? '应用标定' : 'Apply calibration')}
                </button>
            </footer>
        </dialog>, document.body,
    );
}
