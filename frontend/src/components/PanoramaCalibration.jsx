import { useEffect, useRef, useState } from 'react';
import { createPortal } from 'react-dom';
import { calibrationLines, fitPanorama, MIN_CALIBRATION_POINTS } from './panoramaGeometry';
import './PanoramaCalibration.css';

const labels = [
    ['画面左边球门 · 靠近镜头的门柱底部', 'Screen-left goal · base of the nearer post'],
    ['画面左边球门 · 远离镜头的门柱底部', 'Screen-left goal · base of the farther post'],
    ['画面右边球门 · 远离镜头的门柱底部', 'Screen-right goal · base of the farther post'],
    ['画面右边球门 · 靠近镜头的门柱底部', 'Screen-right goal · base of the nearer post'],
    ['中线与中圈交点 · 远离镜头的一端', 'Halfway line meets center circle · farther end'],
    ['中线与中圈交点 · 靠近镜头的一端', 'Halfway line meets center circle · nearer end'],
    ['画面左边大禁区角（18码线转角）· 远离镜头的一端', 'Screen-left penalty box corner · farther end'],
    ['画面左边大禁区角（18码线转角）· 靠近镜头的一端', 'Screen-left penalty box corner · nearer end'],
    ['画面右边大禁区角（18码线转角）· 远离镜头的一端', 'Screen-right penalty box corner · farther end'],
    ['画面右边大禁区角（18码线转角）· 靠近镜头的一端', 'Screen-right penalty box corner · nearer end'],
];

const TOTAL_POINTS = labels.length;

function nextEmptyIndex(slots, fromIdx = 0) {
    for (let offset = 0; offset < TOTAL_POINTS; offset++) {
        const idx = (fromIdx + offset) % TOTAL_POINTS;
        if (!slots[idx]) return idx;
    }
    return -1;
}

export default function PanoramaCalibration({ panorama, onApply, onClose, chinese, continueToPlayers = false }) {
    const [slots, setSlots] = useState(() => Array(TOTAL_POINTS).fill(null));
    const [activeSlot, setActiveSlot] = useState(0);
    const [history, setHistory] = useState([]);
    const dialog = useRef(null);

    useEffect(() => {
        const node = dialog.current;
        if (node.showModal) node.showModal();
        else node.setAttribute('open', '');
    }, []);

    const markedCount = slots.filter(Boolean).length;
    const fitted = markedCount >= MIN_CALIBRATION_POINTS ? fitPanorama(panorama, slots, MIN_CALIBRATION_POINTS) : null;
    const [width, height] = panorama.panoramaSize;
    const currentIdx = activeSlot >= 0 && activeSlot < TOTAL_POINTS && !slots[activeSlot]
        ? activeSlot
        : nextEmptyIndex(slots, 0);
    const nextLabel = currentIdx >= 0 ? labels[currentIdx][chinese ? 0 : 1] : null;

    const selectSlot = (idx) => {
        setActiveSlot(idx);
    };

    const skipCurrentSlot = () => {
        if (currentIdx < 0) return;
        const nxt = nextEmptyIndex(slots, (currentIdx + 1) % TOTAL_POINTS);
        if (nxt >= 0) setActiveSlot(nxt);
    };

    const undoLast = () => {
        if (!history.length) return;
        const lastIdx = history[history.length - 1];
        setSlots((prev) => {
            const copy = [...prev];
            copy[lastIdx] = null;
            return copy;
        });
        setHistory((prev) => prev.slice(0, -1));
        setActiveSlot(lastIdx);
    };

    const resetAll = () => {
        setSlots(Array(TOTAL_POINTS).fill(null));
        setHistory([]);
        setActiveSlot(0);
    };

    let statusText;
    if (fitted && markedCount < TOTAL_POINTS && nextLabel) {
        statusText = chinese
            ? `已标 ${markedCount} / ${TOTAL_POINTS} 点（已满足 ${MIN_CALIBRATION_POINTS} 点可应用；继续补齐 #${currentIdx + 1} ${nextLabel} 精度更高）`
            : `${markedCount} / ${TOTAL_POINTS} marked (ready to apply at ${MIN_CALIBRATION_POINTS}+; add #${currentIdx + 1} ${nextLabel} for higher accuracy)`;
    } else if (fitted) {
        statusText = chinese
            ? `标定通过（${markedCount} 点）。请检查蓝色球场线是否贴合禁区、中圈、中线与边线。`
            : `Calibration ready (${markedCount} landmarks). Check that the blue lines match penalty boxes, center circle, halfway line, and touchlines.`;
    } else if (nextLabel) {
        statusText = `${currentIdx + 1} / ${TOTAL_POINTS}（${chinese ? `至少标 ${MIN_CALIBRATION_POINTS} 点` : `min ${MIN_CALIBRATION_POINTS} pts`}）· ${nextLabel}`;
    } else {
        statusText = chinese ? `已标记 ${markedCount} 个点` : `${markedCount} landmarks marked`;
    }

    return createPortal(
        <dialog
            ref={dialog}
            aria-label={chinese ? '全景标定' : 'Panorama calibration'}
            className="panorama-dialog"
            onCancel={(event) => { event.preventDefault(); onClose(); }}
            onMouseDown={(event) => event.stopPropagation()}
            onClick={(event) => event.stopPropagation()}
        >
            <h2>{chinese ? '标记球场地标（8–10 点高精度标定）' : 'Mark pitch landmarks (8–10 point calibration)'}</h2>
            <p className="panorama-dialog__hint">
                {chinese
                    ? '按编号依次点击球门柱底部、中圈与中线交点、左右大禁区转角（共 10 个地标，标满 8–10 个点即可生成全场标定并计算球员真实跑动距离与速度；被遮挡的点可点上方编号切换跳过）。'
                    : 'Click the goalpost bases, center-circle intersections, and penalty-box corners in order (8 to 10 landmarks; click any number below to skip an occluded corner).'}
            </p>
            <table className="panorama-dialog__guide">
                <caption>{chinese ? '标点位置参考（点击编号可切换/重标）' : 'Landmark reference (click a number to jump)'}</caption>
                <thead>
                    <tr>
                        <td />
                        <th scope="col">{chinese ? '左球门' : 'Left goal'}</th>
                        <th scope="col">{chinese ? '左大禁区角' : 'Left box'}</th>
                        <th scope="col">{chinese ? '中圈' : 'Center'}</th>
                        <th scope="col">{chinese ? '右大禁区角' : 'Right box'}</th>
                        <th scope="col">{chinese ? '右球门' : 'Right goal'}</th>
                    </tr>
                </thead>
                <tbody>
                    {[[2, 7, 5, 9, 3], [1, 8, 6, 10, 4]].map((row, index) => (
                        <tr key={row[0]}>
                            <th scope="row">{index === 0 ? (chinese ? '远端' : 'Far') : (chinese ? '近端' : 'Near')}</th>
                            {row.map((number) => {
                                const slotIdx = number - 1;
                                const isDone = Boolean(slots[slotIdx]);
                                const isCurrent = currentIdx === slotIdx;
                                return (
                                    <td key={number}>
                                        <button
                                            type="button"
                                            onClick={() => selectSlot(slotIdx)}
                                            className="panorama-dialog__number"
                                            data-current={isCurrent}
                                            style={{
                                                cursor: 'pointer',
                                                opacity: isDone && !isCurrent ? 0.85 : 1,
                                                borderColor: isDone ? '#34d399' : undefined,
                                                color: isDone && !isCurrent ? '#34d399' : undefined,
                                            }}
                                            title={labels[slotIdx][chinese ? 0 : 1]}
                                        >
                                            {number}
                                        </button>
                                    </td>
                                );
                            })}
                        </tr>
                    ))}
                </tbody>
            </table>
            <p className="panorama-dialog__step" role="status">{statusText}</p>
            <div style={{ position: 'relative' }}>
                <img
                    src={panorama.image}
                    alt={chinese ? '球场全景' : 'Pitch panorama'}
                    style={{ display: 'block', width: '100%', cursor: 'crosshair' }}
                    onClick={(event) => {
                        const targetSlot = activeSlot >= 0 && activeSlot < TOTAL_POINTS ? activeSlot : currentIdx;
                        if (targetSlot < 0) return;
                        const rect = event.currentTarget.getBoundingClientRect();
                        const pt = [
                            ((event.clientX - rect.left) * width) / rect.width,
                            ((event.clientY - rect.top) * height) / rect.height,
                        ];
                        const nextSlots = [...slots];
                        nextSlots[targetSlot] = pt;
                        setSlots(nextSlots);
                        setHistory((prev) => [...prev.filter((idx) => idx !== targetSlot), targetSlot]);
                        const nxt = nextEmptyIndex(nextSlots, (targetSlot + 1) % TOTAL_POINTS);
                        setActiveSlot(nxt >= 0 ? nxt : -1);
                    }}
                />
                {slots.map((pt, k) =>
                    pt ? (
                        <span
                            key={k}
                            style={{
                                position: 'absolute',
                                left: `${(pt[0] / width) * 100}%`,
                                top: `${(pt[1] / height) * 100}%`,
                                pointerEvents: 'none',
                                border: '2px solid #fcd34d',
                                color: '#fcd34d',
                                background: '#172a22',
                                borderRadius: '50%',
                                width: '22px',
                                fontSize: '12px',
                                textAlign: 'center',
                                transform: 'translate(-50%, -50%)',
                            }}
                        >
                            {k + 1}
                        </span>
                    ) : null,
                )}
                {fitted && (
                    <svg
                        viewBox={`0 0 ${width} ${height}`}
                        aria-hidden="true"
                        style={{ position: 'absolute', inset: 0, width: '100%', height: '100%', pointerEvents: 'none' }}
                    >
                        {calibrationLines(panorama, fitted).map((line, index) => (
                            <polyline key={index} points={line} fill="none" stroke="#67e8f9" strokeWidth="2.5" strokeOpacity="0.9" />
                        ))}
                    </svg>
                )}
            </div>
            {markedCount >= MIN_CALIBRATION_POINTS && !fitted && (
                <p className="panorama-dialog__error" role="alert">
                    {chinese
                        ? '已标记的点没能对齐球场几何。请按上方对照表核对门柱与大禁区角的近端/远端顺序，撤销错点或重新标记。'
                        : 'The marked points did not align with the pitch geometry. Check the near and far landmarks above, then undo incorrect points or start over.'}
                </p>
            )}
            <footer className="panorama-dialog__actions">
                <button type="button" className="btn btn-ghost" onClick={onClose}>{chinese ? '关闭' : 'Close'}</button>
                {currentIdx >= 0 && markedCount < TOTAL_POINTS && (
                    <button type="button" className="btn btn-secondary" onClick={skipCurrentSlot}>
                        {chinese ? `跳过 #${currentIdx + 1}` : `Skip #${currentIdx + 1}`}
                    </button>
                )}
                <button type="button" className="btn btn-secondary" disabled={!history.length} onClick={undoLast}>
                    {chinese ? '撤销上一点' : 'Undo last point'}
                </button>
                <button type="button" className="btn btn-secondary" disabled={!markedCount} onClick={resetAll}>
                    {chinese ? '重新标记' : 'Start over'}
                </button>
                <button type="button" className="btn btn-primary panorama-dialog__apply" disabled={!fitted} onClick={() => onApply(fitted)}>
                    {continueToPlayers
                        ? (chinese ? `应用标定（${markedCount}点）并选择球员` : `Apply (${markedCount} pts) and pick a player`)
                        : (chinese ? `应用标定（${markedCount}点）` : `Apply calibration (${markedCount} pts)`)}
                </button>
            </footer>
        </dialog>,
        document.body,
    );
}
