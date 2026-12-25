import { localizedMessage } from '../i18n/messages';
import { useState, useCallback, useRef } from 'react';
import { useNavigate, useLocation } from 'react-router-dom';
import { useDropzone } from 'react-dropzone';
import { motion, AnimatePresence } from 'framer-motion';
import toast from 'react-hot-toast';
import { HiCloudArrowUp, HiPlay, HiArrowRight, HiXMark, HiUser, HiUsers } from 'react-icons/hi2';
import { uploadVideo } from '../services/api';
import { compressVideoIfNeeded, abortCompression } from '../utils/compressVideo';
import { useProgress } from '../components/ProgressBar';
import StepNav from '../components/StepNav';
import { useLanguage } from '../i18n/LanguageContext';
import { MODE_PLAYER, MODE_COACH, resolveMode, saveMode } from '../lib/workspaceMode';
import './Upload.css';

export default function Upload() {
    const { lang, t } = useLanguage();
    const location = useLocation();
    const [mode, setMode] = useState(() => resolveMode({ search: location.search, state: location.state }));
    const zh = lang === 'zh';
    const switchMode = (nextMode) => {
        setMode(saveMode(nextMode));
    };
    const [file, setFile] = useState(null);
    const [preview, setPreview] = useState(null);
    const [uploadPct, setUploadPct] = useState(0);
    const [isCompressing, setIsCompressing] = useState(false);
    const [compressPct, setCompressPct] = useState(0);
    const [uploadSuccess, setUploadSuccess] = useState(false);
    const [uploadedVideoId, setUploadedVideoId] = useState(null);
    const abortRef = useRef(false);
    const navigate = useNavigate();
    const { start, done } = useProgress();

    const clearFile = () => {
        setFile(null);
        if (preview) URL.revokeObjectURL(preview);
        setPreview(null);
        setUploadSuccess(false);
        setUploadPct(0);
        setCompressPct(0);
        setIsCompressing(false);
    };

    const handleCancel = (e) => {
        e.stopPropagation();
        abortRef.current = true;
        abortCompression();
        clearFile();
    };

    const onDrop = useCallback(async (acceptedFiles) => {
        if (!acceptedFiles.length) return;
        const f = acceptedFiles[0];
        setFile(f);
        setPreview(URL.createObjectURL(f));
        setUploadPct(0);
        setCompressPct(0);
        setUploadSuccess(false);
        abortRef.current = false;

        let finalFile = f;
        start();

        // 1. 本地压缩预处理
        //    - 若大于 2.5GB，强制压缩
        //    - 若在 1GB ~ 2.5GB 之间，且文件名不包含 _compressed，压缩
        //    - 若小于 1GB，跳过压缩
        const isAlreadyCompressed = f.name.toLowerCase().includes('_compressed');
        const isOver2_5GB = f.size > 2.5 * 1024 * 1024 * 1024;
        const isOver1GB = f.size > 1024 * 1024 * 1024;
        
        if (isOver2_5GB || (isOver1GB && !isAlreadyCompressed)) {
            setIsCompressing(true);
            const compressToastId = toast.loading(t('upload.localOptimizing'));
            try {
                finalFile = await compressVideoIfNeeded(f, (pct) => {
                    if (abortRef.current) abortCompression();
                    setCompressPct(pct);
                    toast.loading(`${t('upload.localOptimizing')} ${pct}%`, { id: compressToastId });
                });
                if (abortRef.current) return;
                toast.success(t('upload.localOptimized'), { id: compressToastId });
            } catch (err) {
                console.warn('AI Pre-processing skipped or failed, uploading original file:', err);
                toast(t('upload.skipLocalOptimizing'), { id: compressToastId, duration: 4000 });
                finalFile = f;
            }
            setIsCompressing(false);
        }

        // 2. 上传处理
        const tStart = Date.now();
        const toastId = toast.loading(t('upload.uploadingWithTime', { time: '00:00' }));
        const tickHandle = setInterval(() => {
            const sec = Math.floor((Date.now() - tStart) / 1000);
            const mm = String(Math.floor(sec / 60)).padStart(2, '0');
            const ss = String(sec % 60).padStart(2, '0');
            toast.loading(t('upload.uploadingWithTime', { time: `${mm}:${ss}` }), { id: toastId });
        }, 1000);
        try {
            const data = await uploadVideo(finalFile, (pct) => {
                setUploadPct(pct);
            });
            clearInterval(tickHandle);
            done();
            setUploadSuccess(true);
            setUploadedVideoId(data.session_id || data.video_id);
            toast.success(t('upload.uploadComplete'), { id: toastId });
        } catch (err) {
            clearInterval(tickHandle);
            console.error('Upload failed', err);
            done();
            setFile(null);
            setPreview(null);
            toast.error(
                localizedMessage(err?.response?.data?.detail || err?.message, lang, t('upload.uploadFailed')),
                { id: toastId }
            );
        }
    }, [start, done, t]);

    const { getRootProps, getInputProps, isDragActive } = useDropzone({
        onDrop,
        accept: { 'video/*': ['.mp4', '.mov', '.avi', '.mkv'] },
        maxFiles: 1,
    });


    const goToTrim = () => {
        if (!uploadSuccess || !uploadedVideoId) return;
        // Upload → MatchPeriods (Trimmer) → MultiSegmentConfig / Coach Team Analysis → Dashboard
        navigate(`/trim?sessionId=${encodeURIComponent(uploadedVideoId)}&mode=${encodeURIComponent(mode)}`, {
            state: { videoId: uploadedVideoId, sessionId: uploadedVideoId, mode },
        });
    };

    return (
        <div className="page-container upload-page">
            <div className="bg-grid" />
            <StepNav />

            <motion.div
                className="upload-page__header"
                initial={{ opacity: 0, y: -20 }}
                animate={{ opacity: 1, y: 0 }}
            >
                <div style={{
                    display: 'inline-flex', alignItems: 'center', gap: 6, marginBottom: 12,
                    padding: 4, borderRadius: 999,
                    background: 'rgba(15, 23, 42, 0.78)', border: '1px solid rgba(148, 163, 184, 0.22)',
                }}>
                    <button
                        type="button"
                        onClick={() => switchMode(MODE_PLAYER)}
                        style={{
                            display: 'inline-flex', alignItems: 'center', gap: 5,
                            padding: '5px 12px', borderRadius: 999, border: 'none', cursor: 'pointer',
                            fontSize: '0.8rem', fontWeight: 600,
                            background: mode === MODE_PLAYER ? 'rgba(16, 185, 129, 0.22)' : 'transparent',
                            color: mode === MODE_PLAYER ? '#6ee7b7' : '#94a3b8',
                        }}
                    >
                        <HiUser /> {zh ? '球员个人版' : 'Player Mode'}
                    </button>
                    <button
                        type="button"
                        onClick={() => switchMode(MODE_COACH)}
                        style={{
                            display: 'inline-flex', alignItems: 'center', gap: 5,
                            padding: '5px 12px', borderRadius: 999, border: 'none', cursor: 'pointer',
                            fontSize: '0.8rem', fontWeight: 600,
                            background: mode === MODE_COACH ? 'rgba(56, 189, 248, 0.22)' : 'transparent',
                            color: mode === MODE_COACH ? '#7dd3fc' : '#94a3b8',
                        }}
                    >
                        <HiUsers /> {zh ? '教练战术版' : 'Coach Mode'}
                    </button>
                </div>
                <h1>{t('upload.title')}</h1>
                <p>{mode === MODE_COACH
                    ? (zh ? '上传比赛录像，无需选人即可快速生成全队战术与片段复盘。' : 'Upload match footage for fast team-wide tactical & clip analysis.')
                    : t('upload.subtitle')}</p>
            </motion.div>

            <AnimatePresence mode="wait">
                {!file ? (
                    <motion.div
                        key="dropzone"
                        {...getRootProps()}
                        className={`upload-zone ${isDragActive ? 'upload-zone--active' : ''}`}
                        initial={{ opacity: 0, scale: 0.95 }}
                        animate={{ opacity: 1, scale: 1 }}
                        exit={{ opacity: 0, scale: 0.95 }}
                        transition={{ duration: 0.3 }}
                    >
                        <input {...getInputProps()} />
                        <motion.div
                            animate={{ y: [0, -8, 0] }}
                            transition={{ duration: 2, repeat: Infinity, ease: 'easeInOut' }}
                        >
                            <HiCloudArrowUp className="upload-zone__icon" />
                        </motion.div>
                        <p className="upload-zone__text">
                            {isDragActive
                                ? (lang === 'zh' ? '松开以开始上传…' : 'Drop video here…')
                                : (lang === 'zh' ? '拖拽视频文件至此处，或点击浏览' : 'Drag video file here, or click to browse')}
                        </p>
                        <span className="upload-zone__hint">
                            {t('upload.supportedFormats')}
                        </span>
                    </motion.div>
                ) : (
                    <motion.div
                        key="preview"
                        className="upload-preview"
                        initial={{ opacity: 0, y: 20 }}
                        animate={{ opacity: 1, y: 0 }}
                        exit={{ opacity: 0, y: -20 }}
                    >
                        <div className="upload-preview__video-wrap">
                            <video src={preview} controls className="upload-preview__video" />
                            <button
                                className="upload-preview__clear"
                                onClick={handleCancel}
                                title={t('upload.cancelRemove')}
                                aria-label={t('upload.cancelRemove')}
                            >
                                <HiXMark />
                            </button>
                        </div>

                        <div className="upload-preview__info">
                            <div className="upload-preview__meta">
                                <HiPlay className="upload-preview__meta-icon" />
                                <div>
                                    <p className="upload-preview__filename">{file.name}</p>
                                    <p className="upload-preview__filesize">
                                        {(file.size / (1024 * 1024)).toFixed(1)} MB
                                        {!uploadSuccess && (
                                            isCompressing
                                                ? (lang === 'zh' ? ` · 预处理: ${compressPct}%` : ` · Optimizing: ${compressPct}%`)
                                                : (lang === 'zh' ? ` · 上传中 (${uploadPct}%)` : ` · Uploading (${uploadPct}%)`)
                                        )}
                                    </p>
                                </div>
                            </div>
                            <button
                                className={`btn ${uploadSuccess ? 'btn-success' : 'btn-primary'}`}
                                onClick={goToTrim}
                                disabled={!uploadSuccess || isCompressing}
                            >
                                {uploadSuccess
                                    ? t('upload.continueToTrim')
                                    : (isCompressing
                                        ? (lang === 'zh' ? '正在预处理…' : 'Optimizing…')
                                        : (lang === 'zh' ? '正在上传…' : 'Uploading…'))}
                                <HiArrowRight />
                            </button>
                        </div>
                    </motion.div>
                )}
            </AnimatePresence>
        </div>
    );
}
