export const MODE_PLAYER = 'player';
export const MODE_COACH = 'coach';
const STORAGE_KEY = 'footnova_workspace_mode';

export function normalizeMode(value) {
    return String(value || '').toLowerCase() === MODE_COACH ? MODE_COACH : MODE_PLAYER;
}

export function getSavedMode() {
    try {
        const val = window.localStorage.getItem(STORAGE_KEY);
        if (val === MODE_COACH || val === MODE_PLAYER) return val;
    } catch {
        // ignore storage errors
    }
    return MODE_PLAYER;
}

export function saveMode(mode) {
    const normalized = normalizeMode(mode);
    try {
        window.localStorage.setItem(STORAGE_KEY, normalized);
    } catch {
        // ignore storage errors
    }
    return normalized;
}

export function resolveMode({ search = '', state = null, session = null } = {}) {
    try {
        const q = new URLSearchParams(search).get('mode');
        if (q === MODE_COACH || q === MODE_PLAYER) return q;
    } catch {
        // ignore malformed search string
    }
    if (state?.mode === MODE_COACH || state?.mode === MODE_PLAYER) return state.mode;
    if (session?.analysis_mode === MODE_COACH || session?.analysis_mode === MODE_PLAYER) {
        return session.analysis_mode;
    }
    return getSavedMode();
}
