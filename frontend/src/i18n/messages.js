// Free-form errors from older workers may only exist in one language.
export function localizedMessage(value, lang, fallback) {
    if (typeof value !== 'string' || !value.trim()) return fallback;
    const containsHan = /[\u3400-\u9fff]/.test(value);
    return containsHan === (lang === 'zh') ? value : fallback;
}
