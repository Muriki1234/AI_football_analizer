import { useState } from 'react';
import { Link, useLocation, useNavigate } from 'react-router-dom';
import { IoFootball } from 'react-icons/io5';
import { HiHome } from 'react-icons/hi2';
import toast from 'react-hot-toast';
import { useAuth } from '../auth/AuthContext';
import { useLanguage } from '../i18n/LanguageContext';

export default function AccountMenu() {
    const { user, loading, signOut } = useAuth();
    const { lang, toggleLang, t } = useLanguage();
    const location = useLocation();
    const navigate = useNavigate();
    const [busy, setBusy] = useState(false);

    const isAuthRoute = /^\/(login|auth|reset-password)(\/|$)/.test(location.pathname);

    const logout = async () => {
        setBusy(true);
        try { await signOut(); navigate('/login', { replace: true }); }
        catch { toast.error(t('common.signOutError')); }
        finally { setBusy(false); }
    };

    const LangSwitch = (
        <button type="button" className="lang-btn" onClick={toggleLang}
            lang={lang === 'zh' ? 'en' : 'zh'}
            style={{ padding: '6px 14px', borderRadius: 16, background: '#2563eb', color: 'white', border: 0, cursor: 'pointer' }}>
            {lang === 'zh' ? 'English' : '中文'}
        </button>
    );

    if (loading || isAuthRoute) {
        return (
            <nav className="account-menu" aria-label={lang === 'zh' ? '语言' : 'Language'}>
                <div className="account-menu__left">
                    <Link to="/" className="account-menu__brand">
                        <IoFootball className="account-menu__logo-icon" />
                        <span>FootNova AI</span>
                    </Link>
                </div>
                <div className="account-menu__right">
                    {LangSwitch}
                </div>
            </nav>
        );
    }

    return (
        <nav className="account-menu" aria-label={lang === 'zh' ? '账户' : 'Account'}>
            <div className="account-menu__left">
                <Link to="/" className="account-menu__brand">
                    <IoFootball className="account-menu__logo-icon" />
                    <span>FootNova AI</span>
                </Link>
                <Link to="/" className="account-menu__home-link" title={t('common.home')}>
                    <HiHome />
                    <span>{t('common.home')}</span>
                </Link>
            </div>
            <div className="account-menu__right">
                {user ? (
                    <>
                        <span className="account-menu__identity" title={user.email || user.phone}>
                            {user.email || `+${user.phone?.replace(/^\+/, '')}`}
                        </span>
                        <Link to="/sessions">{t('common.myAnalyses')}</Link>
                        {user.email && <Link to="/reset-password">{t('common.password')}</Link>}
                        <button type="button" disabled={busy} onClick={logout}>
                            {busy ? t('common.signingOut') : t('common.signOut')}
                        </button>
                    </>
                ) : (
                    <Link className="btn btn-ghost" to="/login">{t('common.signIn')}</Link>
                )}
                {LangSwitch}
            </div>
        </nav>
    );
}
