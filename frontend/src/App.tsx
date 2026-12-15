import React, { useEffect, useState } from "react";
import {
  Brain,
  Download,
  LogIn,
  MessageSquare,
  Mic2,
  Music,
  User as UserIcon,
  Users,
} from "lucide-react";
import {
  api,
  buildWsUrl,
  getBackendMode,
  getStoredToken,
  onBackendModeChange,
  refreshBackendMode,
  setStoredToken,
  type BackendMode,
} from "./api";
import { UserAvatar } from "./components/ScoreBadges";
import type { FactoryStatus, Performance, Song, User } from "./types";
import { AuthModal } from "./views/AuthModal";
import { CatalogView } from "./views/CatalogView";
import { CoachView } from "./views/CoachView";
import { MessagesView } from "./views/MessagesView";
import { ProfileView } from "./views/ProfileView";
import { ScoreModal } from "./views/ScoreModal";
import { SocialFeedView } from "./views/SocialFeedView";
import { StageView } from "./views/StageView";

type TabId = "catalog" | "stage" | "feed" | "coach" | "messages" | "profile";

interface BeforeInstallPromptEvent extends Event {
  prompt: () => Promise<void>;
  userChoice: Promise<{ outcome: "accepted" | "dismissed" }>;
}

export function App() {
  const [tab, setTab] = useState<TabId>("catalog");
  const [user, setUser] = useState<User | null>(null);
  const [demoUsers, setDemoUsers] = useState<User[]>([]);
  const [authOpen, setAuthOpen] = useState(false);

  const [songs, setSongs] = useState<Song[]>([]);
  const [factoryStatus, setFactoryStatus] = useState<FactoryStatus | null>(null);
  const [activeSong, setActiveSong] = useState<Song | null>(null);
  const [scoredPerf, setScoredPerf] = useState<Performance | null>(null);
  const [profileUsername, setProfileUsername] = useState<string>("voce_cantor");
  const [dmPeer, setDmPeer] = useState<User | null>(null);
  const [sharePerf, setSharePerf] = useState<Performance | null>(null);
  const [unreadCount, setUnreadCount] = useState(0);
  const [incomingMsgSignal, setIncomingMsgSignal] = useState(0);
  const [coachRefreshKey, setCoachRefreshKey] = useState(0);

  const [installPrompt, setInstallPrompt] = useState<BeforeInstallPromptEvent | null>(null);
  const [backendMode, setBackendMode] = useState<BackendMode | null>(null);
  const [reconnecting, setReconnecting] = useState(false);

  // Track backend reachability so we can warn the user instead of degrading silently.
  useEffect(() => {
    let alive = true;
    getBackendMode().then((m) => {
      if (alive) setBackendMode(m);
    });
    const off = onBackendModeChange((m) => setBackendMode(m));
    return () => {
      alive = false;
      off();
    };
  }, []);

  async function handleReconnectBackend() {
    setReconnecting(true);
    try {
      const m = await refreshBackendMode();
      setBackendMode(m);
    } finally {
      setReconnecting(false);
    }
  }

  // Capture PWA install prompt
  useEffect(() => {
    const handler = (e: Event) => {
      e.preventDefault();
      setInstallPrompt(e as BeforeInstallPromptEvent);
    };
    window.addEventListener("beforeinstallprompt", handler);
    return () => window.removeEventListener("beforeinstallprompt", handler);
  }, []);

  // Bootstrap initial user + catalog
  useEffect(() => {
    async function init() {
      try {
        const demos = await api.listDemoUsers();
        setDemoUsers(demos);
      } catch {
        // ignore
      }

      const token = getStoredToken();
      if (token) {
        try {
          const me = await api.getMe();
          setUser(me);
          setUnreadCount(me.unread_messages || 0);
          setProfileUsername(me.username);
        } catch {
          setStoredToken(null);
        }
      } else {
        // Auto-sign-in default local test profile so user can test immediately
        try {
          const res = await api.quickSwitchUser("voce_cantor");
          setStoredToken(res.token);
          setUser(res.user);
          setProfileUsername(res.user.username);
          const me = await api.getMe();
          setUnreadCount(me.unread_messages || 0);
        } catch {
          // ignore
        }
      }

      try {
        const featured = await api.getFeaturedCatalog();
        setSongs(featured);
        const firstReady = featured.find((s) => s.status === "ready");
        if (firstReady?.id) {
          setActiveSong(await api.getSong(firstReady.id));
        }
      } catch {
        // ignore
      }
    }
    init();
  }, []);

  // WebSocket for live song separation progress
  useEffect(() => {
    let ws: WebSocket | null = null;
    try {
      ws = new WebSocket(buildWsUrl("/ws/jobs"));
      ws.onmessage = (ev) => {
        try {
          const msg = JSON.parse(ev.data);
          if (msg.type === "song_progress") {
            setSongs((prev) =>
              prev.map((s) =>
                s.id === msg.song_id
                  ? {
                      ...s,
                      status: msg.status,
                      progress_pct: msg.progress_pct,
                      status_msg: msg.status_msg,
                    }
                  : s
              )
            );
            if (msg.status === "ready") {
              api
                .getSong(msg.song_id)
                .then((full) => {
                  setSongs((prev) => prev.map((s) => (s.id === full.id ? full : s)));
                })
                .catch(() => {});
            }
          } else if (msg.type === "factory_status") {
            setFactoryStatus(msg as FactoryStatus);
          }
        } catch {
          // ignore
        }
      };
    } catch {
      // ignore
    }
    return () => {
      ws?.close();
    };
  }, []);

  // WebSocket for live user Direct Messages
  useEffect(() => {
    const token = getStoredToken();
    if (!user || !token) return;
    let ws: WebSocket | null = null;
    try {
      ws = new WebSocket(buildWsUrl(`/ws/user/${encodeURIComponent(token)}`));
      ws.onmessage = (ev) => {
        try {
          const data = JSON.parse(ev.data);
          if (data.type === "dm") {
            setIncomingMsgSignal((n) => n + 1);
            setUnreadCount((c) => c + 1);
          }
        } catch {
          // ignore
        }
      };
    } catch {
      // ignore
    }
    return () => {
      ws?.close();
    };
  }, [user?.id]);

  async function openSongOnStage(songId: number) {
    try {
      const full = await api.getSong(songId);
      setActiveSong(full);
      setTab("stage");
    } catch {
      alert("Não foi possível carregar os arquivos da música.");
    }
  }

  function requireAuth(): boolean {
    if (user) return true;
    setAuthOpen(true);
    return false;
  }

  async function handleInstallPWA() {
    if (installPrompt) {
      await installPrompt.prompt();
      const choice = await installPrompt.userChoice;
      if (choice.outcome === "accepted") setInstallPrompt(null);
    } else {
      alert(
        "Para instalar como App no computador ou celular: clique no ícone de instalação na barra de endereço do navegador (Chrome/Edge) ou em 'Adicionar à tela inicial'."
      );
    }
  }

  const navItems: { id: TabId; label: string; icon: React.ReactNode; badge?: number }[] = [
    { id: "catalog", label: "Catálogo", icon: <Music className="w-5 h-5" /> },
    { id: "stage", label: "Palco", icon: <Mic2 className="w-5 h-5" /> },
    { id: "feed", label: "Comunidade", icon: <Users className="w-5 h-5" /> },
    { id: "coach", label: "IA & Evolução", icon: <Brain className="w-5 h-5" /> },
    { id: "messages", label: "Mensagens", icon: <MessageSquare className="w-5 h-5" />, badge: unreadCount },
    { id: "profile", label: "Perfil", icon: <UserIcon className="w-5 h-5" /> },
  ];

  return (
    <>
      {backendMode === "cloud-standalone" && (
        <div className="bg-amber-500/15 border-b border-amber-500/40 px-4 py-2.5 flex flex-wrap items-center gap-2 text-amber-100">
          <span className="text-xs sm:text-sm flex-1 min-w-[220px]">
            <strong>Modo básico ativo.</strong> O servidor de karaokê não está acessível, então as músicas usam
            prévias de ~30s e a remoção de voz é simples. Reconecte para ter músicas completas e voz isolada por IA.
          </span>
          <button
            onClick={handleReconnectBackend}
            disabled={reconnecting}
            className="px-3 py-1.5 rounded-xl bg-amber-500 text-black text-xs font-bold disabled:opacity-60"
          >
            {reconnecting ? "Reconectando..." : "Reconectar"}
          </button>
        </div>
      )}
      <div className="min-h-screen flex flex-col lg:flex-row pb-20 lg:pb-0">
      {/* Desktop Sidebar */}
      <aside className="hidden lg:flex lg:flex-col lg:w-64 lg:shrink-0 border-r border-white/10 bg-black/40 p-4 justify-between sticky top-0 h-screen">
        <div className="space-y-6">
          <div className="flex items-center gap-3 px-2 pt-1">
            <div className="w-10 h-10 rounded-2xl neon-gradient flex items-center justify-center shadow-lg shadow-pink-600/30">
              <Mic2 className="w-6 h-6 text-white" />
            </div>
            <div>
              <div className="font-black text-lg tracking-tight text-white">VozAtiva</div>
              <div className="text-[11px] text-pink-400 font-semibold">AI Karaokê PWA</div>
            </div>
          </div>

          <nav className="space-y-1.5">
            {navItems.map((item) => (
              <button
                key={item.id}
                onClick={() => {
                  if (item.id === "profile" && user) setProfileUsername(user.username);
                  setTab(item.id);
                }}
                className={`w-full px-3.5 py-2.5 rounded-2xl text-sm font-semibold flex items-center justify-between transition ${
                  tab === item.id
                    ? "bg-pink-600/20 text-white border border-pink-500/30"
                    : "text-slate-400 hover:text-white hover:bg-white/5"
                }`}
              >
                <span className="flex items-center gap-3">
                  {item.icon}
                  {item.label}
                </span>
                {item.badge && item.badge > 0 ? (
                  <span className="px-2 py-0.5 rounded-full bg-pink-600 text-[10px] font-bold text-white">
                    {item.badge}
                  </span>
                ) : null}
              </button>
            ))}
          </nav>
        </div>

        <div className="space-y-3">
          <button
            onClick={handleInstallPWA}
            className="w-full py-2.5 px-3 rounded-2xl bg-white/5 hover:bg-white/10 border border-white/10 text-xs font-semibold text-cyan-300 flex items-center justify-center gap-2 transition"
          >
            <Download className="w-4 h-4" /> Instalar App (PWA)
          </button>

          {user ? (
            <button
              onClick={() => setAuthOpen(true)}
              className="w-full p-2.5 rounded-2xl bg-white/5 hover:bg-white/10 border border-white/10 flex items-center gap-2.5 text-left transition"
            >
              <UserAvatar name={user.display_name} color={user.avatar_color} avatarUrl={user.avatar_url} size="sm" />
              <div className="min-w-0 flex-1">
                <div className="text-xs font-bold text-white truncate">{user.display_name}</div>
                <div className="text-[10px] text-slate-400 truncate">@{user.username} · Trocar conta</div>
              </div>
            </button>
          ) : (
            <button
              onClick={() => setAuthOpen(true)}
              className="w-full py-2.5 rounded-2xl neon-gradient text-white font-bold text-xs flex items-center justify-center gap-2"
            >
              <LogIn className="w-4 h-4" /> Entrar / Criar Perfil
            </button>
          )}
        </div>
      </aside>

      {/* Mobile Top Header */}
      <header className="lg:hidden sticky top-0 z-30 glass-card border-b border-white/10 px-4 py-3 flex items-center justify-between">
        <div className="flex items-center gap-2.5">
          <div className="w-8 h-8 rounded-xl neon-gradient flex items-center justify-center">
            <Mic2 className="w-4 h-4 text-white" />
          </div>
          <span className="font-black text-base text-white">VozAtiva AI</span>
        </div>
        <div className="flex items-center gap-2">
          <button
            onClick={handleInstallPWA}
            className="px-2.5 py-1.5 rounded-xl bg-white/10 text-[11px] font-semibold text-cyan-300 flex items-center gap-1"
          >
            <Download className="w-3.5 h-3.5" /> App
          </button>
          <button
            onClick={() => setAuthOpen(true)}
            className="px-2.5 py-1.5 rounded-xl bg-white/10 text-xs font-semibold text-white flex items-center gap-1.5"
          >
            {user ? `@${user.username}` : "Entrar"}
          </button>
        </div>
      </header>

      {/* Main View Content */}
      <main className="flex-1 p-4 md:p-6 lg:p-8 max-w-7xl w-full mx-auto">
        {tab === "catalog" && (
          <CatalogView
            songs={songs}
            onSongsChange={setSongs}
            onSelectSongToSing={openSongOnStage}
            factoryStatus={factoryStatus}
            onFactoryChange={setFactoryStatus}
          />
        )}

        {tab === "stage" && (
          activeSong ? (
            <StageView
              song={activeSong}
              onBack={() => setTab("catalog")}
              onScored={(perf) => {
                setScoredPerf(perf);
                setCoachRefreshKey((k) => k + 1);
              }}
              requireAuth={requireAuth}
            />
          ) : (
            <div className="glass-card rounded-3xl p-10 text-center space-y-4">
              <Mic2 className="w-12 h-12 text-pink-500 mx-auto" />
              <h2 className="text-xl font-bold text-white">Escolha uma música no Catálogo</h2>
              <p className="text-sm text-slate-400">
                Selecione qualquer música pronta ou peça para a IA remover a voz automaticamente.
              </p>
              <button
                onClick={() => setTab("catalog")}
                className="px-5 py-2.5 rounded-xl neon-gradient text-white font-bold text-sm"
              >
                Ir para o Catálogo
              </button>
            </div>
          )
        )}

        {tab === "feed" && (
          <SocialFeedView
            onOpenProfile={(uname) => {
              setProfileUsername(uname);
              setTab("profile");
            }}
            onSingSong={openSongOnStage}
            onSharePerformance={(perf) => {
              setSharePerf(perf);
              setTab("messages");
            }}
            requireAuth={requireAuth}
          />
        )}

        {tab === "coach" && <CoachView refreshKey={coachRefreshKey} />}

        {tab === "messages" && (
          <MessagesView
            currentUser={user}
            initialPeer={dmPeer}
            sharePerf={sharePerf}
            onClearSharePerf={() => setSharePerf(null)}
            incomingSignal={incomingMsgSignal}
            onMessagesRead={() => setUnreadCount(0)}
          />
        )}

        {tab === "profile" && (
          <ProfileView
            username={profileUsername || user?.username || "voce_cantor"}
            currentUser={user}
            onProfileUpdated={(u) => setUser(u)}
            onMessageUser={(peer) => {
              setDmPeer(peer);
              setTab("messages");
            }}
            onSingSong={openSongOnStage}
            requireAuth={requireAuth}
          />
        )}
      </main>

      {/* Mobile Bottom Nav */}
      <nav className="lg:hidden fixed bottom-0 inset-x-0 z-30 glass-card border-t border-white/10 px-2 py-1.5 flex justify-around">
        {navItems.map((item) => (
          <button
            key={item.id}
            onClick={() => {
              if (item.id === "profile" && user) setProfileUsername(user.username);
              setTab(item.id);
            }}
            className={`relative flex flex-col items-center gap-0.5 px-2 py-1 rounded-xl text-[10px] font-semibold ${
              tab === item.id ? "text-pink-400" : "text-slate-400"
            }`}
          >
            {item.icon}
            <span>{item.label.split(" ")[0]}</span>
            {item.badge && item.badge > 0 ? (
              <span className="absolute top-0 right-1 w-4 h-4 rounded-full bg-pink-600 text-[9px] text-white flex items-center justify-center">
                {item.badge}
              </span>
            ) : null}
          </button>
        ))}
      </nav>

      {/* Modals */}
      <AuthModal
        open={authOpen}
        onClose={() => setAuthOpen(false)}
        demoUsers={demoUsers}
        onAuthenticated={async (u) => {
          setUser(u);
          setProfileUsername(u.username);
          try {
            const me = await api.getMe();
            setUnreadCount(me.unread_messages || 0);
          } catch {
            // ignore
          }
        }}
      />

      {scoredPerf && (
        <ScoreModal
          performance={scoredPerf}
          onClose={() => setScoredPerf(null)}
          onShareToDM={(perf) => {
            setScoredPerf(null);
            setSharePerf(perf);
            setTab("messages");
          }}
          onModelUpdated={() => setCoachRefreshKey((k) => k + 1)}
        />
      )}
      </div>
    </>
  );
}

export default App;
