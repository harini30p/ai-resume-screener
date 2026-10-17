import { useEffect, useState } from 'react';
import './App.css';
import { checkBackendHealth } from './api';
import DashboardView from './components/DashboardView';
import GenAIView from './components/GenAIView';
import Header from './components/Header';
import JobsView from './components/JobsView';
import MatchingView from './components/MatchingView';
import ResumesView from './components/ResumesView';
import Sidebar from './components/Sidebar';

export default function App() {
  const [currentView, setCurrentView] = useState('dashboard');
  const [activeResume, setActiveResume] = useState(null);
  const [targetJobId, setTargetJobId] = useState(null);

  const [backendOnline, setBackendOnline] = useState(false);
  const [refreshing, setRefreshing] = useState(false);
  const [mobileOpen, setMobileOpen] = useState(false);

  // Check backend health on mount and periodically
  const verifyHealth = async () => {
    const isHealthy = await checkBackendHealth();
    setBackendOnline(isHealthy);
  };

  useEffect(() => {
    let ignore = false;
    async function initialCheck() {
      const isHealthy = await checkBackendHealth();
      if (!ignore) {
        setBackendOnline(isHealthy);
      }
    }
    initialCheck();
    const interval = setInterval(verifyHealth, 15000);
    return () => {
      ignore = true;
      clearInterval(interval);
    };
  }, []);

  const handleRefresh = async () => {
    setRefreshing(true);
    await verifyHealth();
    setTimeout(() => {
      setRefreshing(false);
    }, 400);
  };

  const handleNavigate = (viewId, params = {}) => {
    if (params.selectedJobId) {
      setTargetJobId(params.selectedJobId);
    }
    if (params.targetJobId) {
      setTargetJobId(params.targetJobId);
    }
    setCurrentView(viewId);
    window.scrollTo({ top: 0, behavior: 'smooth' });
  };

  return (
    <div className="app-container">
      <Sidebar
        currentView={currentView}
        setCurrentView={setCurrentView}
        activeResume={activeResume}
        setActiveResume={setActiveResume}
        mobileOpen={mobileOpen}
        setMobileOpen={setMobileOpen}
      />

      <div className="main-wrapper">
        <Header
          currentView={currentView}
          backendOnline={backendOnline}
          onRefresh={handleRefresh}
          refreshing={refreshing}
          activeResume={activeResume}
          setMobileOpen={setMobileOpen}
        />

        <main className="content-area">
          {currentView === 'dashboard' && (
            <DashboardView onNavigate={handleNavigate} />
          )}

          {currentView === 'resumes' && (
            <ResumesView
              activeResume={activeResume}
              setActiveResume={setActiveResume}
              onNavigate={handleNavigate}
            />
          )}

          {currentView === 'jobs' && (
            <JobsView onNavigate={handleNavigate} />
          )}

          {currentView === 'matching' && (
            <MatchingView
              activeResume={activeResume}
              setActiveResume={setActiveResume}
              initialJobId={targetJobId}
              onNavigate={handleNavigate}
            />
          )}

          {currentView === 'genai' && (
            <GenAIView
              activeResume={activeResume}
              setActiveResume={setActiveResume}
              targetJobId={targetJobId}
              onNavigate={handleNavigate}
            />
          )}
        </main>
      </div>
    </div>
  );
}
