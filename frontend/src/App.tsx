import React, { useState, useEffect } from 'react';
import axios from 'axios';
import { 
  Ticket, 
  RefreshCw, 
  CheckCircle, 
  AlertCircle, 
  History, 
  BarChart3,
  Bot,
  ChevronRight,
  ShieldCheck,
  Terminal as TerminalIcon
} from 'lucide-react';
import { motion, AnimatePresence } from 'framer-motion';

const API_BASE = import.meta.env.VITE_API_URL || '';

interface HistoryItem {
  step: number;
  action: string;
  parameters?: any;
  observation: string;
  reward: number;
  done: boolean;
}

interface State {
  task_id: string | null;
  current_step: number;
  done: boolean;
  submission: any;
  episode_reward: number;
  ticket: any;
  history: HistoryItem[];
  max_steps: number;
}

const App: React.FC = () => {
  const [state, setState] = useState<State | null>(null);
  const [loading, setLoading] = useState(true);
  const [tasks, setTasks] = useState<string[]>([]);
  const [selectedTask, setSelectedTask] = useState('task_easy');
  const [activeTab, setActiveTab] = useState<'ticket' | 'history' | 'debug'>('ticket');

  const fetchState = async () => {
    try {
      const res = await axios.get(`${API_BASE}/api/state`);
      setState(res.data);
    } catch (err) {
      console.error("Failed to fetch state", err);
    } finally {
      setLoading(false);
    }
  };

  const fetchTasks = async () => {
    try {
      const res = await axios.get(`${API_BASE}/api/tasks`);
      setTasks(res.data.tasks || []);
    } catch (err) {
      console.error("Failed to fetch tasks", err);
    }
  };

  useEffect(() => {
    fetchState();
    fetchTasks();
    const interval = setInterval(fetchState, 3000);
    return () => clearInterval(interval);
  }, []);

  const handleReset = async () => {
    setLoading(true);
    try {
      await axios.post(`${API_BASE}/reset`, { task_id: selectedTask });
      await fetchState();
    } catch (err) {
      alert("Failed to reset environment");
    } finally {
      setLoading(false);
    }
  };

  const handleManualAction = async (action: string, params: any) => {
    try {
      await axios.post(`${API_BASE}/step`, { action, parameters: params });
      await fetchState();
    } catch (err) {
      alert("Action failed");
    }
  };

  if (loading && !state) {
    return (
      <div className="loading-screen">
        <RefreshCw className="animate-spin" size={48} />
        <p>Initializing AI Environment...</p>
      </div>
    );
  }

  const progress = state ? (state.current_step / state.max_steps) * 100 : 0;
  const score = state ? state.episode_reward * 100 : 0;

  return (
    <div className="app-container">
      {/* Header */}
      <header className="glass-header">
        <div className="logo">
          <Bot className="text-blue-400" size={32} />
          <h1>SupportAI <span>Triage</span></h1>
        </div>
        <div className="status-pills">
          <div className={`pill ${state?.done ? 'done' : 'active'}`}>
            {state?.done ? <CheckCircle size={16} /> : <RefreshCw size={16} className="animate-spin" />}
            {state?.done ? 'Episode Complete' : 'Active Training'}
          </div>
          <div className="pill score">
            <BarChart3 size={16} />
            Score: {score.toFixed(1)}%
          </div>
        </div>
      </header>

      <main>
        {/* Left Sidebar - Task Control */}
        <section className="controls glass-panel">
          <h2><TerminalIcon size={20} /> Controls</h2>
          <div className="control-group">
            <label>Select Task Environment</label>
            <select value={selectedTask} onChange={(e) => setSelectedTask(e.target.value)}>
              {tasks.map(t => <option key={t} value={t}>{t.replace('task_', '').toUpperCase()}</option>)}
            </select>
            <button className="btn-primary" onClick={handleReset}>
              <RefreshCw size={18} /> Reset Episode
            </button>
          </div>

          <div className="stats">
            <div className="stat-card">
              <span className="label">Step</span>
              <span className="value">{state?.current_step} / {state?.max_steps}</span>
              <div className="progress-bar">
                <div className="fill" style={{ width: `${progress}%` }}></div>
              </div>
            </div>
          </div>

          <div className="manual-actions">
            <label>Manual Override (Debug)</label>
            <div className="btn-grid">
              <button onClick={() => handleManualAction('read_ticket', {})}>Read Ticket</button>
              <button className="btn-success" onClick={() => handleManualAction('submit', {})}>Submit Triage</button>
            </div>
          </div>
        </section>

        {/* Center - Ticket View */}
        <section className="content glass-panel">
          <div className="tabs">
            <button className={activeTab === 'ticket' ? 'active' : ''} onClick={() => setActiveTab('ticket')}>
              <Ticket size={18} /> Ticket Details
            </button>
            <button className={activeTab === 'history' ? 'active' : ''} onClick={() => setActiveTab('history')}>
              <History size={18} /> Action Log
            </button>
            <button className={activeTab === 'debug' ? 'active' : ''} onClick={() => setActiveTab('debug')}>
              <TerminalIcon size={18} /> RAW State
            </button>
          </div>

          <div className="tab-content">
            <AnimatePresence mode="wait">
              {activeTab === 'ticket' && (
                <motion.div 
                  key="ticket"
                  initial={{ opacity: 0, y: 10 }}
                  animate={{ opacity: 1, y: 0 }}
                  exit={{ opacity: 0, y: -10 }}
                  className="ticket-view"
                >
                  {state?.ticket ? (
                    <>
                      <div className="ticket-header">
                        <span className="id">#{state.ticket.id}</span>
                        <h3>{state.ticket.subject}</h3>
                      </div>
                      <div className="ticket-body">
                        {state.ticket.body}
                      </div>
                      <div className="triage-status">
                         <h4>Agent Triage Progress</h4>
                         <div className="submission-grid">
                           {Object.entries(state.submission).map(([k, v]) => (
                             <div key={k} className="submission-pill">
                               <span className="key">{k}:</span>
                               <span className="val">{String(v)}</span>
                             </div>
                           ))}
                           {Object.keys(state.submission).length === 0 && <p className="empty">No fields triaged yet...</p>}
                         </div>
                      </div>
                    </>
                  ) : (
                    <div className="empty-state">
                      <AlertCircle size={48} />
                      <p>No active ticket. Please reset the environment.</p>
                    </div>
                  )}
                </motion.div>
              )}

              {activeTab === 'history' && (
                <motion.div 
                  key="history"
                  initial={{ opacity: 0, y: 10 }}
                  animate={{ opacity: 1, y: 0 }}
                  exit={{ opacity: 0, y: -10 }}
                  className="history-list"
                >
                  {state?.history.map((item, i) => (
                    <div key={i} className={`history-item ${item.action}`}>
                      <div className="item-header">
                        <span className="step">Step {item.step}</span>
                        <span className="action">{item.action}</span>
                        <span className="reward">+{item.reward.toFixed(4)}</span>
                      </div>
                      <div className="item-obs">{item.observation}</div>
                    </div>
                  )).reverse()}
                </motion.div>
              )}

              {activeTab === 'debug' && (
                <motion.pre 
                  key="debug"
                  initial={{ opacity: 0 }}
                  animate={{ opacity: 1 }}
                  className="debug-view"
                >
                  {JSON.stringify(state, null, 2)}
                </motion.pre>
              )}
            </AnimatePresence>
          </div>
        </section>

        {/* Right Sidebar - Insight */}
        <section className="insights glass-panel">
          <h2><ShieldCheck size={20} /> Integrity Scan</h2>
          <div className="insight-card">
             {state?.done ? (
               <div className="result success">
                 <CheckCircle size={32} />
                 <div>
                   <h4>Triage Finalized</h4>
                   <p>Accuracy Score: {(state.episode_reward * 100).toFixed(1)}%</p>
                 </div>
               </div>
             ) : (
               <div className="result pending">
                 <RefreshCw size={32} className="animate-spin" />
                 <div>
                   <h4>Analysis in Progress</h4>
                   <p>Agent is evaluating data entities...</p>
                 </div>
               </div>
             )}
          </div>
          
          <div className="quick-help">
            <h4>Environment Rules</h4>
            <ul>
              <li><ChevronRight size={14} /> Correct category is vital</li>
              <li><ChevronRight size={14} /> Priority based on impact</li>
              <li><ChevronRight size={14} /> Hard tasks require escalation</li>
            </ul>
          </div>
        </section>
      </main>

      <footer className="footer">
        <p>Built with OpenEnv Core & Antigravity</p>
      </footer>
    </div>
  );
};

export default App;
