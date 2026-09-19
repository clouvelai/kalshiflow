import { useState, useEffect, useRef, useCallback } from 'react';

/**
 * useArbWebSocket - WebSocket hook for the V3 Agent-First Arb Dashboard
 *
 * 8 message types:
 *   state          — Full snapshot every 5s (markets + portfolio + captain status)
 *   agent_cycle    — Cycle start/complete with duration
 *   agent_action   — Tool call details (name + args)
 *   order_update   — Order placed/filled/cancelled
 *   decision       — Decision journal entry
 *   discovery      — Markets discovered/evicted
 *   captain_paused — Captain pause state change
 *   connection     — Connection established
 *   ping/pong      — Keepalive
 */

const INITIAL_TRADING_STATE = {
  balance: 0,
  positions: [],
  open_orders: [],
  portfolio_value: 0,
  position_count: 0,
  order_count: 0,
};

export const useArbWebSocket = () => {
  const [connectionStatus, setConnectionStatus] = useState('connecting');
  const [tradingState, setTradingState] = useState(INITIAL_TRADING_STATE);
  const [agentMessages, setAgentMessages] = useState([]);
  const [events, setEvents] = useState(new Map());
  const [captainPaused, setCaptainPaused] = useState(false);
  const [captainStatus, setCaptainStatus] = useState(null);

  const wsRef = useRef(null);
  const reconnectTimeoutRef = useRef(null);
  const lastPingRef = useRef(Date.now());
  const heartbeatIntervalRef = useRef(null);

  const handleMessage = useCallback((data, ws) => {
    switch (data.type) {
      case 'state': {
        // Full snapshot: markets + portfolio + captain
        if (data.data) {
          const d = data.data;

          // Update markets (events map)
          if (d.markets?.events) {
            setEvents(() => {
              const next = new Map();
              d.markets.events.forEach(event => {
                next.set(event.event_ticker, {
                  ...event,
                  updated_at: Date.now(),
                });
              });
              return next;
            });
          }

          // Update portfolio
          if (d.portfolio) {
            setTradingState(prev => ({
              ...prev,
              balance: d.portfolio.balance_cents ?? prev.balance,
              portfolio_value: d.portfolio.total_exposure_cents ?? prev.portfolio_value,
              position_count: d.portfolio.position_count ?? prev.position_count,
              order_count: d.portfolio.order_count ?? prev.order_count,
              positions: d.portfolio.positions || prev.positions,
              open_orders: d.portfolio.orders || prev.open_orders,
            }));
          }

          // Update captain status
          if (d.captain) {
            setCaptainStatus(d.captain);
            setCaptainPaused(d.captain.paused ?? false);
          }
        }
        break;
      }

      case 'agent_cycle': {
        if (data.data) {
          const d = data.data;
          const msg = {
            id: `cycle-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
            type: 'agent_message',
            subtype: 'cycle',
            phase: d.phase,
            text: d.phase === 'start'
              ? `Cycle ${d.cycle} starting...`
              : `Cycle ${d.cycle} complete (${d.duration}s, ${d.tool_calls || 0} tool calls)`,
            timestamp: new Date().toISOString(),
          };
          setAgentMessages(prev => [msg, ...prev].slice(0, 200));

          if (d.phase === 'complete') {
            setCaptainStatus(prev => ({
              ...prev,
              cycle: d.cycle,
              last_cycle_duration: d.duration,
            }));
          }
        }
        break;
      }

      case 'agent_action': {
        if (data.data) {
          const d = data.data;
          const msg = {
            id: `action-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
            type: 'agent_message',
            subtype: 'tool_call',
            tool_name: d.tool,
            tool_input: d.args,
            text: `${d.tool}(${Object.entries(d.args || {}).map(([k, v]) => `${k}=${JSON.stringify(v)}`).join(', ')})`,
            timestamp: new Date().toISOString(),
          };
          setAgentMessages(prev => [msg, ...prev].slice(0, 200));
        }
        break;
      }

      case 'order_update': {
        if (data.data) {
          const d = data.data;
          const msg = {
            id: `order-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
            type: 'agent_message',
            subtype: 'order',
            text: d.action === 'placed'
              ? `Order ${d.action}: ${d.ticker} ${d.side} ${d.qty}@${d.price}c — ${d.reasoning || ''}`
              : `Order ${d.action}: ${d.order_id}`,
            ticker: d.ticker,
            side: d.side,
            price: d.price,
            order_id: d.order_id,
            timestamp: new Date().toISOString(),
          };
          setAgentMessages(prev => [msg, ...prev].slice(0, 200));
        }
        break;
      }

      case 'decision': {
        if (data.data) {
          const d = data.data;
          const msg = {
            id: `decision-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
            type: 'agent_message',
            subtype: 'decision',
            text: `Decision: ${d.action} ${d.ticker} ${d.side}@${d.price}c — ${d.reasoning || ''}`,
            timestamp: new Date().toISOString(),
          };
          setAgentMessages(prev => [msg, ...prev].slice(0, 200));
        }
        break;
      }

      case 'discovery': {
        if (data.data) {
          const d = data.data;
          const msg = {
            id: `discovery-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
            type: 'agent_message',
            subtype: 'discovery',
            text: `Discovery: ${d.new_tickers?.length || 0} new tickers, ${d.total_events || 0} events tracked`,
            timestamp: new Date().toISOString(),
          };
          setAgentMessages(prev => [msg, ...prev].slice(0, 200));
        }
        break;
      }

      case 'captain_paused': {
        if (data.data != null) {
          setCaptainPaused(data.data.paused);
        }
        break;
      }

      case 'connection':
        break;

      case 'ping': {
        lastPingRef.current = Date.now();
        if (ws.readyState === WebSocket.OPEN) {
          ws.send(JSON.stringify({ type: 'pong', timestamp: Date.now() }));
        }
        break;
      }

      default:
        break;
    }
  }, []);

  const connectWebSocket = useCallback(() => {
    if (reconnectTimeoutRef.current) {
      clearTimeout(reconnectTimeoutRef.current);
      reconnectTimeoutRef.current = null;
    }

    if (
      wsRef.current?.readyState === WebSocket.OPEN ||
      wsRef.current?.readyState === WebSocket.CONNECTING
    ) {
      return;
    }

    try {
      const backendPort =
        import.meta.env.VITE_V3_BACKEND_PORT ||
        import.meta.env.VITE_BACKEND_PORT ||
        '8005';
      const wsProtocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';

      let wsUrl;
      const envUrl = import.meta.env.VITE_V3_BACKEND_URL;
      if (envUrl) {
        const host = envUrl.replace(/^(https?|wss?):\/\//, '');
        wsUrl = `${wsProtocol}//${host}/v3/ws`;
      } else {
        wsUrl = `${wsProtocol}//localhost:${backendPort}/v3/ws`;
      }
      const ws = new WebSocket(wsUrl);

      ws.onopen = () => {
        setConnectionStatus('connected');
        setAgentMessages([]);
      };

      ws.onmessage = (event) => {
        try {
          const data = JSON.parse(event.data);
          handleMessage(data, ws);
        } catch (err) {
          console.error('[useArbWebSocket] Parse error:', err);
        }
      };

      ws.onerror = () => {
        setConnectionStatus('error');
      };

      ws.onclose = (event) => {
        setConnectionStatus('disconnected');
        wsRef.current = null;
        if (event.code !== 1000) {
          reconnectTimeoutRef.current = setTimeout(connectWebSocket, 3000);
        }
      };

      wsRef.current = ws;
    } catch (err) {
      console.error('[useArbWebSocket] Connect failed:', err);
      setConnectionStatus('error');
    }
  }, [handleMessage]);

  useEffect(() => {
    connectWebSocket();
    return () => {
      if (reconnectTimeoutRef.current) clearTimeout(reconnectTimeoutRef.current);
      if (wsRef.current) wsRef.current.close();
    };
  }, [connectWebSocket]);

  useEffect(() => {
    if (heartbeatIntervalRef.current) {
      clearInterval(heartbeatIntervalRef.current);
    }

    const check = () => {
      if (Date.now() - lastPingRef.current > 90000 && connectionStatus === 'connected') {
        console.warn('[useArbWebSocket] No ping in 90s, reconnecting');
        wsRef.current?.close();
      }
    };
    heartbeatIntervalRef.current = setInterval(check, 15000);
    return () => {
      if (heartbeatIntervalRef.current) clearInterval(heartbeatIntervalRef.current);
    };
  }, [connectionStatus]);

  const sendCaptainPauseToggle = useCallback(() => {
    const ws = wsRef.current;
    if (ws?.readyState === WebSocket.OPEN) {
      const msgType = captainPaused ? 'captain_resume' : 'captain_pause';
      ws.send(JSON.stringify({ type: msgType }));
    }
  }, [captainPaused]);

  return {
    connectionStatus,
    tradingState,
    agentMessages,
    events,
    captainPaused,
    captainStatus,
    sendCaptainPauseToggle,
  };
};

export default useArbWebSocket;
