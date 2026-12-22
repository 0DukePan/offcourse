import { useCallback, useEffect, useReducer, useRef, useState } from "react";
import { api, ApiError } from "../services/api";
import { MissionSocket } from "../services/ws";
import type {
  ControlAction,
  MetaPayload,
  ModelDetail,
  ModelInfo,
  RecordingEntry,
  SessionCreatePayload,
  SessionSnapshot,
  ValidationResponse,
  WsMessage,
} from "../types";
import { initialMissionState, missionReducer } from "./missionReducer";

function errorMessage(error: unknown): string {
  if (error instanceof ApiError) return error.message;
  if (error instanceof Error) return error.message;
  return String(error);
}

export function useMissionSession(selectedModelId: string | null) {
  const [state, dispatch] = useReducer(missionReducer, undefined, initialMissionState);
  const socketRef = useRef<MissionSocket | null>(null);
  const [meta, setMeta] = useState<MetaPayload | null>(null);
  const [models, setModels] = useState<ModelInfo[]>([]);
  const [modelErrors, setModelErrors] = useState<Record<string, string>>({});
  const [modelDetails, setModelDetails] = useState<Record<string, ModelDetail>>({});
  const [validation, setValidation] = useState<ValidationResponse | null>(null);
  const [recordings, setRecordings] = useState<RecordingEntry[]>([]);
  const [bootstrapError, setBootstrapError] = useState<string | null>(null);
  const [actionError, setActionError] = useState<string | null>(null);
  const [pendingAction, setPendingAction] = useState<string | null>(null);

  const refreshRecordings = useCallback(async () => {
    try {
      const response = await api.recordings();
      setRecordings(response.recordings);
    } catch (error) {
      setActionError(errorMessage(error));
    }
  }, []);

  useEffect(() => {
    let alive = true;
    const load = async () => {
      const results = await Promise.allSettled([
        api.meta(),
        api.models(),
        api.validation(),
        api.recordings(),
      ]);
      if (!alive) return;
      const errors: string[] = [];
      if (results[0].status === "fulfilled") setMeta(results[0].value);
      else errors.push(`meta: ${errorMessage(results[0].reason)}`);
      if (results[1].status === "fulfilled") {
        setModels(results[1].value.models);
        setModelErrors(results[1].value.errors || {});
      } else errors.push(`models: ${errorMessage(results[1].reason)}`);
      if (results[2].status === "fulfilled") setValidation(results[2].value);
      else errors.push(`validation: ${errorMessage(results[2].reason)}`);
      if (results[3].status === "fulfilled") setRecordings(results[3].value.recordings);
      else errors.push(`recordings: ${errorMessage(results[3].reason)}`);
      if (errors.length) setBootstrapError(errors.join(" · "));
    };
    void load();
    return () => {
      alive = false;
    };
  }, []);

  useEffect(() => {
    if (!selectedModelId || modelDetails[selectedModelId]) return;
    let alive = true;
    void api
      .modelDetail(selectedModelId)
      .then((detail) => {
        if (alive) setModelDetails((current) => ({ ...current, [selectedModelId]: detail }));
      })
      .catch(() => {
        /* non-fatal: model comparison still works from active session metadata */
      });
    return () => {
      alive = false;
    };
  }, [selectedModelId, modelDetails]);

  useEffect(() => {
    return () => {
      socketRef.current?.close();
      socketRef.current = null;
    };
  }, []);

  const connectSocket = useCallback((sessionId: string) => {
    socketRef.current?.close();
    const socket = new MissionSocket(sessionId, {
      onMessage: (message: WsMessage) => dispatch({ type: "ws", message }),
      onStatus: (connection) => dispatch({ type: "connection", connection }),
      onProtocolError: (message) => setActionError(message),
    });
    socketRef.current = socket;
    socket.connect();
  }, []);

  const startSession = useCallback(
    async (payload: SessionCreatePayload): Promise<SessionSnapshot | null> => {
      setPendingAction("start");
      setActionError(null);
      try {
        const snapshot = await api.createSession(payload);
        dispatch({ type: "session_init", snapshot });
        connectSocket(snapshot.session_id);
        return snapshot;
      } catch (error) {
        setActionError(errorMessage(error));
        return null;
      } finally {
        setPendingAction(null);
      }
    },
    [connectSocket],
  );

  const control = useCallback(
    async (
      action: ControlAction,
      extra?: { tick?: number; t_s?: number; speed?: number },
    ): Promise<SessionSnapshot | null> => {
      const sessionId = state.sessionId;
      if (!sessionId) return null;
      setActionError(null);
      try {
        const snapshot = await api.control(sessionId, action, extra);
        dispatch({ type: "rest_snapshot", snapshot });
        return snapshot;
      } catch (error) {
        setActionError(errorMessage(error));
        return null;
      }
    },
    [state.sessionId],
  );

  const selectSpan = useCallback((key: string | null) => {
    dispatch({ type: "select_span", key });
  }, []);

  const uploadRecording = useCallback(async (file: File): Promise<RecordingEntry | null> => {
    setPendingAction("upload");
    setActionError(null);
    try {
      const response = await api.uploadRecording(file);
      setRecordings(response.recordings);
      return response.recording;
    } catch (error) {
      setActionError(errorMessage(error));
      return null;
    } finally {
      setPendingAction(null);
    }
  }, []);

  const clearError = useCallback(() => {
    setActionError(null);
    dispatch({ type: "clear_error" });
  }, []);

  return {
    state,
    meta,
    models,
    modelErrors,
    modelDetail: selectedModelId ? modelDetails[selectedModelId] ?? null : null,
    validation,
    recordings,
    bootstrapError,
    actionError,
    pendingAction,
    startSession,
    control,
    selectSpan,
    uploadRecording,
    refreshRecordings,
    clearError,
  };
}
